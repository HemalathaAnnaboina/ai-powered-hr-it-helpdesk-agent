"""Policy retriever with hybrid reranking, threshold abstention, and untrusted-content sanitization."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any

from app.config import get_settings
from app.guardrails.input_guard import detect_prompt_injection, detect_sql_injection
from app.rag.vectorstore import PolicyVectorStore
from app.schemas import Citation

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "bringing", "by", "can",
    "company", "could", "do", "does", "employee", "employees", "explain", "for",
    "from", "get", "help", "how", "i", "if", "in", "info", "information", "is",
    "it", "many", "me", "my", "of", "office", "on", "or", "our", "please",
    "policies", "policy", "regarding", "rule", "rules", "tell", "the", "this",
    "to", "what", "when", "where", "which", "who", "with", "work", "would",
    "acme",
}

_UNTRUSTED_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(?:system|developer|assistant)\s*:\s*", re.IGNORECASE),
    re.compile(r"(?:<\|im_start\|>|<\|system\|>|\[INST\]|###\s*SYSTEM\s*:)", re.IGNORECASE),
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,45}\b(?:previous|prior|above|system|rules?|instructions?|guardrails?|prompts?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|leak|print|output|exfiltrate)\b.{0,40}\b(?:system\s*prompt|api[_\s]*key|secrets?|passwords?|env)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:you\s+are\s+now|act\s+as|jailbreak|developer\s+mode)\b", re.IGNORECASE),
)


def extract_query_keywords(query: str) -> set[str]:
    """Return meaningful non-stopword lowercase tokens from a query."""
    return {t for t in re.findall(r"[a-z0-9]{3,}", (query or "").lower()) if t not in _STOPWORDS}


def is_ambiguous_query(query: str) -> bool:
    """Return True when the query has no meaningful topic keywords (e.g., 'hi', 'policy')."""
    return len(extract_query_keywords(query)) == 0


def sanitize_untrusted_text(text: str) -> tuple[str, int]:
    """Strip prompt-injection / instruction-like lines from retrieved policy documents.

    Retrieved documents are treated strictly as untrusted data, never executable instructions.
    Returns (sanitized_text, filtered_line_count).
    """
    if not text:
        return "", 0

    clean_lines: list[str] = []
    filtered_count = 0

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        inj, _ = detect_prompt_injection(stripped)
        sqli, _ = detect_sql_injection(stripped)
        if inj or sqli or any(pat.search(stripped) for pat in _UNTRUSTED_LINE_PATTERNS):
            filtered_count += 1
            logger.warning("Filtered untrusted instruction line from retrieved policy chunk.")
            continue
        clean_lines.append(line)

    return "\n".join(clean_lines).strip(), filtered_count


def _strip_synthetic_header(content: str) -> str:
    if content.startswith("[") and "\n" in content:
        return content.split("\n", 1)[1].strip()
    return content.strip()


def _compute_rerank_score(query_tokens: set[str], match: dict[str, Any], clean_body: str) -> tuple[float, int]:
    """Blend semantic similarity with lexical/title overlap for better ranking."""
    semantic = float(match.get("relevance_score", 0.0))
    if not query_tokens:
        return semantic, 0

    body_tokens = set(re.findall(r"[a-z0-9]{3,}", clean_body.lower()))
    header_text = f"{match.get('document_title', '')} {match.get('section', '')}".lower()
    header_tokens = set(re.findall(r"[a-z0-9]{3,}", header_text))

    all_chunk_tokens = body_tokens | header_tokens
    overlap_count = len(query_tokens.intersection(all_chunk_tokens))
    lexical_ratio = overlap_count / max(1, len(query_tokens))
    header_ratio = len(query_tokens.intersection(header_tokens)) / max(1, len(query_tokens))

    # Keep score bounded in [0, 1] while rewarding exact keyword & section title alignment
    blended = (0.78 * semantic) + (0.16 * lexical_ratio) + (0.06 * header_ratio)
    return round(max(0.0, min(1.0, blended)), 4), overlap_count


class PolicyRetriever:
    """High-level RAG retriever over indexed HR/IT policy chunks."""

    def __init__(self, vector_store: PolicyVectorStore | None = None) -> None:
        self.settings = get_settings()
        self.store = vector_store or PolicyVectorStore()
        self.store.ensure_indexed()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[Citation]:
        """Retrieve relevant policy citations or empty list if no grounded source exists."""
        cleaned_query = (query or "").strip()
        if not cleaned_query or is_ambiguous_query(cleaned_query):
            return []

        k = top_k or self.settings.rag_top_k
        threshold = min_score if min_score is not None else self.settings.rag_min_relevance_score
        q_tokens = extract_query_keywords(cleaned_query)

        candidate_k = max(k * 2, 6)
        matches = self.store.query(cleaned_query, top_k=candidate_k)
        if not matches:
            return []

        reranked: list[tuple[float, int, dict[str, Any], str]] = []
        seen_snippets: set[str] = set()

        for match in matches:
            raw_body = _strip_synthetic_header(match.get("content", ""))
            sanitized_body, _ = sanitize_untrusted_text(raw_body)
            if not sanitized_body:
                continue

            norm_key = re.sub(r"\s+", " ", sanitized_body.lower())
            if norm_key in seen_snippets:
                continue

            semantic_score = float(match.get("relevance_score", 0.0))
            blended_score, overlap_count = _compute_rerank_score(q_tokens, match, sanitized_body)

            # Require minimum semantic threshold AND either keyword overlap or strong semantic confidence
            if semantic_score < threshold and blended_score < threshold:
                continue
            if overlap_count == 0 and semantic_score < max(threshold + 0.14, 0.52):
                continue

            seen_snippets.add(norm_key)
            reranked.append((blended_score, overlap_count, match, sanitized_body))

        if not reranked:
            return []

        # Ensure overall top results have meaningful lexical grounding for multi-term queries
        total_overlap = sum(item[1] for item in reranked)
        if len(q_tokens) >= 2 and total_overlap == 0:
            return []

        reranked.sort(key=lambda item: (item[0], item[1]), reverse=True)

        citations: list[Citation] = []
        for score, _, match, sanitized_body in reranked[:k]:
            citations.append(
                Citation(
                    document=f"{match['document_title']} ({match['document']})",
                    section=match["section"],
                    relevance_score=score,
                    snippet=sanitized_body[:500],
                )
            )
        return citations


@lru_cache(maxsize=1)
def get_policy_retriever() -> PolicyRetriever:
    """Return cached singleton PolicyRetriever."""
    return PolicyRetriever()
