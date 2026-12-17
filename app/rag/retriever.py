"""Policy retriever returning filtered, citation-ready chunks."""

from __future__ import annotations

import re
from functools import lru_cache

from app.config import get_settings
from app.rag.vectorstore import PolicyVectorStore
from app.schemas import Citation

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "bringing", "by", "can", "company",
    "do", "does", "employee", "employees", "for", "from", "how", "i", "if", "in",
    "is", "it", "many", "my", "of", "office", "on", "or", "our", "policy", "rules",
    "the", "this", "to", "what", "when", "where", "which", "who", "with", "work",
    "acme",
}


def _has_meaningful_lexical_overlap(query: str, chunks_text: str) -> bool:
    """Guard against false positives on fabricated HR/IT topics (e.g., Mars pets)."""
    q_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", query.lower()) if t not in _STOPWORDS}
    if not q_tokens:
        return True
    c_tokens = set(re.findall(r"[a-z0-9]{3,}", chunks_text.lower()))
    return len(q_tokens.intersection(c_tokens)) >= 1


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
        k = top_k or self.settings.rag_top_k
        threshold = min_score if min_score is not None else self.settings.rag_min_relevance_score

        matches = self.store.query(query, top_k=k)
        filtered = [m for m in matches if m["relevance_score"] >= threshold]
        if not filtered:
            return []

        combined_text = "\n".join(m["content"] for m in filtered)
        if not _has_meaningful_lexical_overlap(query, combined_text):
            return []

        citations: list[Citation] = []
        for match in filtered:
            snippet = match["content"]
            # Strip synthetic header line for cleaner snippet display
            if snippet.startswith("[") and "\n" in snippet:
                snippet = snippet.split("\n", 1)[1].strip()
            citations.append(
                Citation(
                    document=f"{match['document_title']} ({match['document']})",
                    section=match["section"],
                    relevance_score=match["relevance_score"],
                    snippet=snippet[:500],
                )
            )
        return citations


@lru_cache(maxsize=1)
def get_policy_retriever() -> PolicyRetriever:
    """Return cached singleton PolicyRetriever."""
    return PolicyRetriever()
