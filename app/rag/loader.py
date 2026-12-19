"""Markdown section-aware loader and chunker for HR and IT policy documents."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PolicyChunk:
    """A single chunk of a policy document with citation and provenance metadata."""

    chunk_id: str
    document: str
    document_title: str
    section: str
    content: str
    document_id: str = ""
    category: str = "General"
    section_index: int = 0
    chunk_index: int = 0
    content_hash: str = ""


_DOC_ID_RE = re.compile(r"\*\*Document\s+ID:\*\*\s*([A-Za-z0-9-]+)", re.IGNORECASE)
_META_LINE_RE = re.compile(r"^\*\*(Document\s+ID|Effective\s+Date|Owner):\*\*", re.IGNORECASE)


def _infer_category(filename: str, doc_title: str, doc_id: str) -> str:
    combined = f"{filename} {doc_title} {doc_id}".lower()
    if any(k in combined for k in ("security", "password", "infosec", "sec-")):
        return "Security"
    if any(k in combined for k in ("it", "hardware", "vpn", "support")):
        return "IT"
    if any(k in combined for k in ("expense", "reimbursement", "fin-")):
        return "Finance"
    if any(k in combined for k in ("leave", "attendance", "wfh", "remote", "hr-")):
        return "HR"
    return "General"


def _normalize_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _split_large_section(text: str, max_chars: int = 750) -> list[str]:
    """Split a long section cleanly on line/bullet boundaries with slight context overlap."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    lines = stripped.splitlines()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1
        if current and current_len + line_len > max_chars:
            chunks.append("\n".join(current).strip())
            overlap = [current[-1]] if len(current[-1]) < 140 else []
            current = overlap + [line]
            current_len = sum(len(x) + 1 for x in current)
        else:
            current.append(line)
            current_len += line_len

    if current:
        chunks.append("\n".join(current).strip())
    return [c for c in chunks if c]


def _extract_sections(raw: str) -> list[tuple[str, str]]:
    """Extract (section_name, section_body) pairs supporting ## and ### headings."""
    parts = re.split(r"(?m)^##\s+", raw)
    if len(parts) == 1:
        # Remove top-level # title and metadata lines to check if real body exists
        body_lines = [
            ln
            for ln in parts[0].splitlines()
            if not re.match(r"^#\s+", ln) and not _META_LINE_RE.match(ln.strip())
        ]
        body = "\n".join(body_lines).strip()
        return [("General", body)] if body else []

    sections: list[tuple[str, str]] = []
    for section_block in parts[1:]:
        first_newline = section_block.find("\n")
        if first_newline == -1:
            continue
        sec_name = section_block[:first_newline].strip()
        sec_body = section_block[first_newline + 1 :].strip()
        if not sec_body:
            continue

        # Preserve ### subsection context if present
        sub_parts = re.split(r"(?m)^###\s+", sec_body)
        if len(sub_parts) == 1:
            sections.append((sec_name, sec_body))
        else:
            lead = sub_parts[0].strip()
            if lead:
                sections.append((sec_name, lead))
            for sub_block in sub_parts[1:]:
                sub_nl = sub_block.find("\n")
                if sub_nl == -1:
                    continue
                sub_name = sub_block[:sub_nl].strip()
                sub_body = sub_block[sub_nl + 1 :].strip()
                if sub_body:
                    sections.append((f"{sec_name} > {sub_name}", sub_body))
    return sections


def load_policy_chunks(policies_dir: str | Path) -> list[PolicyChunk]:
    """Load, section-chunk, and deduplicate all Markdown policy files in `policies_dir`."""
    directory = Path(policies_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Policies directory not found: {directory}")

    all_chunks: list[PolicyChunk] = []
    seen_hashes: set[str] = set()
    md_files = sorted(directory.glob("*.md"))

    for md_path in md_files:
        raw = md_path.read_text(encoding="utf-8").strip()
        if not raw:
            continue

        title_match = re.search(r"^#\s+(.+)$", raw, flags=re.MULTILINE)
        doc_title = title_match.group(1).strip() if title_match else md_path.stem.replace("_", " ").title()
        doc_id_match = _DOC_ID_RE.search(raw)
        doc_id = doc_id_match.group(1).strip() if doc_id_match else md_path.stem.upper()
        category = _infer_category(md_path.name, doc_title, doc_id)

        sections = _extract_sections(raw)
        for sec_idx, (sec_name, sec_body) in enumerate(sections):
            sub_chunks = _split_large_section(sec_body)
            for sub_idx, chunk_text in enumerate(sub_chunks):
                norm_hash = hashlib.sha256(_normalize_for_hash(chunk_text).encode("utf-8")).hexdigest()[:16]
                if norm_hash in seen_hashes:
                    continue
                seen_hashes.add(norm_hash)

                chunk_id = f"{md_path.stem}__s{sec_idx}__c{sub_idx}"
                enriched_text = f"[{doc_title} | Section: {sec_name}]\n{chunk_text}"
                all_chunks.append(
                    PolicyChunk(
                        chunk_id=chunk_id,
                        document=md_path.name,
                        document_title=doc_title,
                        section=sec_name,
                        content=enriched_text,
                        document_id=doc_id,
                        category=category,
                        section_index=sec_idx,
                        chunk_index=sub_idx,
                        content_hash=norm_hash,
                    )
                )

    return all_chunks
