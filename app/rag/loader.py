"""Markdown section-aware loader and chunker for HR and IT policy documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PolicyChunk:
    """A single chunk of a policy document with citation metadata."""

    chunk_id: str
    document: str
    document_title: str
    section: str
    content: str


def _split_large_section(text: str, max_chars: int = 750) -> list[str]:
    """Split a long section cleanly on line/bullet boundaries."""
    if len(text) <= max_chars:
        return [text.strip()]

    lines = text.splitlines()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1
        if current and current_len + line_len > max_chars:
            chunks.append("\n".join(current).strip())
            # Keep last line as minor context overlap when helpful
            overlap = [current[-1]] if len(current[-1]) < 140 else []
            current = overlap + [line]
            current_len = sum(len(x) + 1 for x in current)
        else:
            current.append(line)
            current_len += line_len

    if current:
        chunks.append("\n".join(current).strip())
    return [c for c in chunks if c]


def load_policy_chunks(policies_dir: str | Path) -> list[PolicyChunk]:
    """Load and chunk all Markdown policy files in `policies_dir`."""
    directory = Path(policies_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Policies directory not found: {directory}")

    all_chunks: list[PolicyChunk] = []
    md_files = sorted(directory.glob("*.md"))

    for md_path in md_files:
        raw = md_path.read_text(encoding="utf-8").strip()
        if not raw:
            continue

        title_match = re.search(r"^#\s+(.+)$", raw, flags=re.MULTILINE)
        doc_title = title_match.group(1).strip() if title_match else md_path.stem.replace("_", " ").title()

        # Split on level-2 headings (## ...)
        parts = re.split(r"(?m)^##\s+", raw)
        # parts[0] is document header before first ##
        header_block = parts[0].strip()
        if len(parts) == 1:
            sections = [("General", header_block)]
        else:
            sections = []
            for section_block in parts[1:]:
                first_newline = section_block.find("\n")
                if first_newline == -1:
                    sec_name = section_block.strip()
                    sec_body = ""
                else:
                    sec_name = section_block[:first_newline].strip()
                    sec_body = section_block[first_newline + 1 :].strip()
                if sec_body:
                    sections.append((sec_name, sec_body))

        for sec_idx, (sec_name, sec_body) in enumerate(sections):
            sub_chunks = _split_large_section(sec_body)
            for sub_idx, chunk_text in enumerate(sub_chunks):
                chunk_id = f"{md_path.stem}__s{sec_idx}__c{sub_idx}"
                enriched_text = f"[{doc_title} | Section: {sec_name}]\n{chunk_text}"
                all_chunks.append(
                    PolicyChunk(
                        chunk_id=chunk_id,
                        document=md_path.name,
                        document_title=doc_title,
                        section=sec_name,
                        content=enriched_text,
                    )
                )

    return all_chunks
