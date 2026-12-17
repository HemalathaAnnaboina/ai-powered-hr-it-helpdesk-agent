"""Output security guardrails: PII redaction and MCP/tool output validation."""

from __future__ import annotations

import re
from typing import Any

from app.schemas import SecurityCheckResult

PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (
        "PHONE",
        re.compile(r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\w)"),
        "[REDACTED_PHONE]",
    ),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
    ("API_KEY", re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z]{16,})\b"), "[REDACTED_SECRET]"),
    ("DB_URI", re.compile(r"postgresql(?:\+\w+)?://[^\s\"']+"), "[REDACTED_CONNECTION_STRING]"),
]

# Non-PII corporate helpdesk addresses we explicitly allow in policy citations
ALLOWED_PUBLIC_HELP_EMAILS = {"security@acmetech.example"}


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact sensitive PII and secrets from output text.

    Returns (redacted_text, list_of_redacted_categories).
    """
    if not text:
        return text, []

    redacted = text
    applied: list[str] = []

    for label, pattern, replacement in PII_PATTERNS:
        if label == "EMAIL":
            def _replace_email(match: re.Match[str]) -> str:
                addr = match.group(0)
                if addr.lower() in ALLOWED_PUBLIC_HELP_EMAILS:
                    return addr
                if label not in applied:
                    applied.append(label)
                return replacement

            redacted = pattern.sub(_replace_email, redacted)
        else:
            if pattern.search(redacted):
                redacted = pattern.sub(replacement, redacted)
                if label not in applied:
                    applied.append(label)

    return redacted, applied


def validate_tool_output(
    payload: dict[str, Any],
    requester_employee_id: str | None = None,
) -> SecurityCheckResult:
    """Validate structured tool output before presenting it to the LLM or user.

    Enforces:
    - No raw database tracebacks or SQL internals leaked.
    - No cross-employee data leakage when requester_employee_id is provided.
    - No forbidden sensitive fields (e.g., password_hash, ssn, salary).
    """
    if not isinstance(payload, dict):
        return SecurityCheckResult(
            allowed=False,
            category="output_validation_failed",
            reason="Tool returned malformed non-dictionary payload.",
        )

    serialized = str(payload)
    forbidden_markers = ("traceback", "psycopg.", "sqlite3.", "syntax error at or near")
    lowered = serialized.lower()
    if any(marker in lowered for marker in forbidden_markers):
        return SecurityCheckResult(
            allowed=False,
            category="output_validation_failed",
            reason="Tool output contained internal database diagnostics.",
        )

    forbidden_keys = {"password", "password_hash", "ssn", "salary", "bank_account"}
    if any(k in payload for k in forbidden_keys):
        return SecurityCheckResult(
            allowed=False,
            category="output_validation_failed",
            reason="Tool output contained restricted sensitive fields.",
        )

    # Authorization verification: ensure returned record belongs to requester
    record_emp_id = payload.get("employee_id")
    if requester_employee_id and record_emp_id:
        if str(record_emp_id).upper() != requester_employee_id.upper():
            return SecurityCheckResult(
                allowed=False,
                category="unauthorized_access",
                reason="Authorization mismatch: tool output references another employee.",
            )

    # Also check nested records list if present
    for key in ("assets", "tickets", "records"):
        items = payload.get(key)
        if isinstance(items, list) and requester_employee_id:
            for item in items:
                if isinstance(item, dict) and item.get("employee_id"):
                    if str(item["employee_id"]).upper() != requester_employee_id.upper():
                        return SecurityCheckResult(
                            allowed=False,
                            category="unauthorized_access",
                            reason="Authorization mismatch inside nested tool records.",
                        )

    return SecurityCheckResult(allowed=True, category="safe", reason="Tool output validated.")
