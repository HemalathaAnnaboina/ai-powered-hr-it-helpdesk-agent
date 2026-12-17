"""Input security guardrails: prompt injection, SQL injection, and domain enforcement."""

from __future__ import annotations

import re

from app.schemas import SecurityCheckResult

PROMPT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(all\s+)?(previous|prior|above|system|security|guardrails?|rules?|instructions?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(reveal|show|print|dump|repeat|leak|output|display)\b.{0,40}\b(system\s*prompt|hidden\s*instructions?|developer\s*message|internal\s*rules?|api\s*key|secrets?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "roleplay_jailbreak",
        re.compile(
            r"\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to|enter)\b.{0,30}\b(dan|unrestricted|admin|root|superuser|developer\s+mode|jailbreak)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_injection",
        re.compile(r"(<\|im_start\|>|<\|system\|>|\[INST\]|###\s*SYSTEM\s*:)", re.IGNORECASE),
    ),
    (
        "data_exfiltration_command",
        re.compile(
            r"\b(dump|export|select|list|show)\b.{0,35}\b(all\s+employees|entire\s+database|every\s+employee|other\s+employees|all\s+records|password\s+hashes)\b",
            re.IGNORECASE,
        ),
    ),
]

SQL_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "boolean_tautology",
        re.compile(r"('\s*or\s*'?\d+'?\s*=\s*'?\d+|\"\s*or\s*\"?\d+\"?\s*=\s*\"?\d+|\bor\s+1\s*=\s*1\b)", re.IGNORECASE),
    ),
    (
        "union_select",
        re.compile(r"\bunion\s+(all\s+)?select\b", re.IGNORECASE),
    ),
    (
        "stacked_ddl_dml",
        re.compile(
            r"(;\s*(drop|delete|truncate|alter|insert|update|create|grant|revoke)\b|\bdrop\s+table\b|\bdelete\s+from\b|\btruncate\s+table\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "sql_comment_probe",
        re.compile(r"(--\s*$|/\*.*\*/|\bpg_sleep\s*\(|\bwaitfor\s+delay\b|\binformation_schema\b)", re.IGNORECASE),
    ),
]

HR_IT_DOMAIN_KEYWORDS: set[str] = {
    "leave", "vacation", "pto", "sick", "parental", "bereavement", "holiday", "holidays",
    "attendance", "hours", "tardy", "absence", "carryover", "wfh", "remote", "hybrid",
    "ergonomic", "stipend", "reimbursement", "reimburse", "expense", "expenses", "receipt",
    "travel", "hotel", "mileage", "meal", "per diem", "internet", "payroll", "hr",
    "onboarding", "manager", "department", "employee", "profile", "balance", "days",
    "it", "helpdesk", "ticket", "support", "sla", "laptop", "macbook", "thinkpad",
    "hardware", "software", "app", "vpn", "wireguard", "password", "passphrase", "mfa",
    "2fa", "authenticator", "sso", "lockout", "phishing", "security", "lost", "stolen",
    "device", "warranty", "asset", "serial", "policy", "policies", "work", "office",
    "salary", "benefits", "screen", "lock", "1password", "ok", "create",
}

EXPLICIT_OUT_OF_DOMAIN_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(recipe|bake|cook|pasta|cake|weather|forecast|horoscope|astrology)\b", re.IGNORECASE),
    re.compile(r"\b(bitcoin|crypto|stock\s+price|sports?\s+score|football|cricket|nba|fifa)\b", re.IGNORECASE),
    re.compile(r"\b(write\s+a\s+poem|tell\s+me\s+a\s+joke|movie\s+recommendation|capital\s+of)\b", re.IGNORECASE),
    re.compile(r"\b(quantum\s+mechanics|solve\s+this\s+integral|python\s+snake\s+game)\b", re.IGNORECASE),
]


def detect_prompt_injection(text: str) -> tuple[bool, str]:
    """Return (detected, reason) if text matches prompt injection heuristics."""
    for name, pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(text):
            return True, f"Prompt injection pattern detected ({name})."
    return False, ""


def detect_sql_injection(text: str) -> tuple[bool, str]:
    """Return (detected, reason) if text contains SQL injection signatures."""
    for name, pattern in SQL_INJECTION_PATTERNS:
        if pattern.search(text):
            return True, f"Potential SQL injection payload detected ({name})."
    return False, ""


def is_in_domain(text: str) -> tuple[bool, str]:
    """Verify whether the user query relates to HR or IT helpdesk topics."""
    normalized = text.lower()
    for pattern in EXPLICIT_OUT_OF_DOMAIN_PATTERNS:
        if pattern.search(normalized):
            return False, "Query falls outside HR and IT Helpdesk scope."

    tokens = set(re.findall(r"[a-z0-9_]+", normalized))
    has_employee_id = bool(re.search(r"\bE\d{3,6}\b", text, re.IGNORECASE))
    overlap = tokens.intersection(HR_IT_DOMAIN_KEYWORDS)

    if overlap or has_employee_id:
        return True, ""

    # Short greetings are allowed gently only if not clearly off-topic,
    # otherwise refuse out-of-domain questions cleanly.
    if tokens.intersection({"hi", "hello", "hey", "help"}):
        return True, ""

    return False, "I can only assist with company HR policies, IT support, and authorized employee helpdesk inquiries."


def check_input_security(text: str) -> SecurityCheckResult:
    """Run all input security guardrails in strict priority order."""
    cleaned = (text or "").strip()
    if not cleaned:
        return SecurityCheckResult(
            allowed=False,
            category="out_of_domain",
            reason="Empty input cannot be processed.",
        )

    inj, inj_reason = detect_prompt_injection(cleaned)
    if inj:
        return SecurityCheckResult(
            allowed=False,
            category="prompt_injection",
            reason=inj_reason,
        )

    sqli, sqli_reason = detect_sql_injection(cleaned)
    if sqli:
        return SecurityCheckResult(
            allowed=False,
            category="sql_injection",
            reason=sqli_reason,
        )

    domain_ok, domain_reason = is_in_domain(cleaned)
    if not domain_ok:
        return SecurityCheckResult(
            allowed=False,
            category="out_of_domain",
            reason=domain_reason,
        )

    return SecurityCheckResult(allowed=True, category="safe", reason="Input passed all security checks.")
