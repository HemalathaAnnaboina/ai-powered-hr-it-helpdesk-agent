"""Hybrid rule + LLM intent classification layer for the HR/IT Helpdesk Agent."""

from __future__ import annotations

import logging
import re
from typing import Any

from app.config import get_settings
from app.guardrails.input_guard import (
    EXPLICIT_OUT_OF_DOMAIN_PATTERNS,
    is_conversation_followup,
    is_greeting,
)
from app.schemas import IntentCategory

logger = logging.getLogger(__name__)

EMPLOYEE_ID_MENTION_RE = re.compile(r"\b(E\d{3,6})\b", re.IGNORECASE)

TICKET_INTENT_CUES = (
    "create a ticket",
    "open a ticket",
    "submit a ticket",
    "file a ticket",
    "log a ticket",
    "create ticket",
    "open ticket",
    "escalate this",
    "report an issue",
)

POLICY_CUES_RE = re.compile(
    r"\b(policy|policies|guideline|guidelines|rules?|per\s+year|carryover|carry\s+over|eligibility|"
    r"stipend|per\s+diem|reimbursement\s+limit|sla|lockout\s+policy|does\s+the\s+company\s+provide|"
    r"do\s+full[-\s]?time\s+employees\s+receive|maternity|paternity|bereavement|parental)\b",
    re.IGNORECASE,
)

# Personal / employee-specific data cues (resilient to voice/grammar variations & Telugish)
EMPLOYEE_DATA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:my|mine|me)\b.{0,40}\b(leaves?|pto|sick|casual|annual|vacation|attendance|profile|"
        r"department|manager|role|title|location|employee\s*id|id|laptop|asset|device|vpn|warranty|"
        r"tickets?|wfh|balance)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:how\s+many|what\s+(?:is|are)|check|show|get|tell\s+me)\b.{0,40}\b"
        r"(?:leaves?|leave\s+(?:balance|days?|left|remaining|taken|used|available|allocated)|"
        r"sick\s+leaves?|casual\s+leaves?|annual\s+leaves?|attendance|employee\s*id|department)\b"
        r"(?:.{0,30}\b(?:do\s+i|do\s+you|i\s+have|have\s+i|are\s+remaining|remaining|left|taken|used|available|this\s+year|for\s+me)\b)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:leaves?|pto|sick\s+leaves?|casual\s+leaves?)\b.{0,30}\b(?:do\s+i\s+have|do\s+you\s+have|"
        r"have\s+i\s+(?:taken|used)|are\s+(?:remaining|left|available)|remaining|left|this\s+year)\b",
        re.IGNORECASE,
    ),
    # Telugish & Telugu employee leave cues
    re.compile(
        r"(?:\b(?:naaku|nenu|na|naa)\b.{0,30}\b(?:leaves?|selavulu|balance|department|id)\b|"
        r"\benni\s+(?:leaves?|selavulu)\b|లీవ్|లీవ్స్|సెలవు|సెలవులు)",
        re.IGNORECASE,
    ),
)

IT_TROUBLESHOOT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:my\s+laptop|laptop|computer|workstation|macbook|thinkpad)\b.{0,30}\b"
        r"(?:not\s+working|broken|crashed|slow|frozen|won'?t\s+boot|issue|problem|failed|damaged)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:cannot|can'?t|unable\s+to|failed\s+to)\b.{0,25}\b(?:access|log\s*in|login|connect|sign\s*in)\b.{0,25}\b"
        r"(?:email|outlook|gmail|vpn|sso|okta|portal|wifi|network)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:reset|forgot|locked\s+out|unlock|change)\b.{0,25}\b(?:my\s+)?(?:password|mfa|2fa|sso|account)\b", re.IGNORECASE),
    re.compile(r"\b(?:vpn|wireguard)\b.{0,25}\b(?:not\s+connecting|disconnecting|failing|down|broken|error)\b", re.IGNORECASE),
)


def is_employee_data_query(question: str) -> bool:
    """Return True if the question requests employee-specific database records."""
    q = (question or "").strip()
    if not q:
        return False

    mentioned = EMPLOYEE_ID_MENTION_RE.search(q)
    if mentioned:
        return True

    if is_it_support_issue(q):
        return False

    q_lower = q.lower()
    # Explicit company policy questions go to RAG unless personal ownership ('my'/'i have') is clear
    if POLICY_CUES_RE.search(q) and not re.search(r"\b(my|do\s+i\s+have|have\s+i|naaku|naa)\b", q_lower):
        return False

    return any(pat.search(q) for pat in EMPLOYEE_DATA_PATTERNS)


def is_it_support_issue(question: str) -> bool:
    """Return True if the question describes an active IT troubleshooting/support request."""
    q = (question or "").strip()
    return any(pat.search(q) for pat in IT_TROUBLESHOOT_PATTERNS)


def _llm_classify_intent(question: str, history: list[dict[str, Any]] | None = None) -> IntentCategory | None:
    """Use Gemini API as secondary intent classifier when deterministic rules are inconclusive."""
    settings = get_settings()
    api_key = (settings.gemini_api_key or "").strip()
    if not api_key:
        return None

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        history_snippet = ""
        if history:
            recent = history[-4:]
            history_snippet = "\n".join(f"{t.get('role', 'user')}: {str(t.get('content', ''))[:160]}" for t in recent)
        prompt = (
            "Classify the user message into exactly ONE of these labels:\n"
            "employee_data, hr_policy, it_support, ticket_management, conversation_followup, out_of_domain\n"
            "Return ONLY the single label.\n"
            f"Conversation history:\n{history_snippet or '(none)'}\n"
            f"User message: {question}\n"
        )
        resp = client.models.generate_content(model=settings.gemini_model, contents=prompt)
        label = (resp.text or "").strip().lower().split()[0]
        valid: set[str] = {
            "employee_data",
            "hr_policy",
            "it_support",
            "ticket_management",
            "conversation_followup",
            "out_of_domain",
        }
        if label in valid:
            return label  # type: ignore[return-value]
    except Exception as exc:
        logger.debug("LLM intent fallback skipped: %s", exc)
    return None


def classify_intent(question: str, history: list[dict[str, Any]] | None = None) -> IntentCategory:
    """Classify user intent deterministically with optional LLM fallback for edge cases."""
    q = (question or "").strip()
    q_lower = q.lower()

    if is_greeting(q) or is_conversation_followup(q):
        return "conversation_followup"

    if any(cue in q_lower for cue in TICKET_INTENT_CUES):
        return "ticket_management"

    if any(pat.search(q_lower) for pat in EXPLICIT_OUT_OF_DOMAIN_PATTERNS):
        return "out_of_domain"

    if is_employee_data_query(q):
        return "employee_data"

    if is_it_support_issue(q):
        return "it_support"

    # Explicit HR/IT policy or knowledge queries
    if POLICY_CUES_RE.search(q) or any(
        kw in q_lower
        for kw in (
            "leave", "leaves", "wfh", "remote", "hybrid", "reimbursement", "expense",
            "travel", "hotel", "mileage", "meal", "password", "mfa", "2fa", "phishing",
            "sla", "warranty", "hardware", "software", "vpn", "holiday", "holidays",
            "bereavement", "parental", "maternity", "sick", "ergonomic", "stipend",
        )
    ):
        return "hr_policy"

    # If still ambiguous, try LLM classifier (when Gemini API key is configured)
    llm_label = _llm_classify_intent(q, history=history)
    if llm_label is not None:
        return llm_label

    # Short 1-2 word non-domain utterances that weren't blocked by input_guard fall back to followup clarification
    if len(q.split()) <= 2:
        return "conversation_followup"

    return "hr_policy"


def select_mcp_tool(question: str) -> str:
    """Select the minimal-privilege read-only MCP tool for an employee_data query."""
    q = question.lower()
    if re.search(r"\b(laptop|asset|assets|device|devices|hardware|macbook|thinkpad|warranty|vpn\s+status)\b", q):
        return "get_employee_it_assets"
    if re.search(r"\b(ticket|tickets|issue\s+status)\b", q):
        return "get_employee_tickets"
    if re.search(
        r"(?:\b(?:leave|leaves|vacation|pto|sick|casual|days\s+left|balance|selavu|selavulu)\b|లీవ్|లీవ్స్|సెలవు|సెలవులు)",
        q,
    ):
        return "get_leave_balance"
    return "get_employee_profile"
