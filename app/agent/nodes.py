"""LangGraph nodes implementing security guardrails, intent routing, RAG, MCP DB access, and redaction."""

from __future__ import annotations

import logging
import re
from typing import Any

from app.agent.intent import (
    EMPLOYEE_ID_MENTION_RE,
    classify_intent,
    select_mcp_tool,
)
from app.agent.state import AgentState
from app.guardrails.input_guard import check_input_security, is_greeting
from app.guardrails.output_guard import redact_pii, validate_tool_output
from app.llm.gemini_client import get_llm_client
from app.mcp_server.client import call_mcp_tool_sync
from app.mcp_server.db import validate_employee_id
from app.rag.retriever import get_policy_retriever, is_ambiguous_query
from app.schemas import SecurityCheckResult

logger = logging.getLogger(__name__)


def input_guard_node(state: AgentState) -> AgentState:
    """Apply prompt injection, SQL injection, and domain relevance guardrails."""
    question = state.get("question", "")
    sec = check_input_security(question)
    if not sec.allowed:
        logger.info("Input blocked by security guard (category=%s)", sec.category)
        if sec.category == "out_of_domain":
            msg = (
                "Security / Scope Notice: I can only answer questions related to Acme Tech Corp "
                "HR policies, IT support, and authorized employee helpdesk records. "
                f"({sec.reason})"
            )
            return {
                "security": sec,
                "intent": "out_of_domain",
                "route": "out_of_domain",
                "draft_answer": msg,
                "citations": [],
            }
        msg = (
            "Security Guardrail Blocked Request: Your message triggered a security policy check "
            f"[{sec.category}]. {sec.reason}"
        )
        return {
            "security": sec,
            "intent": "out_of_domain",
            "route": "blocked",
            "draft_answer": msg,
            "citations": [],
        }

    return {"security": sec}


def router_node(state: AgentState) -> AgentState:
    """Classify the safe user question into the 6 intent categories and target workflow route."""
    question = state["question"]
    history = state.get("history") or []

    mention_match = EMPLOYEE_ID_MENTION_RE.search(question)
    mentioned_id = mention_match.group(1).upper() if mention_match else None

    if is_greeting(question):
        logger.info("Classified intent=conversation_followup route=greeting")
        return {"intent": "conversation_followup", "route": "greeting", "mentioned_employee_id": None}

    intent = classify_intent(question, history=history)
    logger.info("Classified intent=%s", intent)

    if intent == "conversation_followup":
        return {"intent": intent, "route": "conversation_followup", "mentioned_employee_id": None}
    if intent == "ticket_management":
        return {"intent": intent, "route": "ticket", "mentioned_employee_id": mentioned_id}
    if intent == "employee_data":
        return {"intent": intent, "route": "employee_db", "mentioned_employee_id": mentioned_id}
    if intent == "it_support":
        return {"intent": intent, "route": "it_support", "mentioned_employee_id": mentioned_id}
    if intent == "out_of_domain":
        return {
            "intent": intent,
            "route": "out_of_domain",
            "security": SecurityCheckResult(
                allowed=False,
                category="out_of_domain",
                reason="Query falls outside HR and IT Helpdesk scope.",
            ),
            "draft_answer": (
                "Security / Scope Notice: I can only answer questions related to Acme Tech Corp "
                "HR policies, IT support, and authorized employee helpdesk records."
            ),
            "citations": [],
        }

    return {"intent": "hr_policy", "route": "rag", "mentioned_employee_id": None}


def greeting_node(state: AgentState) -> AgentState:
    """Respond to conversational greetings without invoking RAG or database tools."""
    emp_id = (state.get("employee_id") or "").strip().upper()
    identity_note = f" (signed in as **{emp_id}**)" if emp_id else ""
    return {
        "intent": "conversation_followup",
        "route": "greeting",
        "citations": [],
        "mcp_tool_name": None,
        "draft_answer": (
            f"Hello{identity_note}! Welcome to the Acme Tech Corp **HR & IT Helpdesk Assistant**. "
            "I can help you with:\n"
            "- **Company HR & IT Policies** (annual/sick leave, WFH rules, expense reimbursement, IT SLAs, VPN & password/MFA policies)\n"
            "- **Your Employee Records** (leave balances, workplace profile, assigned IT assets, and open tickets)\n"
            "- **Support Tickets** (creating a helpdesk ticket for unresolved HR or IT issues)\n\n"
            "How can I assist you today?"
        ),
        "llm_mode": "greeting-template",
    }


def _last_turn_context(history: list[dict[str, Any]]) -> tuple[str, str, str]:
    """Extract (last_user_question, last_assistant_answer, last_route) safely from history."""
    last_user_q = ""
    last_assistant_a = ""
    last_route = ""
    for msg in reversed(history):
        role = str(msg.get("role", "")).lower()
        if not last_assistant_a and role == "assistant":
            last_assistant_a = str(msg.get("content", ""))
            last_route = str(msg.get("route", "") or msg.get("intent", ""))
        elif not last_user_q and role == "user":
            last_user_q = str(msg.get("content", ""))
        if last_user_q and last_assistant_a:
            break
    return last_user_q, last_assistant_a, last_route


def conversation_followup_node(state: AgentState) -> AgentState:
    """Handle short acknowledgments and conversational follow-ups using conversation history."""
    question = state["question"].strip()
    q_lower = question.lower().rstrip("!.?, ")
    history = state.get("history") or []
    last_user_q, last_assistant_a, last_route = _last_turn_context(history)

    # No prior history or genuinely ambiguous short message -> ask clear clarification
    if not last_user_q and not last_assistant_a:
        return {
            "intent": "conversation_followup",
            "route": "conversation_followup",
            "citations": [],
            "mcp_tool_name": None,
            "draft_answer": (
                "I'd be happy to help! Could you clarify what you need assistance with? You can ask about:\n"
                "- Your **leave balance** or **employee profile** (e.g., *\"How many leaves do I have this year?\"*)\n"
                "- **HR or IT policies** (e.g., *\"What is the annual leave policy?\"*)\n"
                "- **IT support** or **creating a helpdesk ticket** (e.g., *\"My VPN is not connecting\"*)"
            ),
            "llm_mode": "followup-handler",
        }

    # Affirmative / continuation follow-up after an offer or prior topic
    if q_lower in {"tell me more", "continue", "go on", "more info", "more details", "elaborate", "please explain", "what else"}:
        if last_route in {"rag", "hr_policy", "it_support"} and last_user_q:
            retriever = get_policy_retriever()
            llm = get_llm_client()
            citations = retriever.retrieve(last_user_q, top_k=4)
            if citations:
                answer, llm_mode = llm.generate_rag_answer(last_user_q, citations)
                return {
                    "intent": "conversation_followup",
                    "route": "conversation_followup",
                    "citations": citations,
                    "draft_answer": f"Here are more details regarding **{last_user_q}**:\n\n{answer}",
                    "llm_mode": llm_mode,
                }
        if last_route in {"employee_db", "employee_data"}:
            return {
                "intent": "conversation_followup",
                "route": "conversation_followup",
                "citations": [],
                "draft_answer": (
                    "To continue from your employee record lookup, I can also:\n"
                    "- Explain the **HR Leave & Attendance Policy** (carryover rules, sick leave certificate rules, and parental leave)\n"
                    "- Check your **assigned IT assets** or **existing helpdesk tickets**\n"
                    "- Create a new **HR/IT support ticket** if anything looks incorrect."
                ),
                "llm_mode": "followup-handler",
            }

    if q_lower in {"yes", "yeah", "yep", "yup", "avunu", "అవును"} and (
        last_route == "no_source" or "support ticket" in last_assistant_a.lower()
    ):
        emp_id = (state.get("employee_id") or "").strip()
        if emp_id and last_user_q:
            return ticket_node({**state, "question": f"Create a ticket for: {last_user_q}"})
        return {
            "intent": "conversation_followup",
            "route": "conversation_followup",
            "citations": [],
            "draft_answer": (
                "Sure! Please make sure your Employee ID is entered in the sidebar and describe the issue "
                "you'd like me to log in a support ticket."
            ),
            "llm_mode": "followup-handler",
        }

    if q_lower in {"no", "nope", "nah", "kadhu", "కాదు"}:
        return {
            "intent": "conversation_followup",
            "route": "conversation_followup",
            "citations": [],
            "draft_answer": "No problem! Let me know anytime if you have another HR policy, employee record, or IT support question.",
            "llm_mode": "followup-handler",
        }

    if q_lower in {"thanks", "thank you", "thank", "thx", "ty", "dhanyavadalu", "ధన్యవాదాలు"}:
        return {
            "intent": "conversation_followup",
            "route": "conversation_followup",
            "citations": [],
            "draft_answer": "You're welcome! Let me know if there's anything else I can assist you with.",
            "llm_mode": "followup-handler",
        }

    # Short acknowledgments ("huu", "hmm", "okay", "ok", "sare", etc.) with active context
    topic_hint = f' about "{last_user_q[:80]}"' if last_user_q else ""
    return {
        "intent": "conversation_followup",
        "route": "conversation_followup",
        "citations": [],
        "mcp_tool_name": None,
        "draft_answer": (
            f"Got it! Let me know if you need any follow-up details{topic_hint}—for example, "
            "checking related HR/IT policies, viewing another personal record, or opening a support ticket."
        ),
        "llm_mode": "followup-handler",
    }


def it_support_node(state: AgentState) -> AgentState:
    """Handle IT troubleshooting queries using IT policy RAG and optional authorized MCP asset lookup."""
    question = state["question"]
    raw_requester = (state.get("employee_id") or "").strip()
    retriever = get_policy_retriever()
    llm = get_llm_client()

    # Expand troubleshooting query slightly so password/email/laptop/VPN policies match reliably
    rag_query = f"IT support helpdesk {question}"
    citations = retriever.retrieve(rag_query)
    if not citations:
        citations = retriever.retrieve(question)

    asset_note = ""
    tool_used: str | None = None
    db_backend: str | None = None

    if raw_requester and any(w in question.lower() for w in ("laptop", "vpn", "device", "hardware", "macbook", "thinkpad")):
        try:
            requester_id = validate_employee_id(raw_requester)
            payload = call_mcp_tool_sync(
                "get_employee_it_assets",
                {"target_employee_id": requester_id, "requester_employee_id": requester_id},
            )
            validation = validate_tool_output(payload, requester_employee_id=requester_id)
            if payload.get("authorized") is True and validation.allowed and payload.get("assets"):
                tool_used = "get_employee_it_assets"
                db_backend = payload.get("db_backend")
                asset_text, _ = llm.generate_db_answer("What laptop and VPN status do I have?", payload)
                asset_note = f"\n\n**Your Assigned IT Device Record:**\n{asset_text}"
        except Exception as exc:
            logger.warning("Optional IT asset lookup skipped: %s", type(exc).__name__)

    if citations:
        policy_answer, llm_mode = llm.generate_rag_answer(question, citations)
    else:
        policy_answer = (
            "For IT support issues such as laptop hardware failures, email/SSO access, password resets, "
            "or WireGuard VPN connectivity, please contact Enterprise IT Support or submit a support ticket "
            "(P1 critical outages receive a 15-minute response; P2 degraded access receives a 2-business-hour response)."
        )
        llm_mode = llm.provider_mode

    escalation_hint = (
        "\n\nIf this issue remains unresolved, ask me to **\"create an IT support ticket\"** "
        "(or use the Quick Support Ticket form in the sidebar)."
    )

    return {
        "intent": "it_support",
        "route": "it_support",
        "citations": citations,
        "mcp_tool_name": tool_used,
        "db_backend": db_backend,
        "draft_answer": f"{policy_answer}{asset_note}{escalation_hint}",
        "llm_mode": llm_mode,
    }


def rag_node(state: AgentState) -> AgentState:
    """Retrieve policy chunks from ChromaDB and synthesize a cited answer."""
    question = state["question"]
    history = state.get("history") or []
    retriever = get_policy_retriever()
    llm = get_llm_client()

    # Safety check: never let RAG override an employee_data query
    reclassified = classify_intent(question, history=history)
    if reclassified == "employee_data":
        return database_node({**state, "intent": "employee_data"})

    if is_ambiguous_query(question):
        return {
            "intent": "hr_policy",
            "route": "no_source",
            "rag_status": "ambiguous",
            "citations": [],
            "draft_answer": (
                "Your question is too general to match a specific company policy. "
                "Please specify the HR or IT topic you need help with (for example: annual leave, "
                "work-from-home rules, expense reimbursement, VPN/IT hardware, or password/MFA policy)."
            ),
            "llm_mode": llm.provider_mode,
        }

    citations = retriever.retrieve(question)
    if not citations:
        return {
            "intent": "hr_policy",
            "route": "no_source",
            "rag_status": "no_source",
            "citations": [],
            "draft_answer": (
                "I could not find any verified HR or IT policy document in our knowledge base "
                "that covers your question. I cannot invent policy details without an authoritative source. "
                "Would you like me to create an HR/IT support ticket for specialist assistance?"
            ),
            "llm_mode": llm.provider_mode,
        }

    answer, llm_mode = llm.generate_rag_answer(question, citations)
    if "could not find" in answer.lower() or "insufficient" in answer.lower():
        return {
            "intent": "hr_policy",
            "route": "no_source",
            "rag_status": "insufficient_context",
            "citations": [],
            "draft_answer": answer,
            "llm_mode": llm_mode,
        }

    return {
        "intent": "hr_policy",
        "route": "rag",
        "rag_status": "grounded",
        "citations": citations,
        "draft_answer": answer,
        "llm_mode": llm_mode,
    }


def _select_mcp_tool(question: str) -> str:
    """Backward-compatible wrapper around intent.select_mcp_tool."""
    return select_mcp_tool(question)


def database_node(state: AgentState) -> AgentState:
    """Enforce employee auth, invoke PostgreSQL MCP tool, and validate output."""
    question = state["question"]
    raw_requester = (state.get("employee_id") or "").strip()
    mentioned = state.get("mentioned_employee_id")
    llm = get_llm_client()

    if not raw_requester:
        return {
            "intent": "employee_data",
            "route": "auth_required",
            "citations": [],
            "draft_answer": (
                "Employee identification is required before accessing employee database records. "
                "Please enter your Employee ID (for example, E102) in the Employee ID field and try again."
            ),
            "security": SecurityCheckResult(
                allowed=False,
                category="unauthorized_access",
                reason="Missing requester employee_id for database query.",
            ),
            "llm_mode": llm.provider_mode,
        }

    try:
        requester_id = validate_employee_id(raw_requester)
    except ValueError as exc:
        return {
            "intent": "employee_data",
            "route": "blocked",
            "citations": [],
            "draft_answer": f"Authentication Error: {exc}",
            "security": SecurityCheckResult(
                allowed=False,
                category="unauthorized_access",
                reason=str(exc),
            ),
            "llm_mode": llm.provider_mode,
        }

    target_id = mentioned or requester_id
    tool_name = select_mcp_tool(question)
    logger.info("Executing MCP tool=%s for authenticated employee_id=%s", tool_name, requester_id)

    payload: dict[str, Any] = call_mcp_tool_sync(
        tool_name,
        {
            "target_employee_id": target_id,
            "requester_employee_id": requester_id,
        },
    )

    if payload.get("authorized") is False:
        return {
            "intent": "employee_data",
            "route": "blocked",
            "mcp_tool_name": tool_name,
            "tool_output": payload,
            "citations": [],
            "draft_answer": (
                f"Authorization Denied: {payload.get('error', 'You may only access your own employee records.')}"
            ),
            "security": SecurityCheckResult(
                allowed=False,
                category="unauthorized_access",
                reason=str(payload.get("error", "Cross-employee access denied.")),
            ),
            "llm_mode": llm.provider_mode,
        }

    validation = validate_tool_output(payload, requester_employee_id=requester_id)
    if not validation.allowed:
        return {
            "intent": "employee_data",
            "route": "blocked",
            "mcp_tool_name": tool_name,
            "citations": [],
            "draft_answer": f"Output Validation Blocked Response: {validation.reason}",
            "security": validation,
            "llm_mode": llm.provider_mode,
        }

    if payload.get("found") is False or (payload.get("error") and not payload.get("employee_id")):
        err_msg = str(payload.get("error") or f"No employee record found for {target_id}.")
        return {
            "intent": "employee_data",
            "route": "employee_db",
            "mcp_tool_name": tool_name,
            "tool_output": payload,
            "citations": [],
            "draft_answer": err_msg,
            "db_backend": payload.get("db_backend") or "unavailable",
            "llm_mode": llm.provider_mode,
        }

    if payload.get("error"):
        # e.g., MCP DB failure when retrieving assets/tickets
        return {
            "intent": "employee_data",
            "route": "employee_db",
            "mcp_tool_name": tool_name,
            "tool_output": payload,
            "citations": [],
            "draft_answer": str(payload["error"]),
            "db_backend": payload.get("db_backend") or "unavailable",
            "llm_mode": llm.provider_mode,
        }

    answer, llm_mode = llm.generate_db_answer(question, payload)
    return {
        "intent": "employee_data",
        "route": "employee_db",
        "mcp_tool_name": tool_name,
        "tool_output": payload,
        "citations": [],
        "draft_answer": answer,
        "db_backend": payload.get("db_backend"),
        "llm_mode": llm_mode,
    }


def ticket_node(state: AgentState) -> AgentState:
    """Create a mock helpdesk ticket via MCP create_ticket tool for unresolved issues."""
    question = state["question"]
    raw_requester = (state.get("employee_id") or "").strip()
    llm = get_llm_client()

    if not raw_requester:
        return {
            "intent": "ticket_management",
            "route": "auth_required",
            "citations": [],
            "draft_answer": (
                "Employee identification is required to create a helpdesk ticket. "
                "Please provide your Employee ID (for example, E101) and submit again."
            ),
            "security": SecurityCheckResult(
                allowed=False,
                category="unauthorized_access",
                reason="Missing requester employee_id for ticket creation.",
            ),
            "llm_mode": llm.provider_mode,
        }

    try:
        requester_id = validate_employee_id(raw_requester)
    except ValueError as exc:
        return {
            "intent": "ticket_management",
            "route": "blocked",
            "citations": [],
            "draft_answer": f"Authentication Error: {exc}",
            "security": SecurityCheckResult(
                allowed=False,
                category="unauthorized_access",
                reason=str(exc),
            ),
            "llm_mode": llm.provider_mode,
        }

    q_lower = question.lower()
    category = "HR" if any(w in q_lower for w in ("leave", "payroll", "reimbursement", "hr", "wfh")) else "IT"
    priority = "P1" if any(w in q_lower for w in ("urgent", "locked out", "stolen", "lost", "outage")) else "P2"

    payload = call_mcp_tool_sync(
        "create_ticket",
        {
            "employee_id": requester_id,
            "requester_employee_id": requester_id,
            "category": category,
            "priority": priority,
            "subject": question[:120],
            "description": question,
        },
    )

    if not payload.get("created"):
        return {
            "intent": "ticket_management",
            "route": "blocked",
            "mcp_tool_name": "create_ticket",
            "draft_answer": f"Could not create ticket: {payload.get('error', 'Unknown error')}",
            "llm_mode": llm.provider_mode,
        }

    ticket = payload["ticket"]
    validation = validate_tool_output(ticket, requester_employee_id=requester_id)
    if not validation.allowed:
        return {
            "intent": "ticket_management",
            "route": "blocked",
            "mcp_tool_name": "create_ticket",
            "security": validation,
            "draft_answer": f"Output validation rejected ticket payload: {validation.reason}",
            "llm_mode": llm.provider_mode,
        }

    return {
        "intent": "ticket_management",
        "route": "ticket",
        "mcp_tool_name": "create_ticket",
        "ticket_created": ticket,
        "citations": [],
        "draft_answer": (
            f"Support ticket **{ticket['ticket_id']}** has been created for employee **{requester_id}** "
            f"(Category: **{ticket['category']}**, Priority: **{ticket['priority']}**, Status: **{ticket['status']}**). "
            "An HR/IT specialist will follow up per SLA guidelines."
        ),
        "llm_mode": llm.provider_mode,
    }


def validate_and_redact_node(state: AgentState) -> AgentState:
    """Apply final PII detection and redaction to all outgoing responses."""
    draft = state.get("draft_answer", "")
    redacted, applied = redact_pii(draft)
    sec = state.get("security") or SecurityCheckResult(allowed=True, category="safe")
    updated_sec = SecurityCheckResult(
        allowed=sec.allowed,
        category=sec.category,
        reason=sec.reason,
        redactions_applied=applied,
    )
    return {
        "final_answer": redacted,
        "security": updated_sec,
    }
