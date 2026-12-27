"""LangGraph state definition for the HR & IT Helpdesk Agent."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from app.schemas import Citation, SecurityCheckResult


class AgentState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes."""

    question: str
    employee_id: str | None
    history: list[dict[str, Any]]
    mentioned_employee_id: str | None
    intent: str | None
    route: Literal[
        "greeting",
        "conversation_followup",
        "rag",
        "it_support",
        "employee_db",
        "ticket",
        "blocked",
        "out_of_domain",
        "auth_required",
        "no_source",
    ]
    mcp_tool_name: str | None
    tool_output: dict[str, Any] | None
    citations: list[Citation]
    rag_status: str | None
    draft_answer: str
    final_answer: str
    security: SecurityCheckResult
    ticket_created: dict[str, Any] | None
    llm_mode: str
    db_backend: str | None
