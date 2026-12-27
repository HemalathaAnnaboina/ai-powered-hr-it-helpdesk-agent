"""Compiled LangGraph state machine for the HR & IT Helpdesk Agent."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agent.nodes import (
    conversation_followup_node,
    database_node,
    greeting_node,
    input_guard_node,
    it_support_node,
    rag_node,
    router_node,
    ticket_node,
    validate_and_redact_node,
)
from app.agent.state import AgentState
from app.schemas import ChatResponse, SecurityCheckResult


def _route_after_guard(state: AgentState) -> str:
    sec = state.get("security")
    if sec and not sec.allowed:
        return "validate_and_redact"
    return "router"


def _route_after_router(state: AgentState) -> str:
    route = state.get("route", "rag")
    if route == "greeting":
        return "greeting"
    if route == "conversation_followup":
        return "conversation_followup"
    if route == "employee_db":
        return "employee_db"
    if route == "it_support":
        return "it_support"
    if route == "ticket":
        return "ticket"
    if route == "out_of_domain":
        return "validate_and_redact"
    return "rag"


@lru_cache(maxsize=1)
def build_helpdesk_graph():
    """Compile and cache the LangGraph workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("input_guard", input_guard_node)
    graph.add_node("router", router_node)
    graph.add_node("greeting", greeting_node)
    graph.add_node("conversation_followup", conversation_followup_node)
    graph.add_node("rag", rag_node)
    graph.add_node("it_support", it_support_node)
    graph.add_node("employee_db", database_node)
    graph.add_node("ticket", ticket_node)
    graph.add_node("validate_and_redact", validate_and_redact_node)

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges(
        "input_guard",
        _route_after_guard,
        {
            "router": "router",
            "validate_and_redact": "validate_and_redact",
        },
    )
    graph.add_conditional_edges(
        "router",
        _route_after_router,
        {
            "greeting": "greeting",
            "conversation_followup": "conversation_followup",
            "rag": "rag",
            "it_support": "it_support",
            "employee_db": "employee_db",
            "ticket": "ticket",
            "validate_and_redact": "validate_and_redact",
        },
    )
    graph.add_edge("greeting", "validate_and_redact")
    graph.add_edge("conversation_followup", "validate_and_redact")
    graph.add_edge("rag", "validate_and_redact")
    graph.add_edge("it_support", "validate_and_redact")
    graph.add_edge("employee_db", "validate_and_redact")
    graph.add_edge("ticket", "validate_and_redact")
    graph.add_edge("validate_and_redact", END)

    return graph.compile()


def run_helpdesk_agent(
    question: str,
    employee_id: str | None = None,
    history: list[dict[str, Any]] | None = None,
) -> ChatResponse:
    """Execute the LangGraph workflow for a text or transcribed voice question."""
    compiled = build_helpdesk_graph()
    result: AgentState = compiled.invoke(
        {
            "question": question,
            "employee_id": employee_id,
            "history": history or [],
        }
    )

    security = result.get("security") or SecurityCheckResult(allowed=True, category="safe")
    return ChatResponse(
        answer=result.get("final_answer", ""),
        intent=result.get("intent"),
        route=result.get("route", "rag"),
        citations=result.get("citations", []),
        security=security,
        tool_used=result.get("mcp_tool_name"),
        ticket_created=result.get("ticket_created"),
        llm_mode=result.get("llm_mode", "local-extractive-fallback"),
        db_backend=result.get("db_backend"),
    )
