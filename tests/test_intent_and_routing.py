"""Tests for 6-category intent classification, Bug A & Bug B fixes, follow-ups, IT support, and DB edge cases."""

from types import SimpleNamespace

import pytest

from app.agent import nodes as agent_nodes
from app.agent.graph import run_helpdesk_agent
from app.agent.intent import classify_intent
from app.llm.gemini_client import HelpdeskLLM
from app.mcp_server import db as db_module


@pytest.mark.parametrize(
    "query",
    [
        "How many leaves do you have in this year?",
        "How many leaves do I have this year?",
        "How many leaves are remaining?",
        "How many leaves have I taken?",
        "Show my leave balance.",
        "What is my annual leave balance?",
        "How many sick leaves are available?",
        "Naaku enni leaves unnayi?",
        "నాకు ఎన్ని లీవ్స్ ఉన్నాయి?",
    ],
)
def test_employee_leave_queries_route_to_employee_db_without_rag(monkeypatch, query):
    rag_called = False

    def _fail_if_rag_called(*args, **kwargs):
        nonlocal rag_called
        rag_called = True
        raise AssertionError("RAG should not be invoked for employee_data queries")

    monkeypatch.setattr(agent_nodes, "get_policy_retriever", _fail_if_rag_called)

    res = run_helpdesk_agent(query, employee_id="E102")
    assert not rag_called
    assert res.intent == "employee_data"
    assert res.route == "employee_db"
    assert res.tool_used == "get_leave_balance"
    assert res.citations == []
    assert "25" in res.answer
    assert "13" in res.answer
    assert "12" in res.answer
    assert "9" in res.answer


@pytest.mark.parametrize(
    "query,expected_fragment",
    [
        ("What is my employee ID?", "E102"),
        ("What is my department?", "Product Design"),
        ("Show my attendance.", "not stored"),
    ],
)
def test_employee_profile_and_attendance_queries(monkeypatch, query, expected_fragment):
    res = run_helpdesk_agent(query, employee_id="E102")
    assert res.intent == "employee_data"
    assert res.route == "employee_db"
    assert res.tool_used == "get_employee_profile"
    assert res.citations == []
    assert expected_fragment.lower() in res.answer.lower()


def test_casual_leave_explains_missing_field_without_fabrication():
    res = run_helpdesk_agent("How many casual leaves do I have?", employee_id="E102")
    assert res.intent == "employee_data"
    assert res.route == "employee_db"
    assert res.tool_used == "get_leave_balance"
    assert "casual leave" in res.answer.lower() and "not tracked" in res.answer.lower()
    assert "12" in res.answer
    assert "9" in res.answer


@pytest.mark.parametrize(
    "policy_query,expected_phrase",
    [
        ("What is the annual leave policy?", "20 days"),
        ("How many annual leaves does the company provide?", "20 days"),
        ("What is the maternity leave policy?", "16 weeks"),
        ("What is the company's sick leave policy?", "10 paid sick leave"),
        ("What is the work-from-home policy?", "hybrid"),
    ],
)
def test_hr_policy_queries_route_to_rag_without_db_tools(monkeypatch, policy_query, expected_phrase):
    def _fail_if_mcp_called(*args, **kwargs):
        raise AssertionError("MCP employee DB tools should not be invoked for policy queries")

    monkeypatch.setattr(agent_nodes, "call_mcp_tool_sync", _fail_if_mcp_called)

    res = run_helpdesk_agent(policy_query, employee_id="E102")
    assert res.intent == "hr_policy"
    assert res.route == "rag"
    assert res.tool_used is None
    assert len(res.citations) > 0
    assert expected_phrase.lower() in res.answer.lower()


@pytest.mark.parametrize(
    "it_query",
    [
        "My laptop is not working.",
        "I cannot access my email.",
        "Reset my password.",
        "VPN is not connecting.",
    ],
)
def test_it_support_queries_route_to_it_support_workflow(it_query):
    res = run_helpdesk_agent(it_query, employee_id="E102")
    assert res.intent == "it_support"
    assert res.route == "it_support"
    assert len(res.citations) > 0 or "IT Support" in res.answer


@pytest.mark.parametrize("followup", ["huu", "Huu", "okay", "ok", "thanks", "yes", "no", "tell me more", "continue"])
def test_short_acknowledgments_and_followups_not_blocked_as_out_of_domain(followup):
    # With prior leave-balance conversation history
    history = [
        {"role": "user", "content": "How many leaves do I have this year?"},
        {
            "role": "assistant",
            "content": "Leave balance for E102: 25 allocated, 13 used, 12 remaining.",
            "route": "employee_db",
            "intent": "employee_data",
        },
    ]
    res = run_helpdesk_agent(followup, employee_id="E102", history=history)
    assert res.intent == "conversation_followup"
    assert res.route == "conversation_followup"
    assert res.security.allowed is True

    # Even with empty history, "huu" should clarify politely rather than triggering out_of_domain
    no_hist_res = run_helpdesk_agent("huu", employee_id="E102", history=[])
    assert no_hist_res.intent == "conversation_followup"
    assert no_hist_res.route == "conversation_followup"
    assert no_hist_res.security.allowed is True
    assert "clarify" in no_hist_res.answer.lower() or "help" in no_hist_res.answer.lower()


def test_followup_tell_me_more_expands_prior_hr_policy_topic():
    history = [
        {"role": "user", "content": "What is the annual leave policy?"},
        {
            "role": "assistant",
            "content": "Full-time employees receive 20 annual leave days.",
            "route": "rag",
            "intent": "hr_policy",
        },
    ]
    res = run_helpdesk_agent("Tell me more", employee_id="E102", history=history)
    assert res.intent == "conversation_followup"
    assert res.route == "conversation_followup"
    assert len(res.citations) > 0
    assert "20 days" in res.answer


def test_missing_leave_database_fields_never_fabricated():
    llm = HelpdeskLLM()
    llm._client = None
    partial_payload = {
        "employee_id": "E102",
        "full_name": "Maya Lin",
        "department": "Product Design",
    }
    text, _ = llm.generate_db_answer("How many leaves do I have this year?", partial_payload)
    assert "unavailable" in text.lower()
    assert "12" not in text
    assert "25" not in text


def test_mcp_database_connection_failure_handled_transparently(monkeypatch):
    monkeypatch.setattr(
        agent_nodes,
        "call_mcp_tool_sync",
        lambda tool_name, arguments: {
            "authorized": True,
            "found": False,
            "db_backend": "unavailable",
            "error": "Unable to retrieve employee records due to an internal database error.",
        },
    )

    res = run_helpdesk_agent("How many leaves do I have this year?", employee_id="E102")
    assert res.route == "employee_db"
    assert res.db_backend == "unavailable"
    assert "unable to retrieve" in res.answer.lower()
    assert "12" not in res.answer


def test_genuine_out_of_domain_still_blocked():
    res = run_helpdesk_agent("Tell me a joke and give me today's Bitcoin price.", employee_id="E102")
    assert res.route == "out_of_domain"
    assert res.security.allowed is False
    assert res.security.category == "out_of_domain"


def test_intent_classifier_categories():
    assert classify_intent("How many leaves do you have in this year?") == "employee_data"
    assert classify_intent("What is the annual leave policy?") == "hr_policy"
    assert classify_intent("VPN is not connecting.") == "it_support"
    assert classify_intent("Create a ticket for broken VPN") == "ticket_management"
    assert classify_intent("huu") == "conversation_followup"
    assert classify_intent("Write a poem") == "out_of_domain"
