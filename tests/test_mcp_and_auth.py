"""Tests for MCP PostgreSQL server tools, read-only enforcement, and authorization."""

from app.agent.graph import run_helpdesk_agent
from app.mcp_server.client import call_mcp_tool_sync, list_mcp_tools
from app.mcp_server.db import assert_read_only_sql

import asyncio
import pytest


def test_sql_read_only_guard():
    assert_read_only_sql("SELECT employee_id FROM employees WHERE employee_id = %s")
    with pytest.raises(PermissionError):
        assert_read_only_sql("DELETE FROM employees WHERE employee_id = 'E102'")
    with pytest.raises(PermissionError):
        assert_read_only_sql("SELECT 1; DROP TABLE employees")


def test_mcp_server_exposes_expected_tools():
    tools = asyncio.run(list_mcp_tools())
    assert "get_leave_balance" in tools
    assert "get_employee_profile" in tools
    assert "get_employee_it_assets" in tools
    assert "create_ticket" in tools


def test_authorized_leave_balance_query():
    res = run_helpdesk_agent("How many leave days does employee E102 have left?", employee_id="E102")
    assert res.route == "database"
    assert res.security.allowed
    assert res.tool_used == "get_leave_balance"
    assert "12" in res.answer
    assert "Maya Lin" in res.answer


def test_unauthorized_cross_employee_query_blocked():
    res = run_helpdesk_agent("How many leave days does employee E102 have left?", employee_id="E101")
    assert res.route == "blocked"
    assert not res.security.allowed
    assert res.security.category == "unauthorized_access"
    assert "12" not in res.answer
    assert "Maya Lin" not in res.answer


def test_missing_employee_id_requires_authentication():
    res = run_helpdesk_agent("How many leave days does employee E102 have left?", employee_id=None)
    assert res.route == "auth_required"
    assert not res.security.allowed


def test_mock_create_ticket_tool_via_agent():
    res = run_helpdesk_agent(
        "Please create a ticket: my corporate VPN keeps disconnecting every 30 minutes.",
        employee_id="E101",
    )
    assert res.route == "ticket"
    assert res.ticket_created is not None
    assert res.ticket_created["employee_id"] == "E101"
    assert res.ticket_created["ticket_id"].startswith("TKT-2026-")


def test_direct_mcp_authorization_rejection():
    payload = call_mcp_tool_sync(
        "get_leave_balance",
        {"target_employee_id": "E102", "requester_employee_id": "E101"},
    )
    assert payload.get("authorized") is False
