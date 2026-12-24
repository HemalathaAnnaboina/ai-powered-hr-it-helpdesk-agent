"""Tests for MCP PostgreSQL server tools, read-only enforcement, and authorization."""

import asyncio
import contextlib
import json
import sqlite3
from types import SimpleNamespace

import psycopg
import pytest

from app.agent.graph import run_helpdesk_agent
from app.mcp_server import db as db_module
from app.mcp_server import server as mcp_server
from app.mcp_server.client import call_mcp_tool_sync, list_mcp_tools
from app.mcp_server.db import (
    _open_sqlite_readonly,
    assert_read_only_sql,
    create_mock_ticket_record,
    detect_db_backend,
    execute_read_only_query,
    list_mock_tickets,
    validate_employee_id,
)
from db.seed import seed_sqlite_fallback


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
    assert res.route == "employee_db"
    assert res.security.allowed
    assert res.tool_used == "get_leave_balance"
    assert "12" in res.answer
    assert "9" in res.answer
    assert "Maya Lin" in res.answer


@pytest.mark.parametrize(
    "query",
    [
        "How many leaves do I have remaining this year?",
        "My remaining leaves",
        "My leave balance for E102",
    ],
)
def test_first_person_leave_balance_routes_to_employee_db(query):
    res = run_helpdesk_agent(query, employee_id="E102")
    assert res.route == "employee_db"
    assert res.security.allowed
    assert res.tool_used == "get_leave_balance"
    assert "Annual Leave" in res.answer and "12" in res.answer
    assert "Sick Leave" in res.answer and "9" in res.answer


@pytest.mark.parametrize("greeting", ["hi", "hii", "hello", "hey", "Good morning"])
def test_greeting_routes_without_rag_or_db(greeting):
    res = run_helpdesk_agent(greeting, employee_id="E102")
    assert res.route == "greeting"
    assert res.security.allowed
    assert res.tool_used is None
    assert res.citations == []
    assert "helpdesk" in res.answer.lower() or "hello" in res.answer.lower()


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


def test_mock_create_ticket_tool_via_agent(monkeypatch, tmp_path):
    from app.config import get_settings

    monkeypatch.setenv("MOCK_TICKETS_PATH", str(tmp_path / "agent_tickets.json"))
    get_settings.cache_clear()
    try:
        res = run_helpdesk_agent(
            "Please create a ticket: my corporate VPN keeps disconnecting every 30 minutes.",
            employee_id="E101",
        )
        assert res.route == "ticket"
        assert res.ticket_created is not None
        assert res.ticket_created["employee_id"] == "E101"
        assert res.ticket_created["ticket_id"].startswith("TKT-2026-")
    finally:
        monkeypatch.delenv("MOCK_TICKETS_PATH", raising=False)
        get_settings.cache_clear()


def test_direct_mcp_authorization_rejection():
    payload = call_mcp_tool_sync(
        "get_leave_balance",
        {"target_employee_id": "E102", "requester_employee_id": "E101"},
    )
    assert payload.get("authorized") is False


def test_postgres_connection_failure_uses_sqlite_fallback(monkeypatch, tmp_path):
    sqlite_file = tmp_path / "fallback.db"
    seed_sqlite_fallback(sqlite_file)

    fake_settings = SimpleNamespace(
        database_url="postgresql://user:pass@localhost:5432/helpdesk_db",
        allow_sqlite_fallback=True,
        sqlite_fallback_path=str(sqlite_file),
    )
    monkeypatch.setattr(db_module, "get_settings", lambda: fake_settings)

    def _fail_connect(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(db_module.psycopg, "connect", _fail_connect)

    assert detect_db_backend() == "sqlite-fallback"
    rows, backend = execute_read_only_query(
        pg_sql="SELECT employee_id, full_name FROM employees WHERE employee_id = %s",
        sqlite_sql="SELECT employee_id, full_name FROM employees WHERE employee_id = ?",
        params=("E102",),
    )
    assert backend == "sqlite-fallback"
    assert len(rows) == 1
    assert rows[0]["employee_id"] == "E102"

    fake_settings.allow_sqlite_fallback = False
    assert detect_db_backend() == "unavailable"
    with pytest.raises(RuntimeError, match="fallback disabled"):
        execute_read_only_query(
            pg_sql="SELECT employee_id FROM employees WHERE employee_id = %s",
            sqlite_sql="SELECT employee_id FROM employees WHERE employee_id = ?",
            params=("E102",),
        )


def test_postgres_sql_execution_error_does_not_fallback(monkeypatch, tmp_path):
    sqlite_file = tmp_path / "fallback.db"
    seed_sqlite_fallback(sqlite_file)

    fake_settings = SimpleNamespace(
        database_url="postgresql://user:pass@localhost:5432/helpdesk_db",
        allow_sqlite_fallback=True,
        sqlite_fallback_path=str(sqlite_file),
    )
    monkeypatch.setattr(db_module, "get_settings", lambda: fake_settings)

    class _BadCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            raise psycopg.ProgrammingError("column missing_col does not exist")

    class _MockConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return _BadCursor()

    monkeypatch.setattr(db_module.psycopg, "connect", lambda *args, **kwargs: _MockConn())

    with pytest.raises(psycopg.ProgrammingError, match="missing_col"):
        execute_read_only_query(
            pg_sql="SELECT missing_col FROM employees WHERE employee_id = %s",
            sqlite_sql="SELECT employee_id FROM employees WHERE employee_id = ?",
            params=("E102",),
        )


def test_sqlite_read_only_prevents_writes(tmp_path):
    sqlite_file = tmp_path / "readonly.db"
    seed_sqlite_fallback(sqlite_file)

    with contextlib.closing(_open_sqlite_readonly(sqlite_file)) as conn:
        pragma_val = conn.execute("PRAGMA query_only").fetchone()[0]
        assert pragma_val == 1
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM employees WHERE employee_id = 'E102'")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute(
                "INSERT INTO helpdesk_tickets (ticket_id, employee_id, category, priority, subject, description) "
                "VALUES ('TKT-X', 'E101', 'IT', 'P3', 'Test', 'Test')"
            )


@pytest.mark.parametrize(
    "bad_id",
    [
        None,
        "",
        "   ",
        123,
        "E12",
        "E1234567",
        "A102",
        "E102\n",
        "E102\r",
        "E102\x00",
        "E102; DROP TABLE employees",
        "E102 extra",
        "E١٢٣",
    ],
)
def test_validate_employee_id_rejects_invalid_inputs(bad_id):
    with pytest.raises(ValueError):
        validate_employee_id(bad_id)


def test_validate_employee_id_normalizes_valid_id():
    assert validate_employee_id("  e102 ") == "E102"


def test_corrupted_ticket_json_not_overwritten(monkeypatch, tmp_path):
    corrupted_file = tmp_path / "mock_tickets.json"
    original_corrupted_content = "{corrupted: [json"
    corrupted_file.write_text(original_corrupted_content, encoding="utf-8")

    fake_settings = SimpleNamespace(mock_tickets_path=str(corrupted_file))
    monkeypatch.setattr(db_module, "get_settings", lambda: fake_settings)

    with pytest.raises(ValueError, match="corrupted JSON"):
        list_mock_tickets()

    with pytest.raises(ValueError, match="corrupted JSON"):
        create_mock_ticket_record("E101", "IT", "P2", "VPN broken", "Cannot connect to VPN")

    assert corrupted_file.read_text(encoding="utf-8") == original_corrupted_content

    # Also reject non-list JSON structures without overwriting
    wrong_shape = '{"ticket_id": "TKT-1"}'
    corrupted_file.write_text(wrong_shape, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid structure"):
        create_mock_ticket_record("E101", "IT", "P2", "VPN broken", "Cannot connect to VPN")
    assert corrupted_file.read_text(encoding="utf-8") == wrong_shape


@pytest.mark.parametrize(
    "tool_fn",
    [
        mcp_server.get_leave_balance,
        mcp_server.get_employee_profile,
        mcp_server.get_employee_it_assets,
        mcp_server.get_employee_tickets,
    ],
)
def test_all_mcp_employee_tools_block_cross_employee_access(tool_fn):
    payload = json.loads(tool_fn(target_employee_id="E102", requester_employee_id="E101"))
    assert payload["authorized"] is False
    assert "not authorized" in payload["error"].lower()


@pytest.mark.parametrize(
    "sqli_payload",
    [
        "E102' OR '1'='1",
        "E102; DROP TABLE employees; --",
        "E102 UNION SELECT * FROM employees",
        "' OR 1=1 --",
    ],
)
def test_mcp_tools_and_client_reject_sql_injection_inputs(sqli_payload):
    client_resp = call_mcp_tool_sync(
        "get_leave_balance",
        {"target_employee_id": sqli_payload, "requester_employee_id": "E102"},
    )
    assert client_resp.get("authorized") is False

    server_resp = json.loads(
        mcp_server.get_leave_balance(target_employee_id=sqli_payload, requester_employee_id="E102")
    )
    assert server_resp.get("authorized") is False
    assert "invalid" in server_resp.get("error", "").lower()


def test_mcp_client_rejects_malformed_oversized_and_unexpected_inputs():
    # Unknown tool name
    unknown = call_mcp_tool_sync("drop_all_tables", {"target_employee_id": "E102", "requester_employee_id": "E102"})
    assert unknown.get("authorized") is False

    # Non-dict arguments
    bad_args = call_mcp_tool_sync("get_leave_balance", "E102")  # type: ignore[arg-type]
    assert bad_args.get("authorized") is False

    # Unexpected extra field (authorization bypass attempt like role='admin')
    extra_field = call_mcp_tool_sync(
        "get_leave_balance",
        {"target_employee_id": "E102", "requester_employee_id": "E101", "role": "admin"},
    )
    assert extra_field.get("authorized") is False
    assert "extra" in extra_field.get("error", "").lower() or "permitted" in extra_field.get("error", "").lower()

    # Wrong types & oversized IDs
    wrong_type = call_mcp_tool_sync(
        "get_leave_balance",
        {"target_employee_id": 102, "requester_employee_id": "E102"},
    )
    assert wrong_type.get("authorized") is False

    oversized = call_mcp_tool_sync(
        "get_leave_balance",
        {"target_employee_id": "E" + "1" * 500, "requester_employee_id": "E102"},
    )
    assert oversized.get("authorized") is False

    # Server-level rejection of malformed types and oversized inputs directly
    srv_bad_type = json.loads(mcp_server.get_employee_profile(102, "E102"))  # type: ignore[arg-type]
    assert srv_bad_type["authorized"] is False
    srv_oversized = json.loads(mcp_server.get_employee_profile("E" + "1" * 500, "E102"))
    assert srv_oversized["authorized"] is False


def test_mcp_prevents_pii_and_credential_leakage(monkeypatch):
    def _leaky_query(*args, **kwargs):
        return (
            [
                {
                    "employee_id": "E102",
                    "full_name": "Maya Lin maya.lin@acmetech.example +1-415-555-0102",
                    "email": "maya.lin@acmetech.example",
                    "phone": "+1-415-555-0102",
                    "ssn": "123-45-6789",
                    "salary": 210000,
                    "password_hash": "pbkdf2$secret",
                    "department": "Product Design",
                    "role_title": "Staff Designer",
                    "manager_name": "David Chen",
                    "work_location": "New York",
                    "employment_type": "Full-Time",
                    "annual_leave_total": 25,
                    "annual_leave_used": 13,
                    "annual_leave_remaining": 12,
                    "sick_leave_remaining": 9,
                    "wfh_days_used_this_week": 2,
                    "hire_date": "2020-07-01",
                }
            ],
            "postgresql",
        )

    monkeypatch.setattr(mcp_server, "execute_read_only_query", _leaky_query)
    payload = json.loads(mcp_server.get_employee_profile(target_employee_id="E102", requester_employee_id="E102"))

    assert payload["authorized"] is True
    for forbidden_key in ("email", "phone", "ssn", "salary", "password_hash"):
        assert forbidden_key not in payload
    assert "maya.lin@acmetech.example" not in payload["full_name"]
    assert "+1-415-555-0102" not in payload["full_name"]
    assert "[REDACTED_EMAIL]" in payload["full_name"]
    assert "[REDACTED_PHONE]" in payload["full_name"]

    # Ensure DB connection credentials and stack traces never leak on internal errors
    def _crashing_query(*args, **kwargs):
        raise RuntimeError("Traceback: failed connecting to postgresql://helpdesk_user:SuperSecretPass@db:5432/helpdesk_db")

    monkeypatch.setattr(mcp_server, "execute_read_only_query", _crashing_query)
    err_payload = json.loads(mcp_server.get_leave_balance(target_employee_id="E102", requester_employee_id="E102"))
    serialized = json.dumps(err_payload)
    assert "SuperSecretPass" not in serialized
    assert "postgresql://" not in serialized
    assert "Traceback" not in serialized
    assert "internal database error" in err_payload["error"].lower()


def test_mcp_create_ticket_validation_and_cross_employee_protection(monkeypatch, tmp_path):
    ticket_file = tmp_path / "tickets.json"
    fake_settings = SimpleNamespace(mock_tickets_path=str(ticket_file))
    monkeypatch.setattr(db_module, "get_settings", lambda: fake_settings)

    # Reject invalid category, priority, oversized subject/description, and unexpected fields
    bad_cat = call_mcp_tool_sync(
        "create_ticket",
        {
            "employee_id": "E101",
            "category": "FINANCE",
            "priority": "P2",
            "subject": "Valid subject",
            "description": "Valid ticket description",
        },
    )
    assert bad_cat.get("created") is False

    bad_prio = call_mcp_tool_sync(
        "create_ticket",
        {
            "employee_id": "E101",
            "category": "IT",
            "priority": "P9",
            "subject": "Valid subject",
            "description": "Valid ticket description",
        },
    )
    assert bad_prio.get("created") is False

    short_subj = call_mcp_tool_sync(
        "create_ticket",
        {
            "employee_id": "E101",
            "category": "IT",
            "priority": "P2",
            "subject": "ab",
            "description": "Valid ticket description",
        },
    )
    assert short_subj.get("created") is False

    oversized_desc = call_mcp_tool_sync(
        "create_ticket",
        {
            "employee_id": "E101",
            "category": "IT",
            "priority": "P2",
            "subject": "Valid subject",
            "description": "x" * 2500,
        },
    )
    assert oversized_desc.get("created") is False

    extra_field = call_mcp_tool_sync(
        "create_ticket",
        {
            "employee_id": "E101",
            "category": "IT",
            "priority": "P2",
            "subject": "Valid subject",
            "description": "Valid ticket description",
            "status": "CLOSED",
        },
    )
    assert extra_field.get("created") is False

    # Cross-employee ticket creation blocked
    cross_emp = json.loads(
        mcp_server.create_ticket(
            employee_id="E102",
            category="IT",
            priority="P2",
            subject="Reset password",
            description="Trying to create a ticket on E102's account",
            requester_employee_id="E101",
        )
    )
    assert cross_emp["created"] is False
    assert cross_emp["authorized"] is False

    # Valid ticket creation succeeds and redacts any PII in description
    valid_ticket = json.loads(
        mcp_server.create_ticket(
            employee_id="E101",
            category="it",
            priority="p2",
            subject="VPN issue for E101",
            description="VPN drops when emailing user@personal.example",
            requester_employee_id="E101",
        )
    )
    assert valid_ticket["created"] is True
    assert valid_ticket["ticket"]["category"] == "IT"
    assert valid_ticket["ticket"]["priority"] == "P2"
    assert "user@personal.example" not in valid_ticket["ticket"]["description"]
    assert "[REDACTED_EMAIL]" in valid_ticket["ticket"]["description"]


def test_agent_routes_profile_assets_and_tickets_queries():
    profile_res = run_helpdesk_agent("Show my department and manager profile.", employee_id="E102")
    assert profile_res.route == "employee_db"
    assert profile_res.tool_used == "get_employee_profile"
    assert "Maya Lin" in profile_res.answer
    assert "Product Design" in profile_res.answer

    asset_res = run_helpdesk_agent("What laptop is assigned to employee E101?", employee_id="E101")
    assert asset_res.route == "employee_db"
    assert asset_res.tool_used == "get_employee_it_assets"
    assert "MacBook Pro" in asset_res.answer

    ticket_res = run_helpdesk_agent("Show my existing helpdesk tickets.", employee_id="E101")
    assert ticket_res.route == "employee_db"
    assert ticket_res.tool_used == "get_employee_tickets"
    assert "TKT-2026-0001" in ticket_res.answer


def test_api_health_tickets_and_reindex_endpoints(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from app.api.main import app
    from app.config import get_settings

    ticket_file = tmp_path / "api_tickets.json"
    monkeypatch.setenv("MOCK_TICKETS_PATH", str(ticket_file))
    get_settings.cache_clear()

    client = TestClient(app)

    try:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert "db_backend" in health_data
        assert "db_error" in health_data

        create_resp = client.post(
            "/tickets",
            json={
                "employee_id": "E102",
                "category": "IT",
                "priority": "P2",
                "subject": "Monitor adapter request",
                "description": "Need a USB-C to HDMI adapter for office desk.",
            },
        )
        assert create_resp.status_code == 200
        created = create_resp.json()["ticket"]
        assert created["ticket_id"].startswith("TKT-2026-")

        list_resp = client.get("/tickets", params={"employee_id": "E102"})
        assert list_resp.status_code == 200
        assert any(t["ticket_id"] == created["ticket_id"] for t in list_resp.json()["tickets"])

        bad_list_resp = client.get("/tickets", params={"employee_id": "INVALID"})
        assert bad_list_resp.status_code == 400

        reindex_resp = client.post("/policies/reindex")
        assert reindex_resp.status_code == 200
        assert reindex_resp.json()["reindexed_chunks"] >= 20
    finally:
        monkeypatch.delenv("MOCK_TICKETS_PATH", raising=False)
        get_settings.cache_clear()
