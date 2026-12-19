"""Tests for MCP PostgreSQL server tools, read-only enforcement, and authorization."""

import asyncio
import contextlib
import sqlite3
from types import SimpleNamespace

import psycopg
import pytest

from app.agent.graph import run_helpdesk_agent
from app.mcp_server import db as db_module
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
