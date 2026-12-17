"""Read-only PostgreSQL connector (with optional SQLite mirror fallback) and mock ticket store."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

from app.config import get_settings
from db.seed import seed_sqlite_fallback

logger = logging.getLogger(__name__)

EMPLOYEE_ID_RE = re.compile(r"^E\d{3,6}$", re.IGNORECASE)
FORBIDDEN_SQL_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|exec|execute|copy|pg_sleep|information_schema)\b",
    re.IGNORECASE,
)


def validate_employee_id(employee_id: str | None) -> str:
    """Normalize and validate an employee ID like E102."""
    cleaned = (employee_id or "").strip().upper()
    if not EMPLOYEE_ID_RE.match(cleaned):
        raise ValueError(f"Invalid employee ID format: '{employee_id}'. Expected format like E102.")
    return cleaned


def assert_read_only_sql(query: str) -> None:
    """Defense-in-depth SQL check ensuring only single parameterized SELECT queries run."""
    stripped = query.strip()
    if not stripped.lower().startswith("select"):
        raise PermissionError("Only SELECT queries are permitted on the read-only database layer.")
    if ";" in stripped.rstrip(";"):
        raise PermissionError("Multiple SQL statements are prohibited.")
    if FORBIDDEN_SQL_RE.search(stripped):
        raise PermissionError("Forbidden SQL keyword detected in read-only query.")


def detect_db_backend() -> str:
    """Return 'postgresql' if Postgres is reachable, else 'sqlite-fallback' or 'unavailable'."""
    settings = get_settings()
    try:
        with psycopg.connect(settings.database_url, connect_timeout=1) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return "postgresql"
    except Exception:
        if settings.allow_sqlite_fallback:
            return "sqlite-fallback"
        return "unavailable"


def execute_read_only_query(pg_sql: str, sqlite_sql: str, params: tuple[Any, ...]) -> tuple[list[dict[str, Any]], str]:
    """Execute a parameterized read-only SELECT query on PostgreSQL (or SQLite fallback).

    Returns (rows, backend_name).
    """
    assert_read_only_sql(pg_sql)
    assert_read_only_sql(sqlite_sql)
    settings = get_settings()

    try:
        with psycopg.connect(
            settings.database_url,
            connect_timeout=1,
            options="-c default_transaction_read_only=on",
            row_factory=dict_row,
        ) as conn:
            with conn.cursor() as cur:
                cur.execute(pg_sql, params)
                rows = [dict(r) for r in cur.fetchall()]
                return rows, "postgresql"
    except Exception as exc:
        if not settings.allow_sqlite_fallback:
            raise RuntimeError(f"PostgreSQL connection failed and fallback disabled: {exc}") from exc

        logger.warning("PostgreSQL unreachable (%s); using read-only SQLite fallback.", exc)
        sqlite_path = Path(settings.sqlite_fallback_path)
        if not sqlite_path.exists():
            seed_sqlite_fallback(sqlite_path)

        uri = f"file:{sqlite_path.resolve().as_posix()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(sqlite_sql, params)
            rows = [dict(r) for r in cur.fetchall()]
            return rows, "sqlite-fallback"


def create_mock_ticket_record(
    employee_id: str,
    category: str,
    priority: str,
    subject: str,
    description: str,
) -> dict[str, Any]:
    """Persist a mock helpdesk ticket to JSON store (keeps SQL layer strictly read-only)."""
    emp_id = validate_employee_id(employee_id)
    settings = get_settings()
    tickets_path = Path(settings.mock_tickets_path)
    tickets_path.parent.mkdir(parents=True, exist_ok=True)

    existing: list[dict[str, Any]] = []
    if tickets_path.exists():
        try:
            existing = json.loads(tickets_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = []

    ticket = {
        "ticket_id": f"TKT-2026-{uuid.uuid4().hex[:6].upper()}",
        "employee_id": emp_id,
        "category": category.upper() if category.upper() in {"HR", "IT"} else "IT",
        "priority": priority.upper() if priority.upper() in {"P1", "P2", "P3"} else "P3",
        "subject": subject.strip()[:200],
        "description": description.strip()[:2000],
        "status": "OPEN",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "mock_create_ticket_tool",
    }
    existing.append(ticket)
    tickets_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return ticket


def list_mock_tickets(employee_id: str | None = None) -> list[dict[str, Any]]:
    """Return mock tickets optionally filtered by employee_id."""
    settings = get_settings()
    tickets_path = Path(settings.mock_tickets_path)
    if not tickets_path.exists():
        return []
    try:
        items = json.loads(tickets_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if employee_id:
        emp_id = validate_employee_id(employee_id)
        return [t for t in items if str(t.get("employee_id", "")).upper() == emp_id]
    return items
