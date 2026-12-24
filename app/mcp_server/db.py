"""Read-only PostgreSQL connector (with optional SQLite mirror fallback) and mock ticket store."""

from __future__ import annotations

import contextlib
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
from app.schemas import MCPTicketCreateInput, normalize_and_validate_employee_id
from db.seed import seed_sqlite_fallback

logger = logging.getLogger(__name__)

EMPLOYEE_ID_RE = re.compile(r"E\d{3,6}", re.ASCII)
FORBIDDEN_SQL_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|exec|execute|copy|pg_sleep|information_schema)\b",
    re.IGNORECASE,
)
_DB_URI_SECRET_RE = re.compile(r"postgresql(?:\+\w+)?://[^\s\"']+")


def _sanitize_error_message(message: str) -> str:
    """Strip connection URIs/credentials from error text before propagating."""
    return _DB_URI_SECRET_RE.sub("[REDACTED_DB_URI]", message)


def validate_employee_id(employee_id: str | None) -> str:
    """Normalize and validate an employee ID like E102 using full-match validation."""
    return normalize_and_validate_employee_id(employee_id)


def assert_read_only_sql(query: str) -> None:
    """Defense-in-depth SQL check ensuring only single parameterized SELECT queries run."""
    stripped = query.strip()
    if not stripped.lower().startswith("select"):
        raise PermissionError("Only SELECT queries are permitted on the read-only database layer.")
    if ";" in stripped.rstrip(";"):
        raise PermissionError("Multiple SQL statements are prohibited.")
    if FORBIDDEN_SQL_RE.search(stripped):
        raise PermissionError("Forbidden SQL keyword detected in read-only query.")


def _connect_postgres(database_url: str, *, row_factory: Any = None) -> psycopg.Connection[Any]:
    """Open a read-only PostgreSQL connection."""
    kwargs: dict[str, Any] = {
        "connect_timeout": 1,
        "options": "-c default_transaction_read_only=on",
    }
    if row_factory is not None:
        kwargs["row_factory"] = row_factory
    return psycopg.connect(database_url, **kwargs)


def _open_sqlite_readonly(sqlite_path: Path) -> sqlite3.Connection:
    """Open the SQLite fallback database strictly read-only via URI mode=ro and PRAGMA query_only."""
    if not sqlite_path.exists():
        seed_sqlite_fallback(sqlite_path)

    uri = f"file:{sqlite_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only = ON")
    conn.row_factory = sqlite3.Row
    return conn


def _execute_sqlite_readonly(
    sqlite_path: Path,
    sqlite_sql: str,
    params: tuple[Any, ...],
) -> list[dict[str, Any]]:
    """Execute a parameterized SELECT query against the read-only SQLite fallback."""
    with contextlib.closing(_open_sqlite_readonly(sqlite_path)) as conn:
        cur = conn.execute(sqlite_sql, params)
        return [dict(r) for r in cur.fetchall()]


def detect_db_status() -> dict[str, str | None]:
    """Return active DB backend and sanitized connection error (if PostgreSQL is unreachable)."""
    settings = get_settings()
    try:
        conn = _connect_postgres(settings.database_url)
    except (psycopg.OperationalError, OSError) as exc:
        err = _sanitize_error_message(str(exc))
        if settings.allow_sqlite_fallback:
            return {"backend": "sqlite-fallback", "error": err}
        return {"backend": "unavailable", "error": err}

    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return {"backend": "postgresql", "error": None}
    except psycopg.Error as exc:
        logger.error("PostgreSQL health probe query failed: %s", exc)
        raise


def detect_db_backend() -> str:
    """Return 'postgresql' if Postgres is reachable, else 'sqlite-fallback' or 'unavailable'."""
    return str(detect_db_status()["backend"])


def execute_read_only_query(pg_sql: str, sqlite_sql: str, params: tuple[Any, ...]) -> tuple[list[dict[str, Any]], str]:
    """Execute a parameterized read-only SELECT query on PostgreSQL (or SQLite fallback).

    Falls back to SQLite ONLY when PostgreSQL connectivity fails and fallback is enabled.
    SQL execution or programming errors on an active PostgreSQL connection are propagated.

    Returns (rows, backend_name).
    """
    assert_read_only_sql(pg_sql)
    assert_read_only_sql(sqlite_sql)
    settings = get_settings()

    try:
        conn = _connect_postgres(settings.database_url, row_factory=dict_row)
    except (psycopg.OperationalError, OSError) as exc:
        if not settings.allow_sqlite_fallback:
            raise RuntimeError(
                f"PostgreSQL connection failed and fallback disabled: {_sanitize_error_message(str(exc))}"
            ) from exc

        logger.warning("PostgreSQL unreachable (%s); using read-only SQLite fallback.", _sanitize_error_message(str(exc)))
        rows = _execute_sqlite_readonly(Path(settings.sqlite_fallback_path), sqlite_sql, params)
        return rows, "sqlite-fallback"

    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(pg_sql, params)
                rows = [dict(r) for r in cur.fetchall()]
                return rows, "postgresql"
    except psycopg.Error as exc:
        logger.error("PostgreSQL query execution failed: %s", exc)
        raise


def _load_mock_tickets_file(tickets_path: Path) -> list[dict[str, Any]]:
    """Load and validate the mock ticket JSON array without overwriting corrupted files."""
    if not tickets_path.exists():
        return []

    raw = tickets_path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.error("Corrupted ticket JSON store at '%s': %s", tickets_path, exc)
        raise ValueError(
            f"Ticket store '{tickets_path}' contains corrupted JSON; refusing to overwrite existing data."
        ) from exc

    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        logger.error("Invalid ticket JSON structure at '%s': expected a list of objects.", tickets_path)
        raise ValueError(
            f"Ticket store '{tickets_path}' has invalid structure; expected a JSON list of ticket objects."
        )
    return data


def create_mock_ticket_record(
    employee_id: str,
    category: str,
    priority: str,
    subject: str,
    description: str,
) -> dict[str, Any]:
    """Persist a validated mock helpdesk ticket to JSON store (keeps SQL layer strictly read-only)."""
    validated = MCPTicketCreateInput(
        employee_id=employee_id,
        category=category,
        priority=priority,
        subject=subject,
        description=description,
    )
    settings = get_settings()
    tickets_path = Path(settings.mock_tickets_path)
    tickets_path.parent.mkdir(parents=True, exist_ok=True)

    existing = _load_mock_tickets_file(tickets_path)

    ticket = {
        "ticket_id": f"TKT-2026-{uuid.uuid4().hex[:6].upper()}",
        "employee_id": validated.employee_id,
        "category": validated.category,
        "priority": validated.priority,
        "subject": validated.subject,
        "description": validated.description,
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
    items = _load_mock_tickets_file(tickets_path)
    if employee_id:
        emp_id = validate_employee_id(employee_id)
        return [t for t in items if str(t.get("employee_id", "")).upper() == emp_id]
    return items
