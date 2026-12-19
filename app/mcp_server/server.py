"""Official MCP Server exposing read-only PostgreSQL employee tools and mock ticket tool."""

from __future__ import annotations

import json
import logging
from typing import Any

from mcp.server.mcpserver import MCPServer
from pydantic import ValidationError

from app.guardrails.output_guard import redact_pii
from app.mcp_server.db import (
    create_mock_ticket_record,
    execute_read_only_query,
    list_mock_tickets,
)
from app.schemas import MCPEmployeeLookupInput, MCPTicketCreateInput

logger = logging.getLogger(__name__)

mcp = MCPServer("hr-it-postgres-mcp-server")

_RESTRICTED_KEYS = frozenset(
    {
        "email",
        "phone",
        "ssn",
        "salary",
        "password",
        "password_hash",
        "bank_account",
        "serial_number",
        "db_uri",
        "connection_string",
    }
)
_PRESERVE_RAW_KEYS = frozenset({"employee_id", "ticket_id", "asset_id", "created_at", "assigned_date", "warranty_expiry"})


def _sanitize_value(value: Any, *, key: str | None = None) -> Any:
    """Recursively strip restricted PII fields and redact PII/secrets from strings."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            if str(k).lower() in _RESTRICTED_KEYS:
                continue
            sanitized[k] = _sanitize_value(v, key=str(k))
        return sanitized
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, str):
        if key in _PRESERVE_RAW_KEYS:
            return value
        redacted, _ = redact_pii(value)
        return redacted
    return value


def _safe_json(payload: dict[str, Any]) -> str:
    """Sanitize an MCP response dictionary and serialize it to JSON."""
    cleaned = _sanitize_value(payload)
    return json.dumps(cleaned, default=str)


def _format_validation_error(exc: ValidationError) -> str:
    """Convert Pydantic ValidationError into a concise, safe user-facing message."""
    first = exc.errors()[0] if exc.errors() else {}
    loc = ".".join(str(p) for p in first.get("loc", ()))
    err_type = first.get("type", "")
    if err_type == "extra_forbidden":
        return f"Unexpected field '{loc}' is not allowed."
    if err_type in {"string_too_long", "too_long"}:
        return f"Input field '{loc}' exceeds maximum allowed length."
    if err_type in {"string_too_short", "too_short"}:
        return f"Input field '{loc}' is shorter than minimum required length."
    if err_type == "string_type":
        return f"Input field '{loc}' must be a string."
    msg = str(first.get("msg", "Invalid input."))
    return msg.replace("Value error, ", "")


def _authorize(requester_employee_id: Any, target_employee_id: Any) -> tuple[bool, str, str]:
    """Validate MCP lookup inputs strictly and enforce self-service authorization."""
    try:
        validated = MCPEmployeeLookupInput(
            target_employee_id=target_employee_id,
            requester_employee_id=requester_employee_id,
        )
    except ValidationError as exc:
        return False, "", f"Invalid request parameters: {_format_validation_error(exc)}"

    if validated.requester_employee_id != validated.target_employee_id:
        return (
            False,
            validated.requester_employee_id,
            (
                f"Access denied: Employee {validated.requester_employee_id} is not authorized "
                f"to view private records for {validated.target_employee_id}."
            ),
        )
    return True, validated.target_employee_id, ""


def _run_employee_select(
    *,
    requester_employee_id: Any,
    target_employee_id: Any,
    pg_sql: str,
    sqlite_sql: str,
) -> tuple[bool, str, list[dict[str, Any]], str, str]:
    """Authorize and run a single-employee parameterized SELECT safely."""
    ok, emp_id, err = _authorize(requester_employee_id, target_employee_id)
    if not ok:
        return False, emp_id, [], "", err

    try:
        rows, backend = execute_read_only_query(
            pg_sql=pg_sql,
            sqlite_sql=sqlite_sql,
            params=(emp_id,),
        )
        return True, emp_id, rows, backend, ""
    except Exception:
        logger.exception("Read-only MCP query failed for employee %s", emp_id)
        return (
            True,
            emp_id,
            [],
            "",
            "Unable to retrieve employee records due to an internal database error.",
        )


@mcp.tool()
def get_leave_balance(target_employee_id: str, requester_employee_id: str) -> str:
    """Retrieve annual and sick leave balances for an authorized employee (read-only)."""
    ok, emp_id, rows, backend, err = _run_employee_select(
        requester_employee_id=requester_employee_id,
        target_employee_id=target_employee_id,
        pg_sql=(
            "SELECT employee_id, full_name, department, annual_leave_total, "
            "annual_leave_used, annual_leave_remaining, sick_leave_remaining "
            "FROM employees WHERE employee_id = %s"
        ),
        sqlite_sql=(
            "SELECT employee_id, full_name, department, annual_leave_total, "
            "annual_leave_used, annual_leave_remaining, sick_leave_remaining "
            "FROM employees WHERE employee_id = ?"
        ),
    )
    if not ok:
        return _safe_json({"authorized": False, "error": err})
    if err:
        return _safe_json({"authorized": True, "found": False, "error": err})
    if not rows:
        return _safe_json(
            {"authorized": True, "found": False, "error": f"Employee {emp_id} not found.", "db_backend": backend}
        )

    record: dict[str, Any] = dict(rows[0])
    record["authorized"] = True
    record["found"] = True
    record["db_backend"] = backend
    return _safe_json(record)


@mcp.tool()
def get_employee_profile(target_employee_id: str, requester_employee_id: str) -> str:
    """Retrieve non-PII workplace profile details for an authorized employee (read-only)."""
    ok, emp_id, rows, backend, err = _run_employee_select(
        requester_employee_id=requester_employee_id,
        target_employee_id=target_employee_id,
        pg_sql=(
            "SELECT employee_id, full_name, department, role_title, manager_name, "
            "work_location, employment_type, annual_leave_total, annual_leave_used, "
            "annual_leave_remaining, sick_leave_remaining, wfh_days_used_this_week, hire_date "
            "FROM employees WHERE employee_id = %s"
        ),
        sqlite_sql=(
            "SELECT employee_id, full_name, department, role_title, manager_name, "
            "work_location, employment_type, annual_leave_total, annual_leave_used, "
            "annual_leave_remaining, sick_leave_remaining, wfh_days_used_this_week, hire_date "
            "FROM employees WHERE employee_id = ?"
        ),
    )
    if not ok:
        return _safe_json({"authorized": False, "error": err})
    if err:
        return _safe_json({"authorized": True, "found": False, "error": err})
    if not rows:
        return _safe_json(
            {"authorized": True, "found": False, "error": f"Employee {emp_id} not found.", "db_backend": backend}
        )

    record: dict[str, Any] = dict(rows[0])
    record["authorized"] = True
    record["found"] = True
    record["db_backend"] = backend
    return _safe_json(record)


@mcp.tool()
def get_employee_it_assets(target_employee_id: str, requester_employee_id: str) -> str:
    """Retrieve assigned IT hardware and VPN status for an authorized employee (read-only)."""
    ok, emp_id, rows, backend, err = _run_employee_select(
        requester_employee_id=requester_employee_id,
        target_employee_id=target_employee_id,
        pg_sql=(
            "SELECT asset_id, employee_id, device_type, model_name, "
            "assigned_date, warranty_expiry, vpn_status "
            "FROM it_assets WHERE employee_id = %s"
        ),
        sqlite_sql=(
            "SELECT asset_id, employee_id, device_type, model_name, "
            "assigned_date, warranty_expiry, vpn_status "
            "FROM it_assets WHERE employee_id = ?"
        ),
    )
    if not ok:
        return _safe_json({"authorized": False, "error": err})
    if err:
        return _safe_json({"authorized": True, "employee_id": emp_id, "assets": [], "error": err})

    return _safe_json(
        {
            "authorized": True,
            "employee_id": emp_id,
            "assets": rows,
            "db_backend": backend,
        }
    )


@mcp.tool()
def get_employee_tickets(target_employee_id: str, requester_employee_id: str) -> str:
    """Retrieve existing HR/IT helpdesk tickets for an authorized employee (read-only)."""
    ok, emp_id, rows, backend, err = _run_employee_select(
        requester_employee_id=requester_employee_id,
        target_employee_id=target_employee_id,
        pg_sql=(
            "SELECT ticket_id, employee_id, category, priority, subject, status, created_at "
            "FROM helpdesk_tickets WHERE employee_id = %s ORDER BY created_at DESC"
        ),
        sqlite_sql=(
            "SELECT ticket_id, employee_id, category, priority, subject, status, created_at "
            "FROM helpdesk_tickets WHERE employee_id = ? ORDER BY created_at DESC"
        ),
    )
    if not ok:
        return _safe_json({"authorized": False, "error": err})
    if err:
        return _safe_json({"authorized": True, "employee_id": emp_id, "tickets": [], "error": err})

    try:
        mock_rows = list_mock_tickets(emp_id)
    except Exception:
        logger.exception("Failed reading mock ticket store for %s", emp_id)
        return _safe_json(
            {
                "authorized": True,
                "employee_id": emp_id,
                "tickets": rows,
                "db_backend": backend,
                "error": "Unable to load supplemental mock ticket records.",
            }
        )

    return _safe_json(
        {
            "authorized": True,
            "employee_id": emp_id,
            "tickets": rows + mock_rows,
            "db_backend": backend,
        }
    )


@mcp.tool()
def create_ticket(
    employee_id: str,
    category: str,
    priority: str,
    subject: str,
    description: str,
    requester_employee_id: str | None = None,
) -> str:
    """Create a mock HR/IT support ticket for unresolved employee issues."""
    try:
        validated = MCPTicketCreateInput(
            employee_id=employee_id,
            category=category,
            priority=priority,
            subject=subject,
            description=description,
            requester_employee_id=requester_employee_id,
        )
    except ValidationError as exc:
        return _safe_json({"created": False, "error": _format_validation_error(exc)})

    if (
        validated.requester_employee_id is not None
        and validated.requester_employee_id != validated.employee_id
    ):
        return _safe_json(
            {
                "created": False,
                "authorized": False,
                "error": (
                    f"Access denied: Employee {validated.requester_employee_id} is not authorized "
                    f"to create or modify records for {validated.employee_id}."
                ),
            }
        )

    try:
        ticket = create_mock_ticket_record(
            employee_id=validated.employee_id,
            category=validated.category,
            priority=validated.priority,
            subject=validated.subject,
            description=validated.description,
        )
    except ValueError:
        return _safe_json(
            {
                "created": False,
                "error": "Unable to persist ticket because the ticket store is invalid or corrupted.",
            }
        )
    except Exception:
        logger.exception("Unexpected error creating mock ticket for %s", validated.employee_id)
        return _safe_json({"created": False, "error": "Unable to create ticket due to an internal error."})

    return _safe_json({"created": True, "ticket": ticket})


if __name__ == "__main__":
    mcp.run(transport="stdio")
