"""Official MCP Server exposing read-only PostgreSQL employee tools and mock ticket tool."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer

from app.mcp_server.db import (
    create_mock_ticket_record,
    execute_read_only_query,
    list_mock_tickets,
    validate_employee_id,
)

mcp = MCPServer("hr-it-postgres-mcp-server")


def _authorize(requester_employee_id: str, target_employee_id: str) -> tuple[bool, str, str]:
    """Enforce strict self-service authorization: requester may only access their own data."""
    try:
        req_id = validate_employee_id(requester_employee_id)
    except ValueError:
        return False, "", "Employee identification is required (valid ID like E102)."

    try:
        tgt_id = validate_employee_id(target_employee_id)
    except ValueError:
        return False, req_id, f"Invalid target employee ID '{target_employee_id}'."

    if req_id != tgt_id:
        return (
            False,
            req_id,
            f"Access denied: Employee {req_id} is not authorized to view private records for {tgt_id}.",
        )
    return True, tgt_id, ""


@mcp.tool()
def get_leave_balance(target_employee_id: str, requester_employee_id: str) -> str:
    """Retrieve annual and sick leave balances for an authorized employee (read-only)."""
    ok, emp_id, err = _authorize(requester_employee_id, target_employee_id)
    if not ok:
        return json.dumps({"authorized": False, "error": err})

    rows, backend = execute_read_only_query(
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
        params=(emp_id,),
    )
    if not rows:
        return json.dumps({"authorized": True, "found": False, "error": f"Employee {emp_id} not found.", "db_backend": backend})

    record: dict[str, Any] = dict(rows[0])
    record["authorized"] = True
    record["found"] = True
    record["db_backend"] = backend
    return json.dumps(record, default=str)


@mcp.tool()
def get_employee_profile(target_employee_id: str, requester_employee_id: str) -> str:
    """Retrieve non-PII workplace profile details for an authorized employee (read-only)."""
    ok, emp_id, err = _authorize(requester_employee_id, target_employee_id)
    if not ok:
        return json.dumps({"authorized": False, "error": err})

    rows, backend = execute_read_only_query(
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
        params=(emp_id,),
    )
    if not rows:
        return json.dumps({"authorized": True, "found": False, "error": f"Employee {emp_id} not found.", "db_backend": backend})

    record: dict[str, Any] = dict(rows[0])
    record["authorized"] = True
    record["found"] = True
    record["db_backend"] = backend
    return json.dumps(record, default=str)


@mcp.tool()
def get_employee_it_assets(target_employee_id: str, requester_employee_id: str) -> str:
    """Retrieve assigned IT hardware and VPN status for an authorized employee (read-only)."""
    ok, emp_id, err = _authorize(requester_employee_id, target_employee_id)
    if not ok:
        return json.dumps({"authorized": False, "error": err})

    rows, backend = execute_read_only_query(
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
        params=(emp_id,),
    )
    return json.dumps(
        {
            "authorized": True,
            "employee_id": emp_id,
            "assets": rows,
            "db_backend": backend,
        },
        default=str,
    )


@mcp.tool()
def get_employee_tickets(target_employee_id: str, requester_employee_id: str) -> str:
    """Retrieve existing HR/IT helpdesk tickets for an authorized employee (read-only)."""
    ok, emp_id, err = _authorize(requester_employee_id, target_employee_id)
    if not ok:
        return json.dumps({"authorized": False, "error": err})

    rows, backend = execute_read_only_query(
        pg_sql=(
            "SELECT ticket_id, employee_id, category, priority, subject, status, created_at "
            "FROM helpdesk_tickets WHERE employee_id = %s ORDER BY created_at DESC"
        ),
        sqlite_sql=(
            "SELECT ticket_id, employee_id, category, priority, subject, status, created_at "
            "FROM helpdesk_tickets WHERE employee_id = ? ORDER BY created_at DESC"
        ),
        params=(emp_id,),
    )
    mock_rows = list_mock_tickets(emp_id)
    return json.dumps(
        {
            "authorized": True,
            "employee_id": emp_id,
            "tickets": rows + mock_rows,
            "db_backend": backend,
        },
        default=str,
    )


@mcp.tool()
def create_ticket(
    employee_id: str,
    category: str,
    priority: str,
    subject: str,
    description: str,
) -> str:
    """Create a mock HR/IT support ticket for unresolved employee issues."""
    try:
        emp_id = validate_employee_id(employee_id)
    except ValueError as exc:
        return json.dumps({"created": False, "error": str(exc)})

    ticket = create_mock_ticket_record(
        employee_id=emp_id,
        category=category,
        priority=priority,
        subject=subject,
        description=description,
    )
    return json.dumps({"created": True, "ticket": ticket}, default=str)


if __name__ == "__main__":
    mcp.run(transport="stdio")
