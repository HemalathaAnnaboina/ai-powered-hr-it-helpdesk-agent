"""MCP Client wrapper communicating with the PostgreSQL MCP Server over stdio."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import ValidationError

from app.config import get_settings
from app.guardrails.output_guard import redact_pii
from app.schemas import MCPEmployeeLookupInput, MCPTicketCreateInput

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

EMPLOYEE_LOOKUP_TOOLS = frozenset(
    {
        "get_leave_balance",
        "get_employee_profile",
        "get_employee_it_assets",
        "get_employee_tickets",
    }
)
ALLOWED_MCP_TOOLS = EMPLOYEE_LOOKUP_TOOLS | frozenset({"create_ticket"})


def _server_params() -> StdioServerParameters:
    settings = get_settings()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", settings.mcp_server_module],
        env=env,
        cwd=str(PROJECT_ROOT),
    )


def _validate_client_arguments(tool_name: str, arguments: Any) -> dict[str, Any] | None:
    """Validate tool name and arguments before invoking the MCP subprocess.

    Returns an error dict on failure, or None when valid.
    """
    if not isinstance(tool_name, str) or tool_name not in ALLOWED_MCP_TOOLS:
        return {"authorized": False, "error": "Requested MCP tool is not permitted."}

    if not isinstance(arguments, dict):
        return {"authorized": False, "error": "MCP tool arguments must be a dictionary."}

    try:
        if tool_name in EMPLOYEE_LOOKUP_TOOLS:
            MCPEmployeeLookupInput(**arguments)
        elif tool_name == "create_ticket":
            MCPTicketCreateInput(**arguments)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", ()))
        msg = str(first.get("msg", "Invalid tool arguments.")).replace("Value error, ", "")
        err_msg = f"Invalid MCP arguments ({loc}): {msg}" if loc else f"Invalid MCP arguments: {msg}"
        if tool_name == "create_ticket":
            return {"created": False, "error": err_msg}
        return {"authorized": False, "error": err_msg}

    return None


def _sanitize_client_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensure no leaked credentials or raw tracebacks escape from raw MCP responses."""
    sanitized: dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, str):
            redacted, _ = redact_pii(v)
            sanitized[k] = redacted
        elif isinstance(v, dict):
            sanitized[k] = _sanitize_client_payload(v)
        elif isinstance(v, list):
            sanitized[k] = [
                _sanitize_client_payload(item) if isinstance(item, dict) else item
                for item in v
            ]
        else:
            sanitized[k] = v
    return sanitized


async def list_mcp_tools() -> list[str]:
    """List tool names advertised by the PostgreSQL MCP Server."""
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.list_tools()
            return [t.name for t in result.tools]


async def call_mcp_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Invoke an MCP tool over stdio with strict input validation and output sanitization."""
    validation_err = _validate_client_arguments(tool_name, arguments)
    if validation_err is not None:
        return validation_err

    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            if not result.content:
                return {"error": "Empty response from MCP server."}
            text_parts = [getattr(item, "text", str(item)) for item in result.content]
            raw = "\n".join(text_parts).strip()
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return _sanitize_client_payload(parsed)
                return {"error": "Unexpected response format from MCP server."}
            except json.JSONDecodeError:
                redacted, _ = redact_pii(raw)
                return {"error": f"Non-JSON response from MCP server: {redacted[:200]}"}


def call_mcp_tool_sync(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Synchronous helper safe to call whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
        in_running_loop = True
    except RuntimeError:
        in_running_loop = False

    if not in_running_loop:
        return asyncio.run(call_mcp_tool(tool_name, arguments))

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, call_mcp_tool(tool_name, arguments))
        return future.result(timeout=30)
