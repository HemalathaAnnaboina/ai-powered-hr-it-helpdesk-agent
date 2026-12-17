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

from app.config import get_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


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


async def list_mcp_tools() -> list[str]:
    """List tool names advertised by the PostgreSQL MCP Server."""
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.list_tools()
            return [t.name for t in result.tools]


async def call_mcp_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Invoke an MCP tool over stdio and parse its JSON payload."""
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            if not result.content:
                return {"error": "Empty response from MCP server."}
            text_parts = [getattr(item, "text", str(item)) for item in result.content]
            raw = "\n".join(text_parts).strip()
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"raw_text": raw}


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
