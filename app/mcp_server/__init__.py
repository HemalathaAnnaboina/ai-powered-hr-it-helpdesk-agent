"""PostgreSQL MCP Server and Client package for safe read-only employee data access."""

from app.mcp_server.client import call_mcp_tool, call_mcp_tool_sync, list_mcp_tools

__all__ = ["call_mcp_tool", "call_mcp_tool_sync", "list_mcp_tools"]
