"""Factory for the snapshot-backed MCP server."""

from __future__ import annotations

from pathlib import Path

from mcp.server.mcpserver import MCPServer

from mcp_server.store import SnapshotStore
from mcp_server.tools import TOOL_DESCRIPTIONS, TOOL_NAMES, SnapshotTools

SERVER_NAME = "target-evidence-audit"
SERVER_INSTRUCTIONS = (
    "Target-evidence tools over a pinned offline Open Targets snapshot. "
    "Every response includes a status and the snapshot record ids it returned. "
    "Use no_record or not_found honestly; never fill gaps from memory."
)


def build_tools(
    snapshot_dir: str | Path | None = None,
    *,
    store: SnapshotStore | None = None,
    trace_path: str | Path | None = None,
) -> SnapshotTools:
    """Build the tool service, reusing a store when supplied."""

    if store is None:
        store = SnapshotStore(snapshot_dir, trace_path=trace_path)
    return SnapshotTools(store)


def create_server(
    snapshot_dir: str | Path | None = None,
    *,
    store: SnapshotStore | None = None,
    trace_path: str | Path | None = None,
) -> MCPServer:
    """Create an MCPServer with all nine snapshot tools registered."""

    tools = build_tools(snapshot_dir, store=store, trace_path=trace_path)
    server = MCPServer(name=SERVER_NAME, instructions=SERVER_INSTRUCTIONS)
    for tool_name in TOOL_NAMES:
        server.add_tool(
            getattr(tools, tool_name),
            name=tool_name,
            description=TOOL_DESCRIPTIONS[tool_name],
        )
    return server
