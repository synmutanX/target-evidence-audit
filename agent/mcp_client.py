"""Async stdio client for the snapshot-backed MCP tool server."""

from __future__ import annotations

import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, runtime_checkable

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from agent.models import ToolDefinition

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_TOOL_DESCRIPTIONS_PATH = _PROMPTS_DIR / "tool_descriptions.json"


@runtime_checkable
class ToolExecutor(Protocol):
    """Minimal tool interface used by the agent graph."""

    async def list_tools(self) -> list[ToolDefinition]:
        """Return the tools exposed by the server."""
        ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke one tool and return its structured result."""
        ...


def _text_content(result: Any) -> str:
    parts: list[str] = []
    for item in result.content:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts).strip()


class MCPToolClient:
    """Launch the local MCP server over stdio and call its tools."""

    def __init__(
        self,
        snapshot_dir: str | Path | None = None,
        *,
        trace_path: str | Path | None = None,
        python_executable: str | None = None,
        repo_root: str | Path | None = None,
    ) -> None:
        self.repo_root = (
            Path(repo_root).resolve() if repo_root is not None else _REPO_ROOT
        )
        self.snapshot_dir = (
            Path(snapshot_dir).resolve()
            if snapshot_dir is not None
            else self.repo_root / "data" / "snapshot"
        )
        self.trace_path = (
            Path(trace_path).resolve() if trace_path is not None else None
        )
        self.python_executable = python_executable or sys.executable
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    async def __aenter__(self) -> MCPToolClient:
        if self._stack is not None:
            raise RuntimeError("MCPToolClient is already open")
        args = [
            "-m",
            "mcp_server",
            "--snapshot-dir",
            str(self.snapshot_dir),
        ]
        if self.trace_path is not None:
            args.extend(["--trace", str(self.trace_path)])
        params = StdioServerParameters(
            command=self.python_executable,
            args=args,
            cwd=str(self.repo_root),
        )
        stack = AsyncExitStack()
        try:
            read_stream, write_stream = await stack.enter_async_context(
                stdio_client(params)
            )
            session = await stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await session.initialize()
        except BaseException:
            await stack.aclose()
            raise
        self._stack = stack
        self._session = session
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        stack, self._stack = self._stack, None
        self._session = None
        if stack is not None:
            await stack.aclose()

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise RuntimeError("MCPToolClient is not open; use it as an async context manager")
        return self._session

    async def list_tools(self) -> list[ToolDefinition]:
        session = self._require_session()
        result = await session.list_tools()
        return [
            ToolDefinition(
                name=tool.name,
                description=tool.description or "",
                input_schema=dict(tool.input_schema),
            )
            for tool in result.tools
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        session = self._require_session()
        result = await session.call_tool(name, arguments)
        if result.is_error:
            message = _text_content(result) or f"MCP tool {name!r} returned an error"
            return {"status": "error", "error": message}
        if isinstance(result.structured_content, dict):
            return result.structured_content
        text = _text_content(result)
        if not text:
            raise ValueError(f"MCP tool {name!r} returned no structured content or text")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"MCP tool {name!r} returned non-JSON text content") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"MCP tool {name!r} returned JSON that is not an object")
        return parsed


def load_tool_descriptions(path: str | Path | None = None) -> dict[str, str]:
    """Load and validate tool descriptions from JSON."""

    target = Path(path) if path is not None else DEFAULT_TOOL_DESCRIPTIONS_PATH
    try:
        raw = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Could not read tool descriptions from {target}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed tool descriptions JSON in {target}: {exc}") from exc
    if not isinstance(data, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in data.items()
    ):
        raise ValueError(f"Tool descriptions in {target} must be a JSON object of strings")
    return data
