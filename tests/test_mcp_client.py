"""Offline tests for the stdio MCP client and prompt loading."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from agent.mcp_client import MCPToolClient, load_tool_descriptions
from agent.models import ToolDefinition

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshot"
EXPECTED_TOOL_NAMES = {
    "search_targets",
    "get_association_evidence",
    "get_tractability",
    "get_safety_liabilities",
    "get_drugs_and_clinical_stage",
    "compare_targets",
    "resolve_identifier",
    "lookup_field_definition",
    "retrieve_passages",
}


@pytest.fixture(scope="module")
def session_outputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    trace_path = tmp_path_factory.mktemp("mcp_client_trace") / "trace.jsonl"

    async def _exercise() -> tuple[list[ToolDefinition], dict[str, Any]]:
        async with MCPToolClient(SNAPSHOT_DIR, trace_path=trace_path) as client:
            tools = await client.list_tools()
            response = await client.call_tool(
                "resolve_identifier", {"identifier": "MODY2"}
            )
        return tools, response

    tools, response = asyncio.run(_exercise())
    return {"tools": tools, "response": response, "trace_path": trace_path}


def test_list_tools_returns_nine_tools_with_input_schemas(
    session_outputs: dict[str, Any],
) -> None:
    tools = session_outputs["tools"]
    assert len(tools) == 9
    assert {tool.name for tool in tools} == EXPECTED_TOOL_NAMES
    assert all(isinstance(tool, ToolDefinition) for tool in tools)
    assert all(isinstance(tool.input_schema, dict) for tool in tools)

    by_name = {tool.name: tool for tool in tools}
    resolve_schema = by_name["resolve_identifier"].input_schema
    assert resolve_schema.get("type") == "object"
    assert "identifier" in resolve_schema.get("properties", {})
    assert "identifier" in resolve_schema.get("required", [])


def test_call_tool_resolve_identifier_returns_ok_with_record_ids(
    session_outputs: dict[str, Any],
) -> None:
    response = session_outputs["response"]
    assert response["status"] == "ok"
    assert response["record_ids"] == ["ENSG00000106633"]
    assert response["approvedSymbol"] == "GCK"


def test_trace_file_records_tool_call_with_record_ids(
    session_outputs: dict[str, Any],
) -> None:
    trace_path: Path = session_outputs["trace_path"]
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines if line.strip()]
    matches = [entry for entry in entries if entry.get("tool") == "resolve_identifier"]
    assert len(matches) == 1
    entry = matches[0]
    assert entry["arguments"] == {"identifier": "MODY2"}
    assert entry["status"] == "ok"
    assert entry["record_ids"] == session_outputs["response"]["record_ids"]


def test_load_tool_descriptions_covers_all_nine_tools() -> None:
    descriptions = load_tool_descriptions()
    assert set(descriptions) == EXPECTED_TOOL_NAMES
    assert all(isinstance(text, str) and text.strip() for text in descriptions.values())


def test_load_tool_descriptions_rejects_missing_or_malformed_file(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError):
        load_tool_descriptions(tmp_path / "missing.json")

    malformed = tmp_path / "malformed.json"
    malformed.write_text('["not", "an", "object"]', encoding="utf-8")
    with pytest.raises(ValueError):
        load_tool_descriptions(malformed)

    bad_value = tmp_path / "bad_value.json"
    bad_value.write_text('{"search_targets": 1}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_tool_descriptions(bad_value)
