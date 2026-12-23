"""Offline tests for the LangGraph agent and MCP tool integration."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Any

from agent.graph import TargetEvidenceAgent
from agent.mcp_client import MCPToolClient
from agent.models import LLMResponse, ToolCall, ToolDefinition, Usage
from mcp_server.tools import TOOL_NAMES

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshot"
TRACE_CANARY = "canary-value-that-must-not-appear-in-traces"


def _answer() -> dict[str, Any]:
    return {
        "verdict": "MODY2 resolves to GCK (ENSG00000106633) in the snapshot.",
        "claims": [
            {
                "text": "MODY2 resolves to GCK (ENSG00000106633).",
                "type": "identifier_resolution",
                "subject": "MODY2",
                "predicate": "resolves_to",
                "object": "ENSG00000106633",
                "evidence_ids": ["ENSG00000106633"],
            }
        ],
        "status": "answered",
    }


def _tools() -> list[ToolDefinition]:
    return [
        ToolDefinition(
            name="resolve_identifier",
            description="server resolve description",
            input_schema={
                "type": "object",
                "properties": {"identifier": {"type": "string"}},
            },
        ),
        ToolDefinition(
            name="get_tractability",
            description="server tractability description",
            input_schema={
                "type": "object",
                "properties": {"target": {"type": "string"}},
            },
        ),
        ToolDefinition(
            name="retrieve_passages",
            description="server passages description",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        ),
    ]


def _descriptions() -> dict[str, str]:
    return {
        "resolve_identifier": "Overridden resolve description.",
        "get_tractability": "Overridden tractability description.",
        "retrieve_passages": "Overridden passages description.",
    }


def _response(
    content: str = "",
    *,
    tool_calls: list[ToolCall] | None = None,
    reasoning_content: str | None = None,
    input_tokens: int = 10,
    output_tokens: int = 5,
    cost_usd: float | None = 0.125,
    model: str = "fake-model",
) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=tool_calls or [],
        reasoning_content=reasoning_content,
        model=model,
        provider="fake",
        usage=Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            cost_usd=cost_usd,
        ),
    )


class FakeLLM:
    """Synchronous scripted LLM client implementing complete()."""

    provider = "fake"

    def __init__(
        self,
        responses: list[LLMResponse],
        *,
        model: str = "fake-model",
    ) -> None:
        self.model = model
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.base_url = "https://example.invalid/v1"
        self.api_key = TRACE_CANARY
        self.headers = {"Authorization": f"Bearer {TRACE_CANARY}"}

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition] | None = None,
        *,
        max_tokens: int,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "max_tokens": max_tokens,
            }
        )
        if len(self.calls) > len(self._responses):
            raise AssertionError("fake LLM received more calls than scripted")
        return self._responses[len(self.calls) - 1].model_copy(deep=True)


class FakeToolExecutor:
    """Async tool executor implementing list_tools() and call_tool()."""

    def __init__(
        self,
        tools: list[ToolDefinition],
        results: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self._tools = list(tools)
        self._results = results or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[ToolDefinition]:
        return list(self._tools)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, copy.deepcopy(arguments)))
        if name not in self._results:
            return {"status": "ok", "tool": name, "record_ids": ["REC-1"]}
        return copy.deepcopy(self._results[name])


def test_single_tool_call_round_trip_carries_content_and_reasoning() -> None:
    executor = FakeToolExecutor(
        _tools(),
        {
            "resolve_identifier": {
                "status": "ok",
                "identifier": "MODY2",
                "record_id": "ENSG00000106633",
                "record_ids": ["ENSG00000106633"],
                "approvedSymbol": "GCK",
            }
        },
    )
    llm = FakeLLM(
        [
            _response(
                "",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="resolve_identifier",
                        arguments={"identifier": "MODY2"},
                    )
                ],
                reasoning_content="Resolve MODY2 before answering.",
                input_tokens=11,
                output_tokens=4,
                cost_usd=0.125,
            ),
            _response(
                json.dumps(_answer()),
                input_tokens=21,
                output_tokens=9,
                cost_usd=0.25,
            ),
        ]
    )
    agent = TargetEvidenceAgent(
        llm,
        executor,
        system_prompt="Test system prompt.",
        tool_descriptions=_descriptions(),
        max_output_tokens=333,
    )

    result = asyncio.run(agent.run("Which gene does MODY2 resolve to?"))

    assert result["answer"] == _answer()
    assert result["schema_failure"] is None
    assert result["error"] is None
    assert result["model"] == "fake-model"
    assert result["provider"] == "fake"
    assert result["llm_calls"] == 2
    assert result["tool_calls"] == 1
    assert result["usage"] == {
        "input_tokens": 32,
        "output_tokens": 13,
        "total_tokens": 45,
        "cost_usd": 0.375,
    }
    assert executor.calls == [("resolve_identifier", {"identifier": "MODY2"})]

    first_call = llm.calls[0]
    assert first_call["max_tokens"] == 333
    assert [message["role"] for message in first_call["messages"]] == ["system", "user"]
    assert first_call["messages"][0]["content"] == "Test system prompt."
    assert first_call["tools"][0].description == "Overridden resolve description."

    second_messages = llm.calls[1]["messages"]
    assistants = [
        message
        for message in second_messages
        if message["role"] == "assistant" and message.get("tool_calls")
    ]
    assert len(assistants) == 1
    assistant = assistants[0]
    assert assistant["content"] == ""
    assert assistant["reasoning_content"] == "Resolve MODY2 before answering."
    assert assistant["tool_calls"] == [
        {
            "id": "call_1",
            "name": "resolve_identifier",
            "arguments": {"identifier": "MODY2"},
        }
    ]
    tool_messages = [message for message in second_messages if message["role"] == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_1"
    assert tool_messages[0]["name"] == "resolve_identifier"
    payload = json.loads(tool_messages[0]["content"])
    assert payload["record_ids"] == ["ENSG00000106633"]
    assert payload["approvedSymbol"] == "GCK"


def test_multi_step_tool_sequence_then_answer() -> None:
    executor = FakeToolExecutor(
        _tools(),
        {
            "get_tractability": {"status": "ok", "record_ids": ["TRACT-1"]},
            "retrieve_passages": {"status": "ok", "record_ids": ["PASSAGE-1"]},
        },
    )
    llm = FakeLLM(
        [
            _response(
                "",
                tool_calls=[
                    ToolCall(
                        id="call_a",
                        name="get_tractability",
                        arguments={"target": "GCK"},
                    )
                ],
                reasoning_content="First get tractability.",
            ),
            _response(
                "",
                tool_calls=[
                    ToolCall(
                        id="call_b",
                        name="retrieve_passages",
                        arguments={"query": "GCK diabetes"},
                    )
                ],
                reasoning_content="Then retrieve passages.",
            ),
            _response(json.dumps(_answer())),
        ]
    )
    agent = TargetEvidenceAgent(
        llm,
        executor,
        system_prompt="Test system prompt.",
        tool_descriptions=_descriptions(),
    )

    result = asyncio.run(agent.run("What supports GCK?"))

    assert executor.calls == [
        ("get_tractability", {"target": "GCK"}),
        ("retrieve_passages", {"query": "GCK diabetes"}),
    ]
    assert result["answer"] == _answer()
    assert result["schema_failure"] is None
    assert result["error"] is None
    assert result["llm_calls"] == 3
    assert result["tool_calls"] == 2

    third_messages = llm.calls[2]["messages"]
    tool_messages = [message for message in third_messages if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in tool_messages] == ["call_a", "call_b"]
    assert [message["name"] for message in tool_messages] == [
        "get_tractability",
        "retrieve_passages",
    ]
    assert [json.loads(message["content"])["record_ids"] for message in tool_messages] == [
        ["TRACT-1"],
        ["PASSAGE-1"],
    ]


def test_valid_answer_without_tools() -> None:
    executor = FakeToolExecutor(_tools())
    llm = FakeLLM(
        [
            _response(
                json.dumps(_answer()),
                input_tokens=7,
                output_tokens=3,
                cost_usd=None,
            )
        ]
    )
    agent = TargetEvidenceAgent(
        llm,
        executor,
        system_prompt="Test system prompt.",
        tool_descriptions=_descriptions(),
        max_tool_calls=5,
        max_output_tokens=555,
    )

    result = asyncio.run(agent.run("A question with no tools needed?"))

    assert result["answer"] == _answer()
    assert result["schema_failure"] is None
    assert result["error"] is None
    assert result["llm_calls"] == 1
    assert result["tool_calls"] == 0
    assert executor.calls == []
    assert result["usage"] == {
        "input_tokens": 7,
        "output_tokens": 3,
        "total_tokens": 10,
        "cost_usd": None,
    }
    first_call = llm.calls[0]
    assert first_call["max_tokens"] == 555
    assert len(first_call["tools"]) == 3
    assert [message["role"] for message in first_call["messages"]] == ["system", "user"]


def test_schema_failure_retries_once_then_records_failure() -> None:
    invalid_text = "this is not json"
    executor = FakeToolExecutor(_tools())
    llm = FakeLLM([_response(invalid_text), _response(invalid_text)])
    agent = TargetEvidenceAgent(
        llm,
        executor,
        system_prompt="Test system prompt.",
        tool_descriptions=_descriptions(),
    )

    result = asyncio.run(agent.run("Answer badly?"))

    assert len(llm.calls) == 2
    assert result["answer"] is None
    assert result["error"] is None
    assert result["schema_failure"] is not None
    assert result["schema_failure"]["attempts"] == 2
    assert result["schema_failure"]["raw_text"] == invalid_text
    assert "Invalid JSON" in result["schema_failure"]["error"]
    assert result["llm_calls"] == 2
    assert result["tool_calls"] == 0

    retry_messages = llm.calls[1]["messages"]
    assert [message["role"] for message in retry_messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert retry_messages[2]["content"] == invalid_text
    assert retry_messages[2]["tool_calls"] == []
    correction = retry_messages[3]["content"]
    assert "Invalid JSON" in correction
    assert "StructuredAnswer" in correction
    assert '"claims"' in correction
    assert '"status"' in correction


def test_real_mcp_tool_client_trace_has_record_ids_and_no_secrets(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", TRACE_CANARY)
    trace_path = tmp_path / "trace.jsonl"
    tool_descriptions = {name: f"Description for {name}." for name in TOOL_NAMES}
    llm = FakeLLM(
        [
            _response(
                "",
                tool_calls=[
                    ToolCall(
                        id="call_resolve",
                        name="resolve_identifier",
                        arguments={"identifier": "MODY2"},
                    )
                ],
                reasoning_content="Resolve MODY2 first.",
            ),
            _response(json.dumps(_answer())),
        ]
    )

    async def run() -> dict[str, Any]:
        async with MCPToolClient(SNAPSHOT_DIR, trace_path=trace_path) as client:
            agent = TargetEvidenceAgent(
                llm,
                client,
                system_prompt="Test system prompt.",
                tool_descriptions=tool_descriptions,
            )
            return await agent.run("Which gene does MODY2 resolve to?")

    result = asyncio.run(run())

    assert result["answer"] == _answer()
    assert result["schema_failure"] is None
    assert result["error"] is None
    assert result["tool_calls"] == 1
    assert result["llm_calls"] == 2

    trace_text = trace_path.read_text(encoding="utf-8")
    assert TRACE_CANARY not in trace_text
    entries = [json.loads(line) for line in trace_text.splitlines() if line.strip()]
    assert any(
        entry.get("tool") == "resolve_identifier"
        and "ENSG00000106633" in entry.get("record_ids", [])
        for entry in entries
    )


def test_consistent_resolved_model_is_reported_separately_from_alias() -> None:
    executor = FakeToolExecutor(_tools())
    llm = FakeLLM(
        [
            _response(
                "",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="resolve_identifier",
                        arguments={"identifier": "MODY2"},
                    )
                ],
                model="resolved-model",
            ),
            _response(json.dumps(_answer()), model="resolved-model"),
        ],
        model="configured-alias",
    )
    agent = TargetEvidenceAgent(
        llm,
        executor,
        system_prompt="Test system prompt.",
        tool_descriptions=_descriptions(),
    )

    result = asyncio.run(agent.run("Which gene does MODY2 resolve to?"))

    assert result["configured_model"] == "configured-alias"
    assert result["resolved_models"] == ["resolved-model", "resolved-model"]
    assert result["resolved_model"] == "resolved-model"
    assert result["model_changed"] is False
    assert result["model"] == "resolved-model"
    assert result["budget_stopped"] is False
    assert result["budget_stop_reason"] is None


def test_empty_response_model_falls_back_to_configured_alias() -> None:
    executor = FakeToolExecutor(_tools())
    llm = FakeLLM(
        [_response(json.dumps(_answer()), model="")],
        model="configured-alias",
    )
    agent = TargetEvidenceAgent(
        llm,
        executor,
        system_prompt="Test system prompt.",
        tool_descriptions=_descriptions(),
    )

    result = asyncio.run(agent.run("A question with no tools needed?"))

    assert result["configured_model"] == "configured-alias"
    assert result["resolved_models"] == ["configured-alias"]
    assert result["resolved_model"] == "configured-alias"
    assert result["model_changed"] is False
    assert result["model"] == "configured-alias"


def test_resolved_model_change_across_calls_is_flagged() -> None:
    executor = FakeToolExecutor(_tools())
    llm = FakeLLM(
        [
            _response(
                "",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="resolve_identifier",
                        arguments={"identifier": "MODY2"},
                    )
                ],
                model="resolved-one",
            ),
            _response(json.dumps(_answer()), model="resolved-two"),
        ],
        model="configured-alias",
    )
    agent = TargetEvidenceAgent(
        llm,
        executor,
        system_prompt="Test system prompt.",
        tool_descriptions=_descriptions(),
    )

    result = asyncio.run(agent.run("Which gene does MODY2 resolve to?"))

    assert result["answer"] == _answer()
    assert result["configured_model"] == "configured-alias"
    assert result["resolved_models"] == ["resolved-one", "resolved-two"]
    assert result["model_changed"] is True
    assert result["resolved_model"] is None
    assert result["model"] == "resolved-two"
