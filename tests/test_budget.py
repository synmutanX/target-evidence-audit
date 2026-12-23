"""Offline tests for run budget enforcement and agent stops."""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any

from agent.budget import RunBudget
from agent.graph import TargetEvidenceAgent
from agent.models import LLMResponse, ToolCall, ToolDefinition, Usage


def _answer() -> dict[str, Any]:
    return {
        "verdict": "Answer.",
        "claims": [],
        "status": "answered",
    }


def _usage(total_tokens: int, cost_usd: float | None = 0.0) -> Usage:
    return Usage(
        input_tokens=total_tokens,
        output_tokens=0,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
    )


def _tool_response(
    *,
    total_tokens: int = 10,
    cost_usd: float | None = 0.0,
) -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=[ToolCall(id="call_1", name="lookup", arguments={"query": "q"})],
        model="resolved-small",
        provider="fake",
        usage=_usage(total_tokens, cost_usd),
    )


class FakeLLM:
    """Synchronous scripted LLM client implementing complete()."""

    provider = "fake"

    def __init__(
        self,
        responses: list[LLMResponse],
        *,
        model: str = "alias-small",
    ) -> None:
        self._responses = list(responses)
        self.model = model
        self.calls: list[dict[str, Any]] = []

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

    def __init__(self) -> None:
        self.tools = [
            ToolDefinition(
                name="lookup",
                description="Lookup records.",
                input_schema={"type": "object", "properties": {}},
            )
        ]
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[ToolDefinition]:
        return list(self.tools)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, copy.deepcopy(arguments)))
        return {"status": "ok", "record_ids": ["R1"]}


def _agent(
    llm: FakeLLM,
    executor: FakeToolExecutor,
    budget: RunBudget,
) -> TargetEvidenceAgent:
    return TargetEvidenceAgent(
        llm,
        executor,
        system_prompt="Test prompt.",
        tool_descriptions={"lookup": "Lookup records."},
        budget=budget,
    )


def test_from_config_reads_limits_and_exposes_snapshot() -> None:
    budget = RunBudget.from_config(
        {
            "max_model_calls_per_run": 3,
            "max_tokens_per_run": 120,
            "max_cost_usd_per_run": 0.5,
        }
    )

    assert budget.snapshot() == {
        "max_model_calls_per_run": 3,
        "max_tokens_per_run": 120,
        "max_cost_usd_per_run": 0.5,
        "model_calls": 0,
        "total_tokens": 0,
        "total_cost_usd": 0.0,
        "stopped": False,
        "stop_reason": None,
        "cost_cap_enforced": True,
    }

    empty = RunBudget.from_config({})
    empty_snapshot = empty.snapshot()
    assert empty_snapshot["max_model_calls_per_run"] is None
    assert empty_snapshot["max_tokens_per_run"] is None
    assert empty_snapshot["max_cost_usd_per_run"] is None
    assert empty_snapshot["cost_cap_enforced"] is False


def test_try_begin_call_enforces_model_call_cap() -> None:
    budget = RunBudget(max_model_calls=1)

    assert budget.try_begin_call() is None
    assert budget.model_calls == 1
    assert budget.try_begin_call() == "max_model_calls_per_run"
    assert budget.model_calls == 1
    assert budget.stopped is True
    assert budget.stop_reason == "max_model_calls_per_run"
    assert budget.record_usage(_usage(4)) == "max_model_calls_per_run"
    assert budget.try_begin_call() == "max_model_calls_per_run"


def test_record_usage_enforces_model_call_cap() -> None:
    budget = RunBudget(max_model_calls=2)

    assert budget.try_begin_call() is None
    assert budget.record_usage(_usage(4)) is None
    assert budget.try_begin_call() is None
    assert budget.record_usage(_usage(4)) == "max_model_calls_per_run"
    assert budget.stopped is True
    assert budget.stop_reason == "max_model_calls_per_run"


def test_record_usage_enforces_token_cap() -> None:
    budget = RunBudget(max_tokens=10)

    assert budget.try_begin_call() is None
    assert budget.record_usage(_usage(4)) is None
    assert budget.stopped is False
    assert budget.record_usage(_usage(6)) == "max_tokens_per_run"
    assert budget.stopped is True
    assert budget.stop_reason == "max_tokens_per_run"
    assert budget.total_tokens == 10
    assert budget.try_begin_call() == "max_tokens_per_run"
    assert budget.snapshot()["stop_reason"] == "max_tokens_per_run"


def test_cost_cap_is_unenforced_when_usage_reports_no_cost() -> None:
    budget = RunBudget(max_cost_usd=0.10)
    assert budget.snapshot()["cost_cap_enforced"] is True

    assert budget.try_begin_call() is None
    assert budget.record_usage(_usage(5, cost_usd=None)) is None
    assert budget.total_cost_usd is None
    assert budget.stopped is False
    assert budget.snapshot()["cost_cap_enforced"] is False

    assert budget.try_begin_call() is None
    assert budget.record_usage(_usage(5, cost_usd=1.0)) is None
    assert budget.total_cost_usd is None
    assert budget.stopped is False
    assert budget.snapshot()["cost_cap_enforced"] is False


def test_cost_cap_stops_when_cost_is_known() -> None:
    budget = RunBudget(max_cost_usd=0.10)

    assert budget.try_begin_call() is None
    assert budget.record_usage(_usage(5, cost_usd=0.10)) == "max_cost_usd_per_run"
    assert budget.stopped is True
    assert budget.stop_reason == "max_cost_usd_per_run"
    assert budget.total_cost_usd == 0.10
    assert budget.snapshot()["cost_cap_enforced"] is True


def test_agent_stops_at_model_call_cap_without_executing_tools() -> None:
    llm = FakeLLM([_tool_response()])
    executor = FakeToolExecutor()
    budget = RunBudget(max_model_calls=1)

    result = asyncio.run(_agent(llm, executor, budget).run("Question?"))

    assert len(llm.calls) == 1
    assert executor.calls == []
    assert result["answer"] is None
    assert result["llm_calls"] == 1
    assert result["tool_calls"] == 0
    assert result["budget_stopped"] is True
    assert result["budget_stop_reason"] == "max_model_calls_per_run"
    assert budget.snapshot()["stopped"] is True


def test_agent_stops_at_token_cap_without_executing_tools() -> None:
    llm = FakeLLM([_tool_response(total_tokens=10)])
    executor = FakeToolExecutor()
    budget = RunBudget(max_tokens=5)

    result = asyncio.run(_agent(llm, executor, budget).run("Question?"))

    assert len(llm.calls) == 1
    assert executor.calls == []
    assert result["answer"] is None
    assert result["llm_calls"] == 1
    assert result["tool_calls"] == 0
    assert result["budget_stopped"] is True
    assert result["budget_stop_reason"] == "max_tokens_per_run"
    assert budget.snapshot()["total_tokens"] == 10
    assert budget.snapshot()["stop_reason"] == "max_tokens_per_run"


def test_agent_keeps_valid_answer_when_budget_stops_on_that_call() -> None:
    llm = FakeLLM(
        [
            LLMResponse(
                content=json.dumps(_answer()),
                model="resolved-small",
                provider="fake",
                usage=_usage(10),
            )
        ]
    )
    executor = FakeToolExecutor()
    budget = RunBudget(max_tokens=5)

    result = asyncio.run(_agent(llm, executor, budget).run("Question?"))

    assert result["answer"] == _answer()
    assert len(llm.calls) == 1
    assert result["budget_stopped"] is True
    assert result["budget_stop_reason"] == "max_tokens_per_run"


def test_agent_stops_before_first_call_when_budget_is_already_exhausted() -> None:
    llm = FakeLLM([])
    executor = FakeToolExecutor()
    budget = RunBudget(max_model_calls=0)

    result = asyncio.run(_agent(llm, executor, budget).run("Question?"))

    assert llm.calls == []
    assert executor.calls == []
    assert result["answer"] is None
    assert result["llm_calls"] == 0
    assert result["configured_model"] == "alias-small"
    assert result["resolved_models"] == []
    assert result["model_changed"] is False
    assert result["resolved_model"] is None
    assert result["model"] == "alias-small"
    assert result["budget_stopped"] is True
    assert result["budget_stop_reason"] == "max_model_calls_per_run"


def test_execute_tools_skips_when_budget_is_stopped() -> None:
    budget = RunBudget(max_model_calls=0)
    assert budget.try_begin_call() == "max_model_calls_per_run"
    llm = FakeLLM([])
    executor = FakeToolExecutor()
    agent = _agent(llm, executor, budget)

    update = asyncio.run(
        agent._execute_tools(
            {
                "pending_tool_calls": [
                    {"id": "call_1", "name": "lookup", "arguments": {"query": "q"}}
                ],
                "tool_calls": 0,
                "next_step": "execute_tools",
            }
        )
    )

    assert executor.calls == []
    assert update["answer"] is None
    assert update["pending_tool_calls"] == []
    assert update["next_step"] == "end"
