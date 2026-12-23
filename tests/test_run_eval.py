"""Offline tests for the dev evaluation harness."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from agent.models import LLMResponse, ToolDefinition, Usage
from evals.provenance import REQUIRED_PROVENANCE_KEYS
from scripts.run_eval import (
    CATEGORY_ORDER,
    CONFIGURATION_LABELS,
    DISEASE_PREFERENCE,
    build_extrapolation,
    load_questions,
    run_eval_async,
    select_dry_run_questions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
DEV_PATH = REPO_ROOT / "evals" / "questions_dev.jsonl"
TRACE_CANARY = "canary-secret-must-not-appear-in-results-or-traces"


def _config() -> dict[str, Any]:
    loaded = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _answer() -> dict[str, Any]:
    return {
        "verdict": "The clinical association score for X is 0.5.",
        "claims": [
            {
                "text": "The clinical association score for X in disease Y is 0.5.",
                "type": "association_score",
                "subject": "X",
                "predicate": "clinical",
                "object": 0.5,
                "evidence_ids": ["ENSG00000000001"],
            }
        ],
        "status": "answered",
    }


def _tool() -> ToolDefinition:
    return ToolDefinition(
        name="search_targets",
        description="Search snapshot targets.",
        input_schema={"type": "object", "properties": {}},
    )


class FakeLLM:
    """Scripted sync LLM that records fake secret attributes."""

    provider = "fake"

    def __init__(self, model_alias: str, resolved_models: list[str]) -> None:
        self.model = model_alias
        self._resolved_models = list(resolved_models)
        self.calls = 0
        self.api_key = TRACE_CANARY
        self.base_url = f"https://example.invalid/{TRACE_CANARY}"
        self.headers = {"Authorization": f"Bearer {TRACE_CANARY}"}

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition] | None = None,
        *,
        max_tokens: int,
    ) -> LLMResponse:
        index = min(self.calls, len(self._resolved_models) - 1)
        self.calls += 1
        return LLMResponse(
            content=json.dumps(_answer()),
            model=self._resolved_models[index],
            provider="fake",
            usage=Usage(
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
                cost_usd=None,
            ),
        )


class FakeToolClient:
    """Async context manager mimicking MCPToolClient without a subprocess."""

    def __init__(self, tools: list[ToolDefinition]) -> None:
        self._tools = list(tools)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def __aenter__(self) -> FakeToolClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def list_tools(self) -> list[ToolDefinition]:
        return list(self._tools)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        return {"status": "ok", "record_ids": ["ENSG00000000001"]}


class FakeBudget:
    """Minimal budget implementing the shared RunBudget contract."""

    def __init__(self, *, stopped: bool = False, stop_reason: str | None = None) -> None:
        self.stopped = stopped
        self.stop_reason = stop_reason
        self.model_calls = 0
        self.total_tokens = 0
        self.total_cost_usd: float | None = 0.0

    def try_begin_call(self) -> str | None:
        if self.stopped:
            return self.stop_reason
        self.model_calls += 1
        return None

    def record_usage(self, usage: Any) -> str | None:
        if isinstance(usage, dict):
            total_tokens = usage.get("total_tokens", 0)
            cost_usd = usage.get("cost_usd")
        else:
            total_tokens = getattr(usage, "total_tokens", 0)
            cost_usd = getattr(usage, "cost_usd", None)
        self.total_tokens += int(total_tokens or 0)
        if self.total_cost_usd is None or cost_usd is None:
            self.total_cost_usd = None
        else:
            self.total_cost_usd += float(cost_usd)
        if self.stopped:
            return self.stop_reason
        return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "max_model_calls_per_run": None,
            "max_tokens_per_run": None,
            "max_cost_usd_per_run": None,
            "model_calls": self.model_calls,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
            "cost_cap_enforced": False,
        }


def _fake_items(*, include_repeat_two: bool = True) -> list[dict[str, Any]]:
    metrics = {
        "agent": (10, 5, 15, 2.0),
        "no_tools": (4, 2, 6, 1.0),
        "unhelpful_prompt": (6, 3, 9, 1.5),
    }
    items: list[dict[str, Any]] = []
    for repeat in (1, 2) if include_repeat_two else (1,):
        for config, (input_tokens, output_tokens, total_tokens, elapsed) in metrics.items():
            for question_index in range(5):
                if repeat == 2:
                    values = (999, 999, 1998, 50.0)
                else:
                    values = (input_tokens, output_tokens, total_tokens, elapsed)
                items.append(
                    {
                        "config": config,
                        "question_id": f"q{question_index}",
                        "repeat": repeat,
                        "status": "completed",
                        "input_tokens": values[0],
                        "output_tokens": values[1],
                        "total_tokens": values[2],
                        "elapsed_seconds": values[3],
                        "budget_stopped": False,
                    }
                )
    return items


def test_select_dry_run_questions_chooses_five_across_categories_and_diseases() -> None:
    questions = load_questions(DEV_PATH)
    assert len(questions) == 70

    selected = select_dry_run_questions(questions, 5)

    assert len(selected) == 5
    assert [question["category"] for question in selected] == list(CATEGORY_ORDER)
    assert [
        "rheumatoid-arthritis",
        "type-2-diabetes",
        "rheumatoid-arthritis",
        "type-2-diabetes",
        "rheumatoid-arthritis",
    ] == [question["disease"] for question in selected]
    assert {question["disease"] for question in selected} == set(DISEASE_PREFERENCE)
    assert selected == select_dry_run_questions(questions, 5)


def test_select_dry_run_questions_falls_back_when_preferred_disease_absent() -> None:
    questions = [
        {"id": "a", "category": "lookup", "disease": "type-2-diabetes", "question": "q"},
        {
            "id": "b",
            "category": "comparison",
            "disease": "rheumatoid-arthritis",
            "question": "q",
        },
    ]

    selected = select_dry_run_questions(questions, 2)

    assert [question["id"] for question in selected] == ["a", "b"]


def test_extrapolation_math_for_repeats_1_3_5_uses_repeat_one_only() -> None:
    items = _fake_items(include_repeat_two=True)

    extrapolated = build_extrapolation(
        items,
        full_dev_questions=70,
        sampled_questions=5,
        workers=4,
        budget_stopped=False,
        planned_items=len(items),
    )

    assert extrapolated["valid"] is True
    assert extrapolated["reason"] is None
    assert extrapolated["scale_factor"] == 14.0

    agent = extrapolated["by_configuration"]["agent"]
    assert agent["sampled_repeat_1"] == {
        "input_tokens": 50,
        "output_tokens": 25,
        "total_tokens": 75,
        "wall_clock_seconds_sequential": 10.0,
    }
    no_tools = extrapolated["by_configuration"]["no_tools"]
    assert no_tools["sampled_repeat_1"]["total_tokens"] == 30
    unhelpful = extrapolated["by_configuration"]["unhelpful_prompt"]
    assert unhelpful["sampled_repeat_1"]["total_tokens"] == 45

    for repeat, factor in ((1, 14.0), (3, 42.0), (5, 70.0)):
        block = agent["at_repeats"][str(repeat)]
        assert block["input_tokens"] == pytest.approx(50 * factor)
        assert block["output_tokens"] == pytest.approx(25 * factor)
        assert block["total_tokens"] == pytest.approx(75 * factor)
        sequential = 10.0 * factor
        assert block["wall_clock_seconds_sequential"] == pytest.approx(sequential)
        assert block["wall_clock_seconds_at_workers"] == pytest.approx(sequential / 4)

    combined = extrapolated["combined"]
    assert combined["sampled_repeat_1"] == {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "wall_clock_seconds_sequential": 22.5,
    }
    for repeat, factor in ((1, 14.0), (3, 42.0), (5, 70.0)):
        block = combined["at_repeats"][str(repeat)]
        assert block["input_tokens"] == pytest.approx(100 * factor)
        assert block["output_tokens"] == pytest.approx(50 * factor)
        assert block["total_tokens"] == pytest.approx(150 * factor)
        sequential = 22.5 * factor
        assert block["wall_clock_seconds_sequential"] == pytest.approx(sequential)
        assert block["wall_clock_seconds_at_workers"] == pytest.approx(sequential / 4)


def test_extrapolation_is_invalid_when_budget_stopped_or_items_incomplete() -> None:
    items = _fake_items(include_repeat_two=False)

    stopped = build_extrapolation(
        items,
        full_dev_questions=70,
        sampled_questions=5,
        workers=4,
        budget_stopped=True,
        planned_items=len(items),
    )
    assert stopped["valid"] is False
    assert stopped["reason"] == "budget_stopped"

    incomplete = build_extrapolation(
        items[:-1],
        full_dev_questions=70,
        sampled_questions=5,
        workers=4,
        budget_stopped=False,
        planned_items=len(items),
    )
    assert incomplete["valid"] is False
    assert "incomplete_items" in (incomplete["reason"] or "")


def _run_fake_eval(
    tmp_path: Path,
    *,
    resolved_models: list[str],
    budget: FakeBudget | None = None,
) -> tuple[dict[str, Any], FakeLLM]:
    config = _config()
    llm = FakeLLM(str(config["model"]), resolved_models)
    result = asyncio.run(
        run_eval_async(
            config,
            config_path=CONFIG_PATH,
            questions_path=DEV_PATH,
            output_path=tmp_path / "eval.json",
            trace_dir=tmp_path / "traces",
            limit=1,
            repeats=1,
            workers=1,
            llm_factory=lambda: llm,
            tool_client_factory=lambda label, trace_path: FakeToolClient([_tool()]),
            budget=budget or FakeBudget(),
        )
    )
    return result, llm


def test_result_provenance_and_traces_flag_changed_resolved_model(tmp_path: Path) -> None:
    result, llm = _run_fake_eval(
        tmp_path, resolved_models=["resolved-a", "resolved-b"]
    )

    assert llm.calls == 3
    assert result["mode"] == "dry_run"
    assert result["counts"]["planned_items"] == 3
    assert result["counts"]["completed_items"] == 3
    assert result["budget"]["stopped"] is False
    assert result["questions"]["selection"]["mode"] == "dry_run"

    items = result["items"]
    assert [item["config"] for item in items] == list(CONFIGURATION_LABELS)
    assert [item["resolved_model"] for item in items] == [
        "resolved-a",
        "resolved-b",
        "resolved-b",
    ]
    assert all(item["configured_model"] == "cheap" for item in items)
    assert all(item["model_changed"] is False for item in items)

    provenance = result["provenance"]
    assert set(REQUIRED_PROVENANCE_KEYS) <= set(provenance)
    assert provenance["model"] == "resolved-b"
    assert provenance["model_version"] == "mixed"
    assert provenance["configured_model"] == "cheap"
    assert provenance["resolved_models"] == [
        "resolved-a",
        "resolved-b",
        "resolved-b",
    ]
    assert provenance["model_changed"] is True
    assert provenance["provider"] == "openai"

    saved = json.loads((tmp_path / "eval.json").read_text(encoding="utf-8"))
    assert saved == result

    trace_files = sorted((tmp_path / "traces").glob("*.jsonl"))
    assert len(trace_files) == 3
    for trace_file in trace_files:
        entries = [
            json.loads(line)
            for line in trace_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        run_events = [entry for entry in entries if entry.get("event") == "run"]
        assert len(run_events) == 1
        event = run_events[0]
        assert event["config"] in CONFIGURATION_LABELS
        assert event["question_id"] == items[0]["question_id"]
        assert event["configured_model"] == "cheap"
        assert "resolved_model" in event
        assert isinstance(event["resolved_models"], list)
        assert "model_changed" in event
        assert "budget_stopped" in event
        assert "budget_stop_reason" in event
        assert event["answer"] is not None
        assert TRACE_CANARY not in trace_file.read_text(encoding="utf-8")
    assert TRACE_CANARY not in json.dumps(result)


def test_consistent_resolved_model_is_recorded_without_change_flag(tmp_path: Path) -> None:
    result, _ = _run_fake_eval(tmp_path, resolved_models=["resolved-x"])

    provenance = result["provenance"]
    assert provenance["model"] == "resolved-x"
    assert provenance["model_version"] == "resolved-x"
    assert provenance["configured_model"] == "cheap"
    assert provenance["resolved_models"] == ["resolved-x"] * 3
    assert provenance["model_changed"] is False
    assert all(
        item["configured_model"] == "cheap"
        and item["resolved_model"] == "resolved-x"
        and item["resolved_models"] == ["resolved-x"]
        and item["model_changed"] is False
        for item in result["items"]
    )


def test_stopped_budget_skips_items_without_calling_llm(tmp_path: Path) -> None:
    config = _config()
    llm = FakeLLM(str(config["model"]), ["never-used"])
    budget = FakeBudget(stopped=True, stop_reason="max_model_calls_per_run")

    def tool_factory(label: str, trace_path: Path) -> Any:
        raise AssertionError("tool client must not start when the budget is stopped")

    result = asyncio.run(
        run_eval_async(
            config,
            config_path=CONFIG_PATH,
            questions_path=DEV_PATH,
            output_path=tmp_path / "eval.json",
            trace_dir=tmp_path / "traces",
            limit=1,
            repeats=1,
            workers=2,
            llm_factory=lambda: llm,
            tool_client_factory=tool_factory,
            budget=budget,
        )
    )

    assert llm.calls == 0
    assert result["budget_stopped"] is True
    assert result["budget_stop_reason"] == "max_model_calls_per_run"
    assert result["budget"]["stopped"] is True
    assert result["extrapolated"]["valid"] is False
    assert all(item["status"] == "skipped" for item in result["items"])
    assert all(item["budget_stopped"] is True for item in result["items"])
    trace_files = sorted((tmp_path / "traces").glob("*.jsonl"))
    assert len(trace_files) == 3
    for trace_file in trace_files:
        event = json.loads(trace_file.read_text(encoding="utf-8").splitlines()[0])
        assert event["event"] == "run"
        assert event["status"] == "skipped"
        assert event["budget_stopped"] is True
        assert event["budget_stop_reason"] == "max_model_calls_per_run"
