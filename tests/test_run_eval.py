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
    build_analysis,
    build_extrapolation,
    cache_key,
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




def _analysis_item(
    *,
    config: str,
    question_id: str,
    category: str,
    disease: str,
    well_studied: bool,
    repeat: int,
    correct: bool,
    checkable: int,
    supported: int,
    total_claims: int | None = None,
    tool_calls: int = 0,
    total_tokens: int = 10,
    elapsed_seconds: float = 1.0,
    cost_usd: float | None = 0.1,
    outcome: str | None = None,
    answer_status: str | None = None,
    extra_supported_claims: int = 0,
) -> dict[str, Any]:
    if total_claims is None:
        total_claims = checkable
    if outcome is None:
        outcome = "correct" if correct else "wrong"
    support_status = (
        "no_checkable_claims"
        if checkable == 0
        else ("supported" if supported == checkable else "not_supported")
    )
    item: dict[str, Any] = {
        "config": config,
        "question_id": question_id,
        "category": category,
        "disease": disease,
        "well_studied": well_studied,
        "repeat": repeat,
        "status": "completed",
        "outcome": outcome,
        "correct": correct,
        "support_status": support_status,
        "audit": {
            "total_claims": total_claims,
            "checkable_claims": checkable,
            "uncheckable_claims": total_claims - checkable,
            "supported_claims": supported,
            "unsupported_claims": checkable - supported,
            "misattributed_claims": 0,
            "claim_coverage": checkable / total_claims if total_claims else 0.0,
            "evidence_support": supported / checkable if checkable else 0.0,
        },
        "extra_supported_claims": extra_supported_claims,
        "tool_calls": tool_calls,
        "llm_calls": 1,
        "total_tokens": total_tokens,
        "input_tokens": total_tokens // 2,
        "output_tokens": total_tokens - total_tokens // 2,
        "cost_usd": cost_usd,
        "elapsed_seconds": elapsed_seconds,
        "budget_stopped": False,
    }
    if answer_status is not None:
        item["answer"] = {"status": answer_status, "claims": []}
    return item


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
    repeats: int = 1,
    cache_dir: Path | None = None,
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
            repeats=repeats,
            workers=1,
            llm_factory=lambda: llm,
            cache_dir=cache_dir if cache_dir is not None else tmp_path / "cache",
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
            cache_dir=tmp_path / "cache",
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
    assert list((tmp_path / "cache").glob("*.json")) == []
    assert all(item["status"] == "skipped" for item in result["items"])
    assert all(item["budget_stopped"] is True for item in result["items"])
    assert all(item["outcome"] == "wrong" for item in result["items"])
    assert all(item["correct"] is False for item in result["items"])
    assert all(
        item["audit"]["claim_coverage"] == 0.0
        and item["audit"]["evidence_support"] == 0.0
        and item["support_status"] == "no_checkable_claims"
        for item in result["items"]
    )
    trace_files = sorted((tmp_path / "traces").glob("*.jsonl"))
    assert len(trace_files) == 3
    for trace_file in trace_files:
        event = json.loads(trace_file.read_text(encoding="utf-8").splitlines()[0])
        assert event["event"] == "run"
        assert event["status"] == "skipped"
        assert event["budget_stopped"] is True
        assert event["budget_stop_reason"] == "max_model_calls_per_run"


def test_failed_items_are_not_cached(tmp_path: Path) -> None:
    config = _config()

    class FailingLLM(FakeLLM):
        def complete(
            self,
            messages: list[dict[str, Any]],
            tools: list[ToolDefinition] | None = None,
            *,
            max_tokens: int,
        ) -> LLMResponse:
            raise RuntimeError("boom")

    llm = FailingLLM(str(config["model"]), ["never-used"])
    result = asyncio.run(
        run_eval_async(
            config,
            config_path=CONFIG_PATH,
            questions_path=DEV_PATH,
            output_path=tmp_path / "eval.json",
            trace_dir=tmp_path / "traces",
            cache_dir=tmp_path / "cache",
            limit=1,
            repeats=1,
            workers=1,
            llm_factory=lambda: llm,
            tool_client_factory=lambda label, trace_path: FakeToolClient([_tool()]),
            budget=FakeBudget(),
        )
    )

    assert result["counts"]["failed_items"] == 3
    assert all(item["status"] == "failed" for item in result["items"])
    assert all(item["outcome"] == "wrong" for item in result["items"])
    assert all(item["audit"]["total_claims"] == 0 for item in result["items"])
    assert list((tmp_path / "cache").glob("*.json")) == []


def test_cache_key_changes_with_repeat_config_and_tool_settings() -> None:
    question = {"id": "q1", "question": "What is X?", "category": "lookup"}
    base = cache_key(
        "agent", question, "system prompt", "cheap", 1, "tools-hash", 8, 1024
    )
    assert len(base) == 64
    assert base == cache_key(
        "agent", question, "system prompt", "cheap", 1, "tools-hash", 8, 1024
    )
    assert cache_key(
        "agent", question, "system prompt", "cheap", 2, "tools-hash", 8, 1024
    ) != base
    assert cache_key(
        "agent", question, "system prompt", "cheap", 3, "tools-hash", 8, 1024
    ) != base
    assert cache_key(
        "no_tools", question, "system prompt", "cheap", 1, "tools-hash", 8, 1024
    ) != base
    assert cache_key(
        "agent", question, "other prompt", "cheap", 1, "tools-hash", 8, 1024
    ) != base
    assert cache_key(
        "agent", question, "system prompt", "expensive", 1, "tools-hash", 8, 1024
    ) != base
    assert cache_key(
        "agent", question, "system prompt", "cheap", 1, "other-tools", 8, 1024
    ) != base
    assert cache_key(
        "agent", question, "system prompt", "cheap", 1, "tools-hash", 4, 1024
    ) != base


class SequenceFakeLLM(FakeLLM):
    """Fake LLM that returns a different answer text on each call."""

    def __init__(self, model_alias: str, resolved_models: list[str]) -> None:
        super().__init__(model_alias, resolved_models)
        self.answer_texts: list[str] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition] | None = None,
        *,
        max_tokens: int,
    ) -> LLMResponse:
        response = super().complete(messages, tools, max_tokens=max_tokens)
        answer = json.loads(response.content)
        answer["verdict"] = f"answer-call-{self.calls}"
        self.answer_texts.append(answer["verdict"])
        return LLMResponse(
            content=json.dumps(answer),
            model=response.model,
            provider=response.provider,
            usage=response.usage,
        )


def test_repeats_have_distinct_cache_keys_and_do_not_reuse_repeat_one(
    tmp_path: Path,
) -> None:
    config = _config()
    llm = SequenceFakeLLM(str(config["model"]), ["resolved-x"])
    result = asyncio.run(
        run_eval_async(
            config,
            config_path=CONFIG_PATH,
            questions_path=DEV_PATH,
            output_path=tmp_path / "eval.json",
            trace_dir=tmp_path / "traces",
            cache_dir=tmp_path / "cache",
            limit=1,
            repeats=2,
            workers=1,
            llm_factory=lambda: llm,
            tool_client_factory=lambda label, trace_path: FakeToolClient([_tool()]),
            budget=FakeBudget(),
        )
    )

    items = result["items"]
    assert len(items) == 6
    assert llm.calls == 6
    assert all(item["cache_hit"] is False for item in items)
    agent_repeat_one = next(
        item
        for item in items
        if item["config"] == "agent" and item["repeat"] == 1
    )
    agent_repeat_two = next(
        item
        for item in items
        if item["config"] == "agent" and item["repeat"] == 2
    )
    assert agent_repeat_one["cache_key"] != agent_repeat_two["cache_key"]
    assert agent_repeat_one["answer"]["verdict"] != agent_repeat_two["answer"]["verdict"]
    assert len(list((tmp_path / "cache").glob("*.json"))) == 6
    no_tools_item = next(item for item in items if item["config"] == "no_tools")
    assert no_tools_item["cache_key"] != agent_repeat_one["cache_key"]


def test_rerun_with_repeats_two_hits_cache_with_zero_llm_calls(tmp_path: Path) -> None:
    config = _config()
    cache_dir = tmp_path / "cache"
    first_llm = FakeLLM(str(config["model"]), ["resolved-x"])
    first = asyncio.run(
        run_eval_async(
            config,
            config_path=CONFIG_PATH,
            questions_path=DEV_PATH,
            output_path=tmp_path / "eval_first.json",
            trace_dir=tmp_path / "traces_first",
            cache_dir=cache_dir,
            limit=1,
            repeats=2,
            workers=2,
            llm_factory=lambda: first_llm,
            tool_client_factory=lambda label, trace_path: FakeToolClient([_tool()]),
            budget=FakeBudget(),
        )
    )
    assert first_llm.calls == 6

    second_llm = FakeLLM(str(config["model"]), ["resolved-x"])

    def failing_tool_factory(label: str, trace_path: Path) -> Any:
        raise AssertionError("tool client must not start on a cache hit")

    second = asyncio.run(
        run_eval_async(
            config,
            config_path=CONFIG_PATH,
            questions_path=DEV_PATH,
            output_path=tmp_path / "eval_second.json",
            trace_dir=tmp_path / "traces_second",
            cache_dir=cache_dir,
            limit=1,
            repeats=2,
            workers=2,
            llm_factory=lambda: second_llm,
            tool_client_factory=failing_tool_factory,
            budget=FakeBudget(),
        )
    )

    assert second_llm.calls == 0
    assert all(item["cache_hit"] is True for item in second["items"])
    assert all(item["llm_calls"] == 0 for item in second["items"])
    assert all(item["total_tokens"] == 0 for item in second["items"])
    assert all(item["cost_usd"] is None for item in second["items"])
    assert [item["answer"] for item in second["items"]] == [
        item["answer"] for item in first["items"]
    ]
    assert [item["resolved_model"] for item in second["items"]] == [
        "resolved-x" for _ in second["items"]
    ]
    assert all(
        item["cached_usage"]["total_tokens"] == 15 for item in second["items"]
    )
    assert [item["outcome"] for item in second["items"]] == [
        item["outcome"] for item in first["items"]
    ]
    assert [item["support_status"] for item in second["items"]] == [
        item["support_status"] for item in first["items"]
    ]
    trace_files = sorted((tmp_path / "traces_second").glob("*.jsonl"))
    assert len(trace_files) == 6
    for trace_file in trace_files:
        entries = [
            json.loads(line)
            for line in trace_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [entry.get("event") for entry in entries] == ["run"]


def test_scoring_and_audit_fields_are_added_to_each_item(tmp_path: Path) -> None:
    result, _ = _run_fake_eval(tmp_path, resolved_models=["resolved-x"])

    for item in result["items"]:
        assert item["outcome"] in {
            "correct",
            "wrong",
            "overclaim",
            "hallucination",
            "refused",
            "wrong_status_right_content",
        }
        assert isinstance(item["correct"], bool)
        assert item["success"] is item["correct"]
        assert isinstance(item["extra_supported_claims"], int)
        assert isinstance(item["extra_unsupported_claims"], int)
        assert item["extra_supported_claims"] >= 0
        assert item["extra_unsupported_claims"] >= 0
        assert item["extra_supported_claims"] + item["extra_unsupported_claims"] == len(
            item["extra_claim_indices"]
        )
        assert set(item["audit"]) == {
            "total_claims",
            "checkable_claims",
            "uncheckable_claims",
            "supported_claims",
            "unsupported_claims",
            "misattributed_claims",
            "claim_coverage",
            "evidence_support",
        }
        assert item["support_status"] in {
            "supported",
            "not_supported",
            "no_checkable_claims",
        }
        assert item["total_claims"] == item["audit"]["total_claims"]
        assert item["claim_coverage"] == item["audit"]["claim_coverage"]
        assert item["evidence_support"] == item["audit"]["evidence_support"]


def test_analysis_cross_tab_categories_diseases_and_well_studied() -> None:
    items = [
        _analysis_item(
            config="agent",
            question_id="q-lookup",
            category="lookup",
            disease="rheumatoid-arthritis",
            well_studied=True,
            repeat=1,
            correct=True,
            checkable=2,
            supported=2,
            total_claims=3,
            tool_calls=2,
        ),
        _analysis_item(
            config="no_tools",
            question_id="q-lookup",
            category="lookup",
            disease="rheumatoid-arthritis",
            well_studied=True,
            repeat=1,
            correct=False,
            checkable=2,
            supported=1,
            total_claims=2,
            tool_calls=0,
        ),
        _analysis_item(
            config="agent",
            question_id="q-compare",
            category="comparison",
            disease="type-2-diabetes",
            well_studied=False,
            repeat=2,
            correct=True,
            checkable=1,
            supported=0,
            total_claims=1,
            tool_calls=3,
        ),
        _analysis_item(
            config="no_tools",
            question_id="q-limits",
            category="evidence-limits",
            disease="type-2-diabetes",
            well_studied=False,
            repeat=2,
            correct=False,
            checkable=0,
            supported=0,
            total_claims=0,
        ),
    ]

    analysis = build_analysis(
        items,
        disease_slugs=["rheumatoid-arthritis", "type-2-diabetes"],
    )

    cross_tab = analysis["overall"]["correctness_by_support"]
    assert cross_tab["rows"]["correct"]["supported"] == 1
    assert cross_tab["rows"]["correct"]["not_supported"] == 1
    assert cross_tab["rows"]["incorrect"]["not_supported"] == 1
    assert cross_tab["rows"]["incorrect"]["no_checkable_claims"] == 1
    assert cross_tab["correct_but_unsupported"] == 1
    assert cross_tab["correct_and_supported"] == 1
    assert cross_tab["totals"]["total"] == 4

    categories = analysis["overall"]["categories"]
    assert categories["lookup"]["n_items"] == 2
    assert categories["lookup"]["n_questions"] == 1
    assert categories["lookup"]["correctness"] == pytest.approx(0.5)
    assert categories["lookup"]["claim_coverage"] == pytest.approx(4 / 5)
    assert categories["lookup"]["evidence_support"] == pytest.approx(3 / 4)
    assert categories["lookup"]["correct_but_unsupported"] == 0
    assert categories["comparison"]["correct_but_unsupported"] == 1
    assert categories["multi-hop"]["n_items"] == 0
    assert set(categories) >= set(CATEGORY_ORDER)

    by_disease = analysis["overall"]["by_disease"]
    assert by_disease["rheumatoid-arthritis"]["n_items"] == 2
    assert by_disease["rheumatoid-arthritis"]["n_questions"] == 1
    assert by_disease["type-2-diabetes"]["n_items"] == 2
    assert by_disease["type-2-diabetes"]["correct_but_unsupported"] == 1

    by_well = analysis["overall"]["by_well_studied"]
    assert by_well["true"]["n_items"] == 2
    assert by_well["false"]["n_items"] == 2
    assert by_well["true"]["correctness"] == pytest.approx(0.5)

    claim_audit = analysis["overall"]["claim_audit"]
    assert claim_audit == {
        "total_claims": 6,
        "checkable_claims": 5,
        "uncheckable_claims": 1,
        "supported_claims": 3,
        "unsupported_claims": 2,
        "misattributed_claims": 0,
        "extra_supported_claims": 0,
    }


def test_analysis_lookup_comparison_and_repeat_spread() -> None:
    items = [
        _analysis_item(
            config="agent",
            question_id="q1",
            category="lookup",
            disease="rheumatoid-arthritis",
            well_studied=True,
            repeat=1,
            correct=True,
            checkable=1,
            supported=1,
            tool_calls=2,
            total_tokens=100,
            elapsed_seconds=2.0,
            cost_usd=0.5,
        ),
        _analysis_item(
            config="agent",
            question_id="q1",
            category="lookup",
            disease="rheumatoid-arthritis",
            well_studied=True,
            repeat=2,
            correct=False,
            checkable=1,
            supported=0,
            tool_calls=1,
            total_tokens=50,
            elapsed_seconds=1.0,
            cost_usd=None,
        ),
        _analysis_item(
            config="no_tools",
            question_id="q1",
            category="lookup",
            disease="rheumatoid-arthritis",
            well_studied=True,
            repeat=1,
            correct=False,
            checkable=1,
            supported=0,
            tool_calls=0,
            total_tokens=40,
            elapsed_seconds=0.5,
            cost_usd=0.1,
        ),
        _analysis_item(
            config="unhelpful_prompt",
            question_id="q1",
            category="lookup",
            disease="rheumatoid-arthritis",
            well_studied=True,
            repeat=1,
            correct=False,
            checkable=0,
            supported=0,
            tool_calls=0,
            total_tokens=20,
            elapsed_seconds=0.25,
            cost_usd=0.05,
        ),
    ]

    analysis = build_analysis(items)
    comparison = analysis["lookup_comparison"]["agent_vs_no_tools_lookup"]
    assert comparison["agent_correctness"] == pytest.approx(0.5)
    assert comparison["no_tools_correctness"] == pytest.approx(0.0)
    assert comparison["delta"] == pytest.approx(0.5)
    assert comparison["agent_beats_no_tools"] is True
    assert analysis["lookup_comparison"]["by_configuration"]["agent"]["n_items"] == 2

    agent_spread = analysis["by_configuration"]["agent"]["repeat_spread"]
    assert set(agent_spread["by_repeat"]) == {"1", "2"}
    assert agent_spread["by_repeat"]["1"]["correctness"] == 1.0
    assert agent_spread["by_repeat"]["2"]["correctness"] == 0.0
    assert agent_spread["by_repeat"]["1"]["total_tokens"] == 100
    assert agent_spread["by_repeat"]["1"]["llm_calls"] == 1
    assert agent_spread["by_repeat"]["1"]["wall_clock_seconds"] == pytest.approx(2.0)
    assert agent_spread["spread"]["correctness"] == {
        "min": 0.0,
        "max": 1.0,
        "range": 1.0,
        "stdev": 0.5,
        "n_repeats": 2,
    }
    assert agent_spread["spread"]["claim_coverage"]["range"] == 0.0
    assert agent_spread["spread"]["evidence_support"]["stdev"] == pytest.approx(0.5)

    agent_tool_use = analysis["by_configuration"]["agent"]["tool_use"]
    assert agent_tool_use["total_tool_calls"] == 3
    assert agent_tool_use["items_with_tool_calls"] == 2
    assert agent_tool_use["mean_tool_calls_per_item"] == pytest.approx(1.5)

    agent_usage = analysis["by_configuration"]["agent"]["usage"]
    assert agent_usage["total_tokens"] == 150
    assert agent_usage["cost_usd"] is None
    assert agent_usage["llm_calls"] == 2
    assert agent_usage["wall_clock_seconds"] == pytest.approx(3.0)
    assert analysis["by_configuration"]["no_tools"]["usage"]["cost_usd"] == pytest.approx(
        0.1
    )
    assert analysis["overall"]["usage"]["total_tokens"] == 210


def test_analysis_handles_missing_repeats_and_unsupported_vs_misattributed() -> None:
    item = _analysis_item(
        config="agent",
        question_id="q1",
        category="comparison",
        disease="type-2-diabetes",
        well_studied=False,
        repeat=1,
        correct=True,
        checkable=2,
        supported=0,
    )
    item["audit"]["unsupported_claims"] = 1
    item["audit"]["misattributed_claims"] = 1
    item["audit"]["evidence_support"] = 0.0
    item["support_status"] = "not_supported"
    item.pop("repeat")

    analysis = build_analysis([item])

    agent = analysis["by_configuration"]["agent"]
    assert agent["repeat_spread"]["by_repeat"] == {}
    assert agent["repeat_spread"]["spread"]["correctness"]["n_repeats"] == 0
    assert agent["claim_audit"]["unsupported_claims"] == 1
    assert agent["claim_audit"]["misattributed_claims"] == 1
    assert analysis["overall"]["correctness_by_support"]["correct_but_unsupported"] == 1


def test_analysis_reports_correct_answer_and_refusal_splits() -> None:
    items = [
        _analysis_item(
            config="agent",
            question_id="q-answer",
            category="lookup",
            disease="rheumatoid-arthritis",
            well_studied=True,
            repeat=1,
            correct=True,
            checkable=1,
            supported=1,
            answer_status="answered",
            extra_supported_claims=1,
        ),
        _analysis_item(
            config="agent",
            question_id="q-refusal",
            category="evidence-limits",
            disease="type-2-diabetes",
            well_studied=False,
            repeat=1,
            correct=True,
            checkable=0,
            supported=0,
            answer_status="insufficient_evidence",
        ),
        _analysis_item(
            config="agent",
            question_id="q-wrong-status",
            category="not-in-snapshot",
            disease="type-2-diabetes",
            well_studied=False,
            repeat=1,
            correct=False,
            checkable=1,
            supported=0,
            outcome="wrong_status_right_content",
            answer_status="answered",
        ),
        _analysis_item(
            config="no_tools",
            question_id="q-refusal",
            category="evidence-limits",
            disease="type-2-diabetes",
            well_studied=False,
            repeat=1,
            correct=False,
            checkable=0,
            supported=0,
            answer_status="answered",
        ),
    ]

    analysis = build_analysis(
        items,
        disease_slugs=["rheumatoid-arthritis", "type-2-diabetes"],
    )

    agent = analysis["by_configuration"]["agent"]
    assert agent["correct_answers"] == 1
    assert agent["correct_refusals"] == 1
    assert agent["refusals"] == 1
    assert agent["refusal_rate"] == pytest.approx(1 / 3)
    assert agent["wrong_status_right_content"] == 1
    assert agent["outcome_counts"]["wrong_status_right_content"] == 1

    no_tools = analysis["by_configuration"]["no_tools"]
    assert no_tools["correct_answers"] == 0
    assert no_tools["correct_refusals"] == 0
    assert no_tools["refusals"] == 0
    assert no_tools["refusal_rate"] == 0.0
    assert no_tools["outcome_counts"]["wrong_status_right_content"] == 0

    overall = analysis["overall"]
    assert overall["correct_answers"] == 1
    assert overall["correct_refusals"] == 1
    assert overall["refusals"] == 1
    assert overall["refusal_rate"] == pytest.approx(1 / 4)
    assert overall["wrong_status_right_content"] == 1
    assert overall["claim_audit"]["extra_supported_claims"] == 1

    lookup = overall["categories"]["lookup"]
    assert lookup["correct_answers"] == 1
    assert lookup["correct_refusals"] == 0
    assert lookup["refusals"] == 0
    assert lookup["refusal_rate"] == 0.0
    assert lookup["wrong_status_right_content"] == 0

    by_disease = overall["by_disease"]["type-2-diabetes"]
    assert by_disease["correct_answers"] == 0
    assert by_disease["correct_refusals"] == 1
    assert by_disease["refusals"] == 1
    assert by_disease["refusal_rate"] == pytest.approx(1 / 3)
    assert by_disease["wrong_status_right_content"] == 1

    by_well = overall["by_well_studied"]["true"]
    assert by_well["correct_answers"] == 1
    assert by_well["correct_refusals"] == 0
    assert by_well["refusals"] == 0
    assert by_well["refusal_rate"] == 0.0
    assert by_well["wrong_status_right_content"] == 0

    repeat_one = agent["repeat_spread"]["by_repeat"]["1"]
    assert repeat_one["correct_answers"] == 1
    assert repeat_one["correct_refusals"] == 1
    assert repeat_one["refusals"] == 1
    assert repeat_one["refusal_rate"] == pytest.approx(1 / 3)
    assert repeat_one["wrong_status_right_content"] == 1


def test_analysis_refusal_statuses_can_come_from_scoring_config() -> None:
    item = _analysis_item(
        config="agent",
        question_id="q-custom",
        category="evidence-limits",
        disease="type-2-diabetes",
        well_studied=False,
        repeat=1,
        correct=True,
        checkable=0,
        supported=0,
        answer_status="abstained",
    )

    default_analysis = build_analysis([item])
    assert default_analysis["overall"]["refusals"] == 0
    assert default_analysis["overall"]["correct_refusals"] == 0

    configured = build_analysis(
        [item],
        scoring_config={"refusal_statuses": ["abstained"]},
    )
    assert configured["overall"]["refusals"] == 1
    assert configured["overall"]["refusal_rate"] == 1.0
    assert configured["overall"]["correct_refusals"] == 1
    assert configured["overall"]["correct_answers"] == 0
