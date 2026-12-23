#!/usr/bin/env python3
"""Run the dev baseline evaluation for the agent and both controls.

This harness supports a deterministic dry-run sample (``--limit``) and the full
dev run. It never prints or records API keys, base URLs or request headers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from agent.budget import RunBudget
from agent.client import LLMClientError, LLMConfigError, create_llm_client
from agent.graph import TargetEvidenceAgent, load_system_prompt
from agent.mcp_client import MCPToolClient, load_tool_descriptions
from evals.provenance import build_provenance, sha256_text

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/default.yaml"
DEFAULT_QUESTIONS = "evals/questions_dev.jsonl"
DEFAULT_OUTPUT_DRY_RUN = "results/eval_dev_dry_run.json"
DEFAULT_OUTPUT_BASELINE = "results/eval_dev_baseline.json"
DEFAULT_TRACE_DIR_DRY_RUN = "traces/eval_dry_run"
DEFAULT_TRACE_DIR_BASELINE = "traces/eval_dev"

DEFAULT_CONFIG_PATH = REPO_ROOT / DEFAULT_CONFIG
DEFAULT_QUESTIONS_PATH = REPO_ROOT / DEFAULT_QUESTIONS
SNAPSHOT_PATH = REPO_ROOT / "data" / "snapshot" / "SNAPSHOT.json"
SNAPSHOT_DIR = SNAPSHOT_PATH.parent
SYSTEM_PROMPT_PATH = REPO_ROOT / "agent" / "prompts" / "system.txt"
UNHELPFUL_PROMPT_PATH = REPO_ROOT / "agent" / "prompts" / "system_unhelpful.txt"
TOOL_DESCRIPTIONS_PATH = REPO_ROOT / "agent" / "prompts" / "tool_descriptions.json"

CONFIGURATION_LABELS = ("agent", "no_tools", "unhelpful_prompt")
CATEGORY_ORDER = ("lookup", "comparison", "multi-hop", "evidence-limits", "not-in-snapshot")
DISEASE_PREFERENCE = ("rheumatoid-arthritis", "type-2-diabetes")
EXTRAPOLATION_REPEATS = (1, 3, 5)

CONFIGURATION_SPECS = {
    "agent": {
        "label": "agent",
        "uses_tools": True,
        "system_prompt": "agent/prompts/system.txt",
        "tool_executor": "agent.mcp_client.MCPToolClient",
        "description": "Tools plus the evidence-grounded system prompt.",
    },
    "no_tools": {
        "label": "no_tools",
        "uses_tools": False,
        "system_prompt": "agent/prompts/system.txt",
        "tool_executor": "EmptyToolExecutor",
        "description": "Empty tool executor plus the evidence-grounded system prompt.",
    },
    "unhelpful_prompt": {
        "label": "unhelpful_prompt",
        "uses_tools": True,
        "system_prompt": "agent/prompts/system_unhelpful.txt",
        "tool_executor": "agent.mcp_client.MCPToolClient",
        "description": "Tools plus a deliberately unhelpful control prompt.",
    },
}

_SYSTEM_PROMPT_PATHS = {
    "agent": SYSTEM_PROMPT_PATH,
    "no_tools": SYSTEM_PROMPT_PATH,
    "unhelpful_prompt": UNHELPFUL_PROMPT_PATH,
}

_SECRET_PATTERNS = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}"),
    re.compile(r"sk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
)
_SENSITIVE_ENV_MARKERS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "AUTH", "HEADER", "BASE_URL")


class EmptyToolExecutor:
    """Tool executor with no advertised tools, used for the no-tools control."""

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": "error",
            "error": "no tools are available in the no_tools configuration",
            "tool": name,
            "arguments": dict(arguments),
        }


def _redact(text: str) -> str:
    redacted = text
    for key, value in os.environ.items():
        if not value or len(value) < 8:
            continue
        if any(marker in key.upper() for marker in _SENSITIVE_ENV_MARKERS):
            redacted = redacted.replace(value, "[redacted]")
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[redacted]", redacted)
    return redacted


def _resolve_input_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (REPO_ROOT / path).resolve()


def _resolve_output_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def _repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_questions(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL question file."""
    questions: list[dict[str, Any]] = []
    source = Path(path)
    with source.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {source}:{line_no}: {exc}") from exc
            if (
                not isinstance(item, dict)
                or "id" not in item
                or "question" not in item
                or "category" not in item
                or "disease" not in item
            ):
                raise ValueError(f"question at {source}:{line_no} is missing required keys")
            questions.append(item)
    return questions


def select_dry_run_questions(
    questions: Sequence[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    """Deterministically select a small dry-run sample from loaded questions.

    Categories cycle in ``CATEGORY_ORDER`` while the preferred disease alternates
    between rheumatoid arthritis and type-2 diabetes, starting with rheumatoid
    arthritis. The first unused matching question in loaded order is selected.
    If the preferred disease has no match for a category, any question in that
    category is used, then any unused question, so ``limit`` is filled whenever
    enough questions exist.
    """
    if limit < 1:
        raise ValueError("limit must be a positive integer")
    available = list(questions)
    selected: list[dict[str, Any]] = []
    used: set[int] = set()
    slot = 0
    max_slots = max(limit * len(CATEGORY_ORDER), len(available) + limit)
    while len(selected) < limit and len(used) < len(available) and slot < max_slots:
        category = CATEGORY_ORDER[slot % len(CATEGORY_ORDER)]
        preferred_disease = DISEASE_PREFERENCE[slot % len(DISEASE_PREFERENCE)]
        candidates = [
            index
            for index, question in enumerate(available)
            if index not in used
            and question.get("category") == category
            and question.get("disease") == preferred_disease
        ]
        if not candidates:
            candidates = [
                index
                for index, question in enumerate(available)
                if index not in used and question.get("category") == category
            ]
        if not candidates:
            candidates = [
                index
                for index, question in enumerate(available)
                if index not in used and question.get("disease") == preferred_disease
            ]
        if not candidates:
            candidates = [index for index in range(len(available)) if index not in used]
        if candidates:
            chosen = candidates[0]
            used.add(chosen)
            selected.append(available[chosen])
        slot += 1
    return selected


def _count_by(questions: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for question in questions:
        value = question.get(key)
        if isinstance(value, str):
            counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _trace_filename(config_label: str, question_id: str, repeat: int) -> str:
    safe = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        f"{config_label}__{question_id}__repeat{repeat}",
    ).strip("_")
    digest = sha256_text(f"{config_label}\x00{question_id}\x00{repeat}")[:10]
    return f"{safe[:160]}__{digest}.jsonl"


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def _sum_item_metrics(items: Sequence[Mapping[str, Any]]) -> dict[str, int | float]:
    return {
        "input_tokens": sum(int(item.get("input_tokens", 0) or 0) for item in items),
        "output_tokens": sum(int(item.get("output_tokens", 0) or 0) for item in items),
        "total_tokens": sum(int(item.get("total_tokens", 0) or 0) for item in items),
        "wall_clock_seconds_sequential": float(
            sum(float(item.get("elapsed_seconds", 0.0) or 0.0) for item in items)
        ),
    }


def build_extrapolation(
    items: Sequence[Mapping[str, Any]],
    *,
    full_dev_questions: int,
    sampled_questions: int,
    workers: int,
    budget_stopped: bool,
    planned_items: int,
) -> dict[str, Any]:
    """Extrapolate repeat-1 sample totals to the full dev split at 1/3/5 repeats."""
    if workers < 1:
        raise ValueError("workers must be a positive integer")
    baseline_items = [
        item for item in items if int(item.get("repeat", 0) or 0) == 1
    ]
    sampled_totals = {
        label: _sum_item_metrics(
            [item for item in baseline_items if item.get("config") == label]
        )
        for label in CONFIGURATION_LABELS
    }
    combined_totals = _sum_item_metrics(baseline_items)
    scale = full_dev_questions / sampled_questions if sampled_questions > 0 else 0.0

    def extrapolate_block(sampled: Mapping[str, int | float]) -> dict[str, Any]:
        at_repeats: dict[str, dict[str, float]] = {}
        for repeat in EXTRAPOLATION_REPEATS:
            multiplier = scale * repeat
            sequential = float(sampled["wall_clock_seconds_sequential"]) * multiplier
            at_repeats[str(repeat)] = {
                "input_tokens": float(sampled["input_tokens"]) * multiplier,
                "output_tokens": float(sampled["output_tokens"]) * multiplier,
                "total_tokens": float(sampled["total_tokens"]) * multiplier,
                "wall_clock_seconds_sequential": sequential,
                "wall_clock_seconds_at_workers": sequential / workers,
            }
        return {
            "sampled_repeat_1": dict(sampled),
            "at_repeats": at_repeats,
        }

    all_completed = len(items) == planned_items and all(
        item.get("status") == "completed" for item in items
    )
    reasons: list[str] = []
    if budget_stopped:
        reasons.append("budget_stopped")
    if not all_completed:
        reasons.append("incomplete_items")
    if sampled_questions <= 0:
        reasons.append("no_sampled_questions")
    return {
        "valid": not reasons,
        "reason": "; ".join(reasons) if reasons else None,
        "full_dev_questions": full_dev_questions,
        "sampled_questions": sampled_questions,
        "sampled_repeats_used": 1,
        "scale_factor": scale,
        "workers": workers,
        "repeats": list(EXTRAPOLATION_REPEATS),
        "by_configuration": {
            label: extrapolate_block(totals) for label, totals in sampled_totals.items()
        },
        "combined": extrapolate_block(combined_totals),
    }


def _skipped_item(
    *,
    label: str,
    question: Mapping[str, Any],
    repeat: int,
    config: Mapping[str, Any],
    trace_dir: Path,
    budget: Any,
) -> dict[str, Any]:
    trace_path = trace_dir / _trace_filename(label, str(question["id"]), repeat)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text("", encoding="utf-8")
    configured_model = str(config.get("model") or "")
    stop_reason = getattr(budget, "stop_reason", None)
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": None,
    }
    event = {
        "event": "run",
        "question_id": question["id"],
        "config": label,
        "repeat": repeat,
        "status": "skipped",
        "wall_clock_seconds": 0.0,
        "usage": usage,
        "llm_calls": 0,
        "tool_calls": 0,
        "configured_model": configured_model,
        "resolved_model": None,
        "resolved_models": [],
        "model_changed": False,
        "model": configured_model,
        "budget_stopped": True,
        "budget_stop_reason": stop_reason,
        "answer": None,
        "schema_failure": None,
        "error": None,
    }
    _append_jsonl(trace_path, event)
    return {
        "config": label,
        "question_id": question["id"],
        "category": question.get("category"),
        "disease": question.get("disease"),
        "well_studied": question.get("well_studied"),
        "repeat": repeat,
        "status": "skipped",
        "answer": None,
        "schema_failure": None,
        "error": None,
        "usage": usage,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": None,
        "llm_calls": 0,
        "tool_calls": 0,
        "configured_model": configured_model,
        "resolved_model": None,
        "resolved_models": [],
        "model_changed": False,
        "budget_stopped": True,
        "budget_stop_reason": stop_reason,
        "elapsed_seconds": 0.0,
        "trace_path": str(trace_path),
    }


async def _execute_item(
    *,
    label: str,
    question: Mapping[str, Any],
    repeat: int,
    config: Mapping[str, Any],
    llm: Any,
    tool_client_factory: Callable[[str, Path], Any],
    trace_dir: Path,
    prompts: Mapping[str, str],
    tool_descriptions: Mapping[str, str],
    max_tool_calls: int,
    max_output_tokens: int,
    budget: Any,
) -> dict[str, Any]:
    trace_path = trace_dir / _trace_filename(label, str(question["id"]), repeat)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text("", encoding="utf-8")

    configured_model = str(config.get("model") or "")
    answer: Any = None
    schema_failure: Any = None
    error: str | None = None
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": None,
    }
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    cost_usd: float | None = None
    llm_calls = 0
    tool_calls = 0
    resolved_model: str | None = None
    resolved_models: list[str] = []
    model_changed = False
    budget_stopped = False
    budget_stop_reason: str | None = None
    status = "completed"

    start = time.perf_counter()
    try:
        if label == "no_tools":
            agent = TargetEvidenceAgent(
                llm,
                EmptyToolExecutor(),
                system_prompt=prompts[label],
                tool_descriptions=dict(tool_descriptions),
                max_tool_calls=max_tool_calls,
                max_output_tokens=max_output_tokens,
                budget=budget,
            )
            result = await agent.run(str(question["question"]))
        else:
            async with tool_client_factory(label, trace_path) as tool_client:
                agent = TargetEvidenceAgent(
                    llm,
                    tool_client,
                    system_prompt=prompts[label],
                    tool_descriptions=dict(tool_descriptions),
                    max_tool_calls=max_tool_calls,
                    max_output_tokens=max_output_tokens,
                    budget=budget,
                )
                result = await agent.run(str(question["question"]))
    except Exception as exc:  # noqa: BLE001 - record per-item failures honestly
        status = "failed"
        result = None
        error = _redact(f"{type(exc).__name__}: {exc}")
    elapsed_seconds = time.perf_counter() - start

    if result is not None:
        answer = result.get("answer")
        schema_failure = result.get("schema_failure")
        error = result.get("error")
        usage_raw = result.get("usage") or {}
        input_tokens = int(usage_raw.get("input_tokens", 0) or 0)
        output_tokens = int(usage_raw.get("output_tokens", 0) or 0)
        total_tokens = int(usage_raw.get("total_tokens", 0) or 0)
        cost_usd = usage_raw.get("cost_usd")
        usage = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cost_usd": cost_usd,
        }
        llm_calls = int(result.get("llm_calls", 0) or 0)
        tool_calls = int(result.get("tool_calls", 0) or 0)
        configured_model = str(result.get("configured_model") or configured_model)
        resolved_models = [
            str(model)
            for model in (result.get("resolved_models") or [])
            if model is not None and str(model)
        ]
        resolved_model_value = result.get("resolved_model")
        if resolved_model_value is None and not bool(result.get("model_changed")):
            resolved_model_value = result.get("model")
        if (
            resolved_model_value is None
            and not bool(result.get("model_changed"))
            and resolved_models
        ):
            resolved_model_value = resolved_models[-1]
        resolved_model = (
            str(resolved_model_value) if resolved_model_value is not None else None
        )
        if not resolved_models and resolved_model:
            resolved_models = [resolved_model]
        model_changed_value = result.get("model_changed")
        if model_changed_value is None:
            model_changed = len(set(resolved_models)) > 1
        else:
            model_changed = bool(model_changed_value)
        budget_stopped = bool(result.get("budget_stopped", False))
        budget_stop_reason = result.get("budget_stop_reason")

    event = {
        "event": "run",
        "question_id": question["id"],
        "config": label,
        "repeat": repeat,
        "status": status,
        "wall_clock_seconds": elapsed_seconds,
        "usage": usage,
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "configured_model": configured_model,
        "resolved_model": resolved_model,
        "resolved_models": resolved_models,
        "model_changed": model_changed,
        "model": (
            resolved_model
            if resolved_model is not None
            else (resolved_models[-1] if resolved_models else configured_model)
        ),
        "budget_stopped": budget_stopped,
        "budget_stop_reason": budget_stop_reason,
        "answer": answer,
        "schema_failure": schema_failure,
        "error": error,
    }
    _append_jsonl(trace_path, event)

    return {
        "config": label,
        "question_id": question["id"],
        "category": question.get("category"),
        "disease": question.get("disease"),
        "well_studied": question.get("well_studied"),
        "repeat": repeat,
        "status": status,
        "answer": answer,
        "schema_failure": schema_failure,
        "error": error,
        "usage": usage,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "configured_model": configured_model,
        "resolved_model": resolved_model,
        "resolved_models": resolved_models,
        "model_changed": model_changed,
        "budget_stopped": budget_stopped,
        "budget_stop_reason": budget_stop_reason,
        "elapsed_seconds": elapsed_seconds,
        "trace_path": str(trace_path),
    }


async def run_eval_async(
    config: Mapping[str, Any],
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    questions_path: str | Path = DEFAULT_QUESTIONS_PATH,
    output_path: str | Path | None = None,
    trace_dir: str | Path | None = None,
    limit: int | None = None,
    repeats: int | None = None,
    workers: int | None = None,
    all_questions: Sequence[dict[str, Any]] | None = None,
    selected_questions: Sequence[dict[str, Any]] | None = None,
    llm_factory: Callable[[], Any] | None = None,
    tool_client_factory: Callable[[str, Path], Any] | None = None,
    budget: Any | None = None,
    write_output: bool = True,
) -> dict[str, Any]:
    """Run the baseline (or dry-run) evaluation and return the result payload.

    ``llm_factory`` and ``tool_client_factory`` are injectable so offline tests
    never call a real model or launch the MCP subprocess.
    """
    config_dict = dict(config)
    config_path = Path(config_path)
    questions_path = Path(questions_path)

    if repeats is None:
        evaluation = config_dict.get("evaluation")
        default_repeats = (
            evaluation.get("repeats", 1) if isinstance(evaluation, Mapping) else 1
        )
        repeats = int(default_repeats or 1)
    repeats = int(repeats)
    if workers is None:
        workers = int(config_dict.get("workers", 4) or 4)
    workers = int(workers)
    if limit is not None:
        limit = int(limit)
        if limit < 1:
            raise ValueError("limit must be a positive integer")
    if repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if workers < 1:
        raise ValueError("workers must be a positive integer")

    if output_path is None:
        output_path = (
            REPO_ROOT
            / (DEFAULT_OUTPUT_DRY_RUN if limit is not None else DEFAULT_OUTPUT_BASELINE)
        )
    output_path = Path(output_path)
    if trace_dir is None:
        trace_dir = (
            REPO_ROOT
            / (
                DEFAULT_TRACE_DIR_DRY_RUN
                if limit is not None
                else DEFAULT_TRACE_DIR_BASELINE
            )
        )
    trace_dir = Path(trace_dir)

    if all_questions is None:
        all_question_list = load_questions(questions_path)
    else:
        all_question_list = list(all_questions)
    if selected_questions is None:
        if limit is None:
            selected_list = list(all_question_list)
        else:
            selected_list = select_dry_run_questions(all_question_list, limit)
    else:
        selected_list = list(selected_questions)

    if budget is None:
        budget_config = config_dict.get("budget") or {}
        if not isinstance(budget_config, Mapping):
            raise ValueError("budget config must be a mapping")
        budget = RunBudget.from_config(budget_config)

    prompts = {
        label: load_system_prompt(path) for label, path in _SYSTEM_PROMPT_PATHS.items()
    }
    tool_descriptions = load_tool_descriptions(TOOL_DESCRIPTIONS_PATH)

    if llm_factory is None:

        def llm_factory() -> Any:
            return create_llm_client(config_dict, dotenv_path=REPO_ROOT / ".env")

    if tool_client_factory is None:

        def tool_client_factory(label: str, trace_path: Path) -> Any:
            return MCPToolClient(SNAPSHOT_DIR, trace_path=trace_path)

    llm = llm_factory()

    agent_config = config_dict.get("agent") or {}
    if not isinstance(agent_config, Mapping):
        agent_config = {}
    max_tool_calls = int(agent_config.get("max_tool_calls", 8))
    max_output_tokens = int(agent_config.get("max_output_tokens", 1024))

    plan = [
        (label, question, repeat)
        for repeat in range(1, repeats + 1)
        for label in CONFIGURATION_LABELS
        for question in selected_list
    ]

    trace_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(workers)

    async def run_one(
        label: str, question: dict[str, Any], repeat: int
    ) -> dict[str, Any]:
        async with semaphore:
            if getattr(budget, "stopped", False):
                return _skipped_item(
                    label=label,
                    question=question,
                    repeat=repeat,
                    config=config_dict,
                    trace_dir=trace_dir,
                    budget=budget,
                )
            return await _execute_item(
                label=label,
                question=question,
                repeat=repeat,
                config=config_dict,
                llm=llm,
                tool_client_factory=tool_client_factory,
                trace_dir=trace_dir,
                prompts=prompts,
                tool_descriptions=tool_descriptions,
                max_tool_calls=max_tool_calls,
                max_output_tokens=max_output_tokens,
                budget=budget,
            )

    items = list(await asyncio.gather(*(run_one(*entry) for entry in plan)))

    budget_snapshot = budget.snapshot()
    budget_stopped = bool(getattr(budget, "stopped", False)) or any(
        item["budget_stopped"] for item in items
    )
    budget_stop_reason = getattr(budget, "stop_reason", None)
    if budget_stop_reason is None:
        budget_stop_reason = next(
            (
                item["budget_stop_reason"]
                for item in items
                if item.get("budget_stop_reason")
            ),
            None,
        )

    planned_items = len(plan)
    by_configuration: dict[str, dict[str, int]] = {}
    for label in CONFIGURATION_LABELS:
        label_items = [item for item in items if item["config"] == label]
        by_configuration[label] = {
            "planned": sum(1 for entry in plan if entry[0] == label),
            "completed": sum(1 for item in label_items if item["status"] == "completed"),
            "skipped": sum(1 for item in label_items if item["status"] == "skipped"),
            "failed": sum(1 for item in label_items if item["status"] == "failed"),
        }
    counts = {
        "questions_loaded": len(all_question_list),
        "questions_selected": len(selected_list),
        "configuration_count": len(CONFIGURATION_LABELS),
        "repeats": repeats,
        "workers": workers,
        "planned_items": planned_items,
        "completed_items": sum(1 for item in items if item["status"] == "completed"),
        "skipped_items": sum(1 for item in items if item["status"] == "skipped"),
        "failed_items": sum(1 for item in items if item["status"] == "failed"),
        "by_configuration": by_configuration,
    }

    selected_descriptors = [
        {
            "id": question.get("id"),
            "category": question.get("category"),
            "disease": question.get("disease"),
        }
        for question in selected_list
    ]
    if limit is not None:
        selection_metadata = {
            "mode": "dry_run",
            "rule": (
                "Cycle categories in CATEGORY_ORDER; alternate preferred disease "
                "rheumatoid-arthritis/type-2-diabetes starting with rheumatoid-arthritis; "
                "pick the first unused matching question in loaded order; fall back "
                "to another disease in the category or any unused question if absent."
            ),
            "category_order": list(CATEGORY_ORDER),
            "disease_preference": list(DISEASE_PREFERENCE),
            "start_disease": DISEASE_PREFERENCE[0],
            "limit": limit,
            "selected_ids": [question.get("id") for question in selected_list],
            "selected": selected_descriptors,
        }
    else:
        selection_metadata = {
            "mode": "baseline",
            "rule": "All loaded questions in loaded order.",
            "limit": None,
            "selected_ids": [question.get("id") for question in selected_list],
            "selected": selected_descriptors,
        }
    questions_metadata = {
        "path": str(questions_path),
        "total_loaded": len(all_question_list),
        "selected_count": len(selected_list),
        "selected_ids": [question.get("id") for question in selected_list],
        "categories_selected": _count_by(selected_list, "category"),
        "diseases_selected": _count_by(selected_list, "disease"),
        "selection": selection_metadata,
    }

    extrapolated = build_extrapolation(
        items,
        full_dev_questions=len(all_question_list),
        sampled_questions=len(selected_list),
        workers=workers,
        budget_stopped=budget_stopped,
        planned_items=planned_items,
    )

    all_resolved_models = [
        str(model)
        for item in items
        for model in item.get("resolved_models", [])
        if model
    ]
    unique_resolved_models = list(dict.fromkeys(all_resolved_models))
    configured_model = str(config_dict.get("model") or "")
    if len(unique_resolved_models) == 1:
        provenance_model = unique_resolved_models[0]
        model_version = unique_resolved_models[0]
    elif unique_resolved_models:
        provenance_model = all_resolved_models[-1]
        model_version = "mixed"
    else:
        provenance_model = configured_model
        model_version = configured_model or "unknown"
    model_changed = len(unique_resolved_models) > 1 or any(
        bool(item.get("model_changed")) for item in items
    )
    provenance = build_provenance(
        model=provenance_model,
        model_version=model_version,
        provider=str(config_dict.get("provider") or ""),
        configured_model=configured_model,
        resolved_models=all_resolved_models,
        model_changed=model_changed,
        system_prompt=SYSTEM_PROMPT_PATH,
        tool_descriptions=TOOL_DESCRIPTIONS_PATH,
        question_set=questions_path,
        snapshot=SNAPSHOT_PATH,
        config=config_path,
        repo_root=REPO_ROOT,
    )

    settings = {
        "config_path": str(config_path),
        "questions_path": str(questions_path),
        "output_path": str(output_path),
        "trace_dir": str(trace_dir),
        "limit": limit,
        "repeats": repeats,
        "workers": workers,
        "provider": config_dict.get("provider"),
        "model": configured_model,
        "max_tool_calls": max_tool_calls,
        "max_output_tokens": max_output_tokens,
        "budget_config": dict(config_dict.get("budget") or {}),
        "system_prompts": {
            label: str(path) for label, path in _SYSTEM_PROMPT_PATHS.items()
        },
        "tool_descriptions": str(TOOL_DESCRIPTIONS_PATH),
        "snapshot": str(SNAPSHOT_PATH),
    }

    result = {
        "schema_version": 1,
        "mode": "dry_run" if limit is not None else "baseline",
        "counts": counts,
        "settings": settings,
        "configurations": {
            label: dict(CONFIGURATION_SPECS[label]) for label in CONFIGURATION_LABELS
        },
        "questions": questions_metadata,
        "items": items,
        "extrapolated": extrapolated,
        "budget": budget_snapshot,
        "budget_stopped": budget_stopped,
        "budget_stop_reason": budget_stop_reason,
        "provenance": provenance,
    }
    if write_output:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the dev baseline evaluation for the agent and controls."
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="Path to the YAML config (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--questions",
        default=DEFAULT_QUESTIONS,
        help="Path to the JSONL question set (default: evals/questions_dev.jsonl).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Dry-run sample size; omit for the full dev baseline.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Number of repeats per question (default: config evaluation.repeats or 1).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Concurrent item workers (default: config workers or 4).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Result JSON path (default: results/eval_dev_dry_run.json with --limit, "
            "else results/eval_dev_baseline.json)."
        ),
    )
    parser.add_argument(
        "--trace-dir",
        default=None,
        help=(
            "Per-item trace directory (default: traces/eval_dry_run with --limit, "
            "else traces/eval_dev)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    config_path = _resolve_input_path(args.config)
    questions_path = _resolve_input_path(args.questions)
    if args.output is None:
        default_output = (
            DEFAULT_OUTPUT_DRY_RUN if args.limit is not None else DEFAULT_OUTPUT_BASELINE
        )
        output_path = _repo_path(default_output)
    else:
        output_path = _resolve_output_path(args.output)
    if args.trace_dir is None:
        default_trace_dir = (
            DEFAULT_TRACE_DIR_DRY_RUN
            if args.limit is not None
            else DEFAULT_TRACE_DIR_BASELINE
        )
        trace_dir = _repo_path(default_trace_dir)
    else:
        trace_dir = _resolve_output_path(args.trace_dir)

    try:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise LLMConfigError("config must be a YAML mapping")
        result = asyncio.run(
            run_eval_async(
                loaded,
                config_path=config_path,
                questions_path=questions_path,
                output_path=output_path,
                trace_dir=trace_dir,
                limit=args.limit,
                repeats=args.repeats,
                workers=args.workers,
            )
        )
    except (LLMConfigError, LLMClientError, OSError, ValueError, yaml.YAMLError) as exc:
        print(f"error: {_redact(str(exc))}", file=sys.stderr)
        return 1

    counts = result["counts"]
    print(
        json.dumps(
            {
                "mode": result["mode"],
                "output": str(output_path),
                "trace_dir": str(trace_dir),
                "planned_items": counts["planned_items"],
                "completed_items": counts["completed_items"],
                "skipped_items": counts["skipped_items"],
                "failed_items": counts["failed_items"],
                "budget_stopped": result["budget_stopped"],
                "budget_stop_reason": result["budget_stop_reason"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
