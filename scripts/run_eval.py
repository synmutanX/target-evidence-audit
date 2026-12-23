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
import statistics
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
from evals.audit import audit_answer
from evals.provenance import build_provenance, sha256_text
from evals.scoring import normalize_predicate, normalize_subject, score_answer
from evals.snapshot_records import build_question_record_index
from mcp_server.store import SnapshotStore

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/default.yaml"
DEFAULT_QUESTIONS = "evals/questions_dev.jsonl"
DEFAULT_OUTPUT_DRY_RUN = "results/eval_dev_dry_run.json"
DEFAULT_OUTPUT_BASELINE = "results/eval_dev_baseline.json"
DEFAULT_TRACE_DIR_DRY_RUN = "traces/eval_dry_run"
DEFAULT_CACHE_DIR = ".cache/eval"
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
DEFAULT_REFUSAL_STATUSES = ("insufficient_evidence", "not_in_snapshot")
AUDIT_COUNT_KEYS = (
    "total_claims",
    "checkable_claims",
    "uncheckable_claims",
    "supported_claims",
    "unsupported_claims",
    "misattributed_claims",
    "claim_coverage",
    "evidence_support",
)
SUPPORT_BUCKETS = ("supported", "not_supported", "no_checkable_claims")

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



def cache_key(
    config_label: str,
    question: Mapping[str, Any] | str,
    prompt_text: str,
    configured_model: str,
    repeat: int,
    tool_descriptions_hash: str,
    max_tool_calls: int,
    max_output_tokens: int,
) -> str:
    """Return a SHA256 cache key for one evaluation item.

    Repeat index, configuration label, prompt, model and tool settings are all
    part of the key, so repeats and configurations can never share a cache
    entry by accident.
    """
    if isinstance(question, Mapping):
        question_id = question.get("id")
        question_text = question.get("question")
        question_hash = sha256_text(
            json.dumps(question, ensure_ascii=False, sort_keys=True, default=str)
        )
    else:
        question_id = None
        question_text = str(question)
        question_hash = sha256_text(question_text)
    payload = {
        "config_label": config_label,
        "question_id": str(question_id) if question_id is not None else None,
        "question_text": str(question_text) if question_text is not None else None,
        "question_hash": question_hash,
        "prompt_hash": sha256_text(prompt_text),
        "configured_model": configured_model,
        "repeat": int(repeat),
        "tool_descriptions_hash": tool_descriptions_hash,
        "tool_config_hash": sha256_text(
            json.dumps(
                {
                    "tool_descriptions_hash": tool_descriptions_hash,
                    "max_tool_calls": int(max_tool_calls),
                    "max_output_tokens": int(max_output_tokens),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        ),
    }
    return sha256_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def _cache_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"{key}.json"


def _load_cached_item(cache_dir: Path, key: str) -> dict[str, Any] | None:
    path = _cache_path(cache_dir, key)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("cache_key") not in (None, key):
        return None
    if not isinstance(payload.get("trace_entries", []), list):
        return None
    return payload


def _write_cached_item(cache_dir: Path, key: str, payload: Mapping[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, key)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _read_trace_entries(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parsed = json.loads(line)
        if isinstance(parsed, dict):
            entries.append(parsed)
    return entries


def _write_trace_entries(path: Path, entries: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(
                json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n"
            )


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


def _audit_counts(item: Mapping[str, Any]) -> dict[str, int | float]:
    audit = item.get("audit")
    source: Mapping[str, Any] = audit if isinstance(audit, Mapping) else {}
    counts: dict[str, int | float] = {}
    for key in AUDIT_COUNT_KEYS:
        default: int | float = 0.0 if key in {"claim_coverage", "evidence_support"} else 0
        value = source.get(key, default)
        if key in {"claim_coverage", "evidence_support"}:
            counts[key] = float(value or 0.0)
        else:
            counts[key] = int(value or 0)
    return counts


def _item_is_correct(item: Mapping[str, Any]) -> bool:
    outcome = item.get("outcome")
    if isinstance(outcome, str) and outcome:
        return outcome == "correct"
    return bool(item.get("correct"))


def _item_outcome(item: Mapping[str, Any]) -> str:
    outcome = item.get("outcome")
    if isinstance(outcome, str) and outcome:
        return outcome
    return "correct" if _item_is_correct(item) else "wrong"


def _item_support_status(item: Mapping[str, Any]) -> str:
    status = item.get("support_status")
    if isinstance(status, str) and status in SUPPORT_BUCKETS:
        return status
    counts = _audit_counts(item)
    if counts["checkable_claims"] == 0:
        return "no_checkable_claims"
    return "supported" if counts["evidence_support"] == 1.0 else "not_supported"


def _item_usage(item: Mapping[str, Any]) -> dict[str, Any]:
    usage = item.get("usage")
    usage_map: Mapping[str, Any] = usage if isinstance(usage, Mapping) else {}

    def pick(key: str) -> Any:
        if key in item and item.get(key) is not None:
            return item.get(key)
        return usage_map.get(key)

    cost_raw = pick("cost_usd")
    return {
        "input_tokens": int(pick("input_tokens") or 0),
        "output_tokens": int(pick("output_tokens") or 0),
        "total_tokens": int(pick("total_tokens") or 0),
        "cost_usd": float(cost_raw) if cost_raw is not None else None,
        "llm_calls": int(item.get("llm_calls", 0) or 0),
        "tool_calls": int(item.get("tool_calls", 0) or 0),
        "wall_clock_seconds": float(item.get("elapsed_seconds", 0.0) or 0.0),
    }




def _normalize_status(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().casefold()
    return normalized or None


def _resolve_refusal_statuses(
    scoring_config: Any = None,
    refusal_statuses: Sequence[str] | str | None = None,
) -> frozenset[str]:
    raw: Any = refusal_statuses
    if raw is None and isinstance(scoring_config, Mapping):
        config: Mapping[str, Any] = scoring_config
        nested = config.get("scoring")
        if isinstance(nested, Mapping):
            config = nested
        raw = config.get("refusal_statuses")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple, set, frozenset)):
        raw = DEFAULT_REFUSAL_STATUSES
    statuses = {
        normalized
        for item in raw
        if (normalized := _normalize_status(item)) is not None
    }
    return frozenset(statuses) if statuses else frozenset(DEFAULT_REFUSAL_STATUSES)


def _item_answer_status(item: Mapping[str, Any]) -> str | None:
    answer = item.get("answer")
    if isinstance(answer, Mapping):
        status = _normalize_status(answer.get("status"))
        if status is not None:
            return status
        if "status" in answer:
            return None
    scoring = item.get("scoring")
    if isinstance(scoring, Mapping):
        status = _normalize_status(scoring.get("actual_status"))
        if status is not None:
            return status
    return _normalize_status(item.get("actual_status"))


def _predicate_normalizer(scoring_config: Any) -> Callable[[Any], Any]:
    def normalize(predicate: Any) -> Any:
        return normalize_predicate(predicate, scoring_config)

    return normalize


def _subject_normalizer(
    scoring_config: Any, question: Any
) -> Callable[[Any], Any]:
    def normalize(subject: Any) -> Any:
        return normalize_subject(subject, scoring_config, question=question)

    return normalize


def build_scoring_fields(
    question: Mapping[str, Any],
    answer: Mapping[str, Any],
    *,
    trace: Any,
    record_index: Mapping[str, Any],
    scoring_config: Any = None,
) -> dict[str, Any]:
    """Score and audit one answer, returning the fields stored on an item."""
    scoring = score_answer(question, answer, scoring_config=scoring_config)
    audit = audit_answer(
        answer,
        trace,
        record_index,
        predicate_normalizer=_predicate_normalizer(scoring_config),
        subject_normalizer=_subject_normalizer(scoring_config, question),
    )
    audit_counts = {
        key: audit.get(
            key, 0.0 if key in {"claim_coverage", "evidence_support"} else 0
        )
        for key in AUDIT_COUNT_KEYS
    }
    status_by_index: dict[int, Any] = {}
    details = audit.get("details")
    if isinstance(details, list):
        for detail in details:
            if not isinstance(detail, Mapping):
                continue
            index = detail.get("index")
            if isinstance(index, int) and not isinstance(index, bool):
                status_by_index[index] = detail.get("status")
    raw_unexpected = scoring.get("unexpected_claim_indices")
    unexpected_indices = [
        index
        for index in (raw_unexpected if isinstance(raw_unexpected, list) else [])
        if isinstance(index, int) and not isinstance(index, bool)
    ]
    extra_supported = [
        index
        for index in unexpected_indices
        if status_by_index.get(index) == "supported"
    ]
    extra_supported_set = set(extra_supported)
    extra_unsupported = [
        index for index in unexpected_indices if index not in extra_supported_set
    ]
    outcome = scoring.get("outcome")
    correct = outcome == "correct"
    if int(audit_counts["checkable_claims"]) == 0:
        support_status = "no_checkable_claims"
    elif float(audit_counts["evidence_support"]) == 1.0:
        support_status = "supported"
    else:
        support_status = "not_supported"
    return {
        "scoring": scoring,
        "outcome": outcome,
        "correct": correct,
        "success": correct,
        "audit": audit_counts,
        "total_claims": int(audit_counts["total_claims"]),
        "checkable_claims": int(audit_counts["checkable_claims"]),
        "uncheckable_claims": int(audit_counts["uncheckable_claims"]),
        "supported_claims": int(audit_counts["supported_claims"]),
        "unsupported_claims": int(audit_counts["unsupported_claims"]),
        "misattributed_claims": int(audit_counts["misattributed_claims"]),
        "claim_coverage": float(audit_counts["claim_coverage"]),
        "evidence_support": float(audit_counts["evidence_support"]),
        "support_status": support_status,
        "extra_supported_claims": len(extra_supported),
        "extra_unsupported_claims": len(extra_unsupported),
        "extra_claim_indices": unexpected_indices,
    }


def _summarize_items(
    items: Sequence[Mapping[str, Any]],
    *,
    scoring_config: Any = None,
    refusal_statuses: Sequence[str] | str | None = None,
) -> dict[str, Any]:
    n_items = len(items)
    refusal_set = _resolve_refusal_statuses(scoring_config, refusal_statuses)
    question_ids = {
        item.get("question_id")
        for item in items
        if item.get("question_id") is not None
    }
    correct = 0
    correct_answers = 0
    correct_refusals = 0
    refusals = 0
    wrong_status_right_content = 0
    outcome_counts: dict[str, int] = {"wrong_status_right_content": 0}
    total_claims = 0
    checkable_claims = 0
    supported_claims = 0
    correct_but_unsupported = 0
    correct_and_supported = 0
    for item in items:
        is_correct = _item_is_correct(item)
        if is_correct:
            correct += 1
        outcome = _item_outcome(item)
        outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1
        if outcome == "wrong_status_right_content":
            wrong_status_right_content += 1
        actual_status = _item_answer_status(item)
        is_refusal = actual_status in refusal_set
        if is_refusal:
            refusals += 1
        if is_correct and actual_status == "answered":
            correct_answers += 1
        elif is_correct and is_refusal:
            correct_refusals += 1
        counts = _audit_counts(item)
        total_claims += int(counts["total_claims"])
        checkable_claims += int(counts["checkable_claims"])
        supported_claims += int(counts["supported_claims"])
        support_status = _item_support_status(item)
        if is_correct and support_status == "not_supported":
            correct_but_unsupported += 1
        if is_correct and support_status == "supported":
            correct_and_supported += 1
    return {
        "n_items": n_items,
        "n_questions": len(question_ids),
        "correctness": correct / n_items if n_items else 0.0,
        "correct_answers": correct_answers,
        "correct_refusals": correct_refusals,
        "refusals": refusals,
        "refusal_rate": refusals / n_items if n_items else 0.0,
        "wrong_status_right_content": wrong_status_right_content,
        "claim_coverage": checkable_claims / total_claims if total_claims else 0.0,
        "evidence_support": (
            supported_claims / checkable_claims if checkable_claims else 0.0
        ),
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "correct_but_unsupported": correct_but_unsupported,
        "correct_and_supported": correct_and_supported,
    }


def _correctness_by_support(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows: dict[str, dict[str, int]] = {
        "correct": {bucket: 0 for bucket in SUPPORT_BUCKETS},
        "incorrect": {bucket: 0 for bucket in SUPPORT_BUCKETS},
    }
    for item in items:
        row = "correct" if _item_is_correct(item) else "incorrect"
        bucket = _item_support_status(item)
        rows[row][bucket] = rows[row].get(bucket, 0) + 1
    for row in rows.values():
        row["total"] = sum(row.get(bucket, 0) for bucket in SUPPORT_BUCKETS)
    totals = {
        bucket: rows["correct"].get(bucket, 0) + rows["incorrect"].get(bucket, 0)
        for bucket in SUPPORT_BUCKETS
    }
    totals["total"] = len(items)
    return {
        "columns": list(SUPPORT_BUCKETS),
        "rows": rows,
        "totals": totals,
        "correct_but_unsupported": rows["correct"].get("not_supported", 0),
        "correct_and_supported": rows["correct"].get("supported", 0),
    }


def _aggregate_claim_audit(items: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    keys = (
        "total_claims",
        "checkable_claims",
        "uncheckable_claims",
        "supported_claims",
        "unsupported_claims",
        "misattributed_claims",
    )
    totals = {key: 0 for key in keys}
    totals["extra_supported_claims"] = 0
    for item in items:
        counts = _audit_counts(item)
        for key in keys:
            totals[key] += int(counts[key])
        totals["extra_supported_claims"] += int(
            item.get("extra_supported_claims", 0) or 0
        )
    return totals


def _summarize_tool_use(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tool_calls = [int(item.get("tool_calls", 0) or 0) for item in items]
    total_tool_calls = sum(tool_calls)
    return {
        "total_tool_calls": total_tool_calls,
        "items_with_tool_calls": sum(1 for count in tool_calls if count > 0),
        "mean_tool_calls_per_item": (
            total_tool_calls / len(items) if items else 0.0
        ),
    }


def _summarize_usage(
    items: Sequence[Mapping[str, Any]],
    budget_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    llm_calls = 0
    tool_calls = 0
    wall_clock_seconds = 0.0
    all_costs_known = True
    cost_sum = 0.0
    for item in items:
        usage = _item_usage(item)
        input_tokens += int(usage["input_tokens"])
        output_tokens += int(usage["output_tokens"])
        total_tokens += int(usage["total_tokens"])
        llm_calls += int(usage["llm_calls"])
        tool_calls += int(usage["tool_calls"])
        wall_clock_seconds += float(usage["wall_clock_seconds"])
        if usage["cost_usd"] is None:
            all_costs_known = False
        else:
            cost_sum += float(usage["cost_usd"])
    budget = dict(budget_snapshot) if isinstance(budget_snapshot, Mapping) else {}
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cost_usd": cost_sum if all_costs_known else None,
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "wall_clock_seconds": wall_clock_seconds,
        "budget_caps": {
            "max_model_calls_per_run": budget.get("max_model_calls_per_run"),
            "max_tokens_per_run": budget.get("max_tokens_per_run"),
            "max_cost_usd_per_run": budget.get("max_cost_usd_per_run"),
        },
        "budget_usage": {
            "model_calls": budget.get("model_calls"),
            "total_tokens": budget.get("total_tokens"),
            "total_cost_usd": budget.get("total_cost_usd"),
            "stopped": budget.get("stopped"),
            "stop_reason": budget.get("stop_reason"),
        },
        "budget_snapshot": budget,
    }


def _summarize_repeat_spread(
    items: Sequence[Mapping[str, Any]],
    *,
    scoring_config: Any = None,
    refusal_statuses: Sequence[str] | str | None = None,
) -> dict[str, Any]:
    groups: dict[int, list[Mapping[str, Any]]] = {}
    for item in items:
        raw_repeat = item.get("repeat")
        if isinstance(raw_repeat, bool) or raw_repeat is None:
            continue
        try:
            repeat = int(raw_repeat)
        except (TypeError, ValueError):
            continue
        groups.setdefault(repeat, []).append(item)
    by_repeat: dict[str, dict[str, Any]] = {}
    for repeat in sorted(groups):
        group = groups[repeat]
        summary = _summarize_items(
            group,
            scoring_config=scoring_config,
            refusal_statuses=refusal_statuses,
        )
        usage = _summarize_usage(group)
        by_repeat[str(repeat)] = {
            "n_items": summary["n_items"],
            "correctness": summary["correctness"],
            "correct_answers": summary["correct_answers"],
            "correct_refusals": summary["correct_refusals"],
            "refusals": summary["refusals"],
            "refusal_rate": summary["refusal_rate"],
            "wrong_status_right_content": summary["wrong_status_right_content"],
            "claim_coverage": summary["claim_coverage"],
            "evidence_support": summary["evidence_support"],
            "correct_but_unsupported": summary["correct_but_unsupported"],
            "total_tokens": usage["total_tokens"],
            "llm_calls": usage["llm_calls"],
            "wall_clock_seconds": usage["wall_clock_seconds"],
        }
    spread: dict[str, dict[str, Any]] = {}
    for key in ("correctness", "claim_coverage", "evidence_support"):
        values = [float(block[key]) for block in by_repeat.values()]
        if values:
            spread[key] = {
                "min": min(values),
                "max": max(values),
                "range": max(values) - min(values),
                "stdev": statistics.pstdev(values),
                "n_repeats": len(values),
            }
        else:
            spread[key] = {
                "min": None,
                "max": None,
                "range": 0.0,
                "stdev": 0.0,
                "n_repeats": 0,
            }
    return {"by_repeat": by_repeat, "spread": spread}


def _enrich_items(
    items: Sequence[Mapping[str, Any]],
    question_meta: Mapping[str, Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for item in items:
        enriched_item = dict(item)
        question_id = enriched_item.get("question_id")
        question = (
            question_meta.get(question_id)
            if question_meta is not None and question_id is not None
            else None
        )
        if isinstance(question, Mapping):
            if enriched_item.get("category") is None:
                enriched_item["category"] = question.get("category")
            if enriched_item.get("disease") is None:
                enriched_item["disease"] = question.get("disease")
            if enriched_item.get("well_studied") is None:
                enriched_item["well_studied"] = question.get("well_studied")
        enriched.append(enriched_item)
    return enriched


def _well_studied_key(item: Mapping[str, Any]) -> str:
    value = item.get("well_studied")
    if value is None:
        return "unknown"
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "false"}:
            return lowered
    return "true" if bool(value) else "false"


def _section_analysis(
    items: Sequence[Mapping[str, Any]],
    *,
    disease_slugs: Sequence[str],
    budget_snapshot: Mapping[str, Any] | None,
    scoring_config: Any = None,
    refusal_statuses: Sequence[str] | str | None = None,
) -> dict[str, Any]:
    categories: dict[str, dict[str, Any]] = {}
    category_names = list(CATEGORY_ORDER)
    for item in items:
        category = item.get("category")
        if isinstance(category, str) and category not in category_names:
            category_names.append(category)
    for category in category_names:
        categories[category] = _summarize_items(
            [item for item in items if item.get("category") == category],
            scoring_config=scoring_config,
            refusal_statuses=refusal_statuses,
        )
    diseases: list[str] = list(dict.fromkeys(str(slug) for slug in disease_slugs))
    for item in items:
        disease = item.get("disease")
        if isinstance(disease, str) and disease not in diseases:
            diseases.append(disease)
    by_disease = {
        disease: _summarize_items(
            [item for item in items if item.get("disease") == disease],
            scoring_config=scoring_config,
            refusal_statuses=refusal_statuses,
        )
        for disease in diseases
    }
    by_well_studied: dict[str, dict[str, Any]] = {
        "true": _summarize_items(
            [item for item in items if _well_studied_key(item) == "true"],
            scoring_config=scoring_config,
            refusal_statuses=refusal_statuses,
        ),
        "false": _summarize_items(
            [item for item in items if _well_studied_key(item) == "false"],
            scoring_config=scoring_config,
            refusal_statuses=refusal_statuses,
        ),
    }
    if any(_well_studied_key(item) == "unknown" for item in items):
        by_well_studied["unknown"] = _summarize_items(
            [item for item in items if _well_studied_key(item) == "unknown"],
            scoring_config=scoring_config,
            refusal_statuses=refusal_statuses,
        )
    summary = _summarize_items(
        items,
        scoring_config=scoring_config,
        refusal_statuses=refusal_statuses,
    )
    return {
        **summary,
        "categories": categories,
        "correctness_by_support": _correctness_by_support(items),
        "by_disease": by_disease,
        "by_well_studied": by_well_studied,
        "repeat_spread": _summarize_repeat_spread(
            items,
            scoring_config=scoring_config,
            refusal_statuses=refusal_statuses,
        ),
        "claim_audit": _aggregate_claim_audit(items),
        "lookup": _summarize_items(
            [item for item in items if item.get("category") == "lookup"],
            scoring_config=scoring_config,
            refusal_statuses=refusal_statuses,
        ),
        "tool_use": _summarize_tool_use(items),
        "usage": _summarize_usage(items, budget_snapshot),
    }


def build_analysis(
    items: Sequence[Mapping[str, Any]],
    *,
    question_meta: Mapping[str, Mapping[str, Any]] | None = None,
    disease_slugs: Sequence[str] | None = None,
    budget_snapshot: Mapping[str, Any] | None = None,
    scoring_config: Any = None,
    refusal_statuses: Sequence[str] | str | None = None,
) -> dict[str, Any]:
    """Build the Task 7 analysis blocks for all configurations and overall."""
    enriched = _enrich_items(items, question_meta)
    resolved_refusal_statuses = _resolve_refusal_statuses(
        scoring_config, refusal_statuses
    )
    if disease_slugs is None:
        slugs = sorted(
            {
                str(item.get("disease"))
                for item in enriched
                if isinstance(item.get("disease"), str)
            }
        )
    else:
        slugs = list(dict.fromkeys(str(slug) for slug in disease_slugs))
    labels = list(CONFIGURATION_LABELS)
    for item in enriched:
        config = item.get("config")
        if isinstance(config, str) and config not in labels:
            labels.append(config)
    by_configuration = {
        label: _section_analysis(
            [item for item in enriched if item.get("config") == label],
            disease_slugs=slugs,
            budget_snapshot=budget_snapshot,
            scoring_config=scoring_config,
            refusal_statuses=resolved_refusal_statuses,
        )
        for label in labels
    }
    overall = _section_analysis(
        enriched,
        disease_slugs=slugs,
        budget_snapshot=budget_snapshot,
        scoring_config=scoring_config,
        refusal_statuses=resolved_refusal_statuses,
    )
    lookup_by_configuration = {
        label: by_configuration[label]["lookup"] for label in labels
    }
    agent_correctness = float(lookup_by_configuration.get("agent", {}).get("correctness", 0.0))
    no_tools_correctness = float(
        lookup_by_configuration.get("no_tools", {}).get("correctness", 0.0)
    )
    agent_vs_no_tools = {
        "agent_correctness": agent_correctness,
        "no_tools_correctness": no_tools_correctness,
        "delta": agent_correctness - no_tools_correctness,
        "agent_beats_no_tools": agent_correctness > no_tools_correctness,
    }
    return {
        "by_configuration": by_configuration,
        "overall": overall,
        "correctness": overall["correctness"],
        "correct_answers": overall["correct_answers"],
        "correct_refusals": overall["correct_refusals"],
        "refusals": overall["refusals"],
        "refusal_rate": overall["refusal_rate"],
        "wrong_status_right_content": overall["wrong_status_right_content"],
        "outcome_counts": overall["outcome_counts"],
        "categories": overall["categories"],
        "correctness_by_support": overall["correctness_by_support"],
        "by_disease": overall["by_disease"],
        "by_well_studied": overall["by_well_studied"],
        "repeat_spread": {
            **{
                label: by_configuration[label]["repeat_spread"] for label in labels
            },
            "overall": overall["repeat_spread"],
        },
        "claim_audit": {
            **{label: by_configuration[label]["claim_audit"] for label in labels},
            "overall": overall["claim_audit"],
        },
        "lookup_comparison": {
            "by_configuration": lookup_by_configuration,
            "agent_vs_no_tools_lookup": agent_vs_no_tools,
        },
        "agent_vs_no_tools_lookup": agent_vs_no_tools,
        "tool_use": {
            **{label: by_configuration[label]["tool_use"] for label in labels},
            "overall": overall["tool_use"],
        },
        "usage": {
            **{label: by_configuration[label]["usage"] for label in labels},
            "overall": overall["usage"],
        },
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
        "cache_hit": False,
        "cache_key": None,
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
    cache_dir: Path,
    prompts: Mapping[str, str],
    tool_descriptions: Mapping[str, str],
    tool_descriptions_hash: str,
    max_tool_calls: int,
    max_output_tokens: int,
    budget: Any,
) -> dict[str, Any]:
    trace_path = trace_dir / _trace_filename(label, str(question["id"]), repeat)
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    configured_model = str(config.get("model") or "")
    item_cache_key = cache_key(
        label,
        question,
        prompts[label],
        configured_model,
        repeat,
        tool_descriptions_hash,
        max_tool_calls,
        max_output_tokens,
    )
    cache_load_start = time.perf_counter()
    cached = _load_cached_item(cache_dir, item_cache_key)
    if cached is not None:
        cached_trace_entries = cached.get("trace_entries") or []
        if not isinstance(cached_trace_entries, list):
            cached_trace_entries = []
        _write_trace_entries(trace_path, cached_trace_entries)
        cache_elapsed = time.perf_counter() - cache_load_start
        cached_usage_raw = cached.get("usage")
        cached_usage: dict[str, Any] = (
            dict(cached_usage_raw) if isinstance(cached_usage_raw, Mapping) else {}
        )
        cached_resolved_models = [
            str(model)
            for model in (cached.get("resolved_models") or [])
            if model is not None and str(model)
        ]
        cached_resolved_model = cached.get("resolved_model")
        if cached_resolved_model is not None:
            cached_resolved_model = str(cached_resolved_model)
        return {
            "config": label,
            "question_id": question["id"],
            "category": question.get("category"),
            "disease": question.get("disease"),
            "well_studied": question.get("well_studied"),
            "repeat": repeat,
            "status": "completed",
            "answer": cached.get("answer"),
            "schema_failure": cached.get("schema_failure"),
            "error": cached.get("error"),
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost_usd": None,
            },
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cost_usd": None,
            "llm_calls": 0,
            "tool_calls": 0,
            "configured_model": str(
                cached.get("configured_model") or configured_model
            ),
            "resolved_model": cached_resolved_model,
            "resolved_models": cached_resolved_models,
            "model_changed": bool(cached.get("model_changed", False)),
            "budget_stopped": False,
            "budget_stop_reason": None,
            "elapsed_seconds": cache_elapsed,
            "trace_path": str(trace_path),
            "cache_hit": True,
            "cache_key": item_cache_key,
            "cached_usage": cached_usage,
            "cached_llm_calls": int(cached.get("llm_calls", 0) or 0),
            "cached_tool_calls": int(cached.get("tool_calls", 0) or 0),
        }
    trace_path.write_text("", encoding="utf-8")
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

    if (
        status == "completed"
        and not budget_stopped
        and error is None
        and schema_failure is None
    ):
        trace_entries = _read_trace_entries(trace_path)
        _write_cached_item(
            cache_dir,
            item_cache_key,
            {
                "cache_key": item_cache_key,
                "config": label,
                "question_id": question["id"],
                "repeat": repeat,
                "answer": answer,
                "schema_failure": schema_failure,
                "error": error,
                "usage": usage,
                "llm_calls": llm_calls,
                "tool_calls": tool_calls,
                "configured_model": configured_model,
                "resolved_model": resolved_model,
                "resolved_models": resolved_models,
                "model_changed": model_changed,
                "trace_entries": trace_entries,
            },
        )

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
        "cache_hit": False,
        "cache_key": item_cache_key,
    }

async def run_eval_async(
    config: Mapping[str, Any],
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    questions_path: str | Path = DEFAULT_QUESTIONS_PATH,
    output_path: str | Path | None = None,
    trace_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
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
    scoring_config = config_dict.get("scoring")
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
    if cache_dir is None:
        evaluation = config_dict.get("evaluation")
        raw_cache_dir = (
            evaluation.get("cache_dir")
            if isinstance(evaluation, Mapping)
            else None
        )
        if not raw_cache_dir:
            raw_cache_dir = DEFAULT_CACHE_DIR
        cache_dir = _repo_path(str(raw_cache_dir))
    cache_dir = Path(cache_dir)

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
    tool_descriptions_hash = sha256_text(
        json.dumps(tool_descriptions, ensure_ascii=False, sort_keys=True)
    )
    snapshot_store = SnapshotStore(SNAPSHOT_DIR)
    question_meta = {
        str(question.get("id")): question
        for question in selected_list
        if question.get("id") is not None
    }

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
                cache_dir=cache_dir,
                prompts=prompts,
                tool_descriptions=tool_descriptions,
                tool_descriptions_hash=tool_descriptions_hash,
                max_tool_calls=max_tool_calls,
                max_output_tokens=max_output_tokens,
                budget=budget,
            )

    raw_items = list(await asyncio.gather(*(run_one(*entry) for entry in plan)))
    record_index_cache: dict[str, Mapping[str, Any]] = {}
    items = []
    for raw_item in raw_items:
        item = dict(raw_item)
        question = question_meta.get(str(item.get("question_id")))
        if question is None:
            question = {
                "id": item.get("question_id"),
                "category": item.get("category"),
                "disease": item.get("disease"),
                "well_studied": item.get("well_studied"),
            }
        elif item.get("well_studied") is None:
            item["well_studied"] = question.get("well_studied")
        answer = item.get("answer")
        has_answer = isinstance(answer, Mapping) and item.get("status") == "completed"
        trace_path = item.get("trace_path")
        trace_arg: Any = []
        if isinstance(trace_path, str) and trace_path and Path(trace_path).is_file():
            trace_arg = trace_path
        if has_answer:
            question_key = str(question.get("id"))
            record_index = record_index_cache.get(question_key)
            if record_index is None:
                record_index = build_question_record_index(question, snapshot_store)
                record_index_cache[question_key] = record_index
            item.update(
                build_scoring_fields(
                    question,
                    answer,
                    trace=trace_arg,
                    record_index=record_index,
                    scoring_config=scoring_config,
                )
            )
        else:
            item.update(
                build_scoring_fields(
                    question,
                    {},
                    trace=trace_arg,
                    record_index={},
                    scoring_config=scoring_config,
                )
            )
        items.append(item)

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
        "system_prompt_hashes": {
            label: sha256_text(prompts[label]) for label in CONFIGURATION_LABELS
        },
        "tool_descriptions": str(TOOL_DESCRIPTIONS_PATH),
        "tool_descriptions_hash": tool_descriptions_hash,
        "snapshot": str(SNAPSHOT_PATH),
        "cache_dir": str(cache_dir),
        "cache_policy": (
            "Per-item disk cache keyed by config, question, prompt hash, model, "
            "repeat, and tool config. Cache hits replay cached trace entries and "
            "report zero current usage/calls; cached usage is kept in cached_usage. "
            "Budget-stopped, failed, and schema-failure items are not cached."
        ),
    }
    configurations_metadata = {
        label: {
            **dict(CONFIGURATION_SPECS[label]),
            "prompt_hash": sha256_text(prompts[label]),
            "tool_descriptions_hash": tool_descriptions_hash,
        }
        for label in CONFIGURATION_LABELS
    }
    analysis = build_analysis(
        items,
        question_meta=question_meta,
        disease_slugs=list(
            dict.fromkeys(
                str(entry.get("slug"))
                for entry in (config_dict.get("diseases") or [])
                if isinstance(entry, Mapping) and entry.get("slug")
            )
        ),
        budget_snapshot=budget_snapshot,
        scoring_config=scoring_config,
    )

    result = {
        "schema_version": 1,
        "mode": "dry_run" if limit is not None else "baseline",
        "counts": counts,
        "settings": settings,
        "configurations": configurations_metadata,
        "questions": questions_metadata,
        "items": items,
        "analysis": analysis,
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
