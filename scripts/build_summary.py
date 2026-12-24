#!/usr/bin/env python3
"""Build results/summary.json from the stored dev and test evaluation results.

Every evaluation number used by the generated README comes from this script
and is stored in results/summary.json. The script reads only stored result
JSON, the question set, the config and snapshot metadata; it makes no model,
tool or network calls and never prints secrets.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = "results/summary.json"
QUESTIONS_PATH = "evals/questions_dev.jsonl"
TEST_QUESTIONS_PATH = "evals/questions_test.jsonl"
TEST_RESULT_PATH = "results/eval_test_final.json"
CURRENT_DEV_RESULT_PATH = "results/eval_dev_current_model.json"
CONFIG_PATH = "configs/default.yaml"
SNAPSHOT_PATH = "data/snapshot/SNAPSHOT.json"

CONFIGURATIONS = ("agent", "no_tools", "unhelpful_prompt")
CATEGORY_ORDER = ("lookup", "comparison", "multi-hop", "evidence-limits", "not-in-snapshot")
DEFAULT_REFUSAL_STATUSES = ("insufficient_evidence", "not_in_snapshot")
SUPPORT_BUCKETS = ("supported", "not_supported", "no_checkable_claims")

REVISION_SPECS = (
    (
        "A",
        "results/eval_dev_baseline.json",
        "Original run with the original scorer.",
        "original scorer",
        "original prompt",
    ),
    (
        "B",
        "results/eval_dev_baseline_rescored.json",
        "Stored answers rescored with scorer rules 1-3.",
        "scorer rules 1-3",
        "original prompt",
    ),
    (
        "B2",
        "results/eval_dev_baseline_rescored_b2.json",
        "Stored answers rescored with scorer rules 1-5.",
        "scorer rules 1-5",
        "original prompt",
    ),
    (
        "C",
        "results/eval_dev_c.json",
        "Fresh run after the status-definition prompt clarification, scored with rules 1-5.",
        "scorer rules 1-5",
        "clarified prompt",
    ),
    (
        "C2",
        "results/eval_dev_c2.json",
        "Stored C answers re-audited with audit rules 6-8.",
        "scorer rules 1-5",
        "clarified prompt",
    ),
)

# The three worked examples in the clarified prompt are themselves dev questions.
EXCLUDED_QUESTION_IDS = (
    "rheumatoid-arthritis:lookup:clinical:HRH2",
    "rheumatoid-arthritis:evidence-limits:animal_model:CDKN1A",
    "type-2-diabetes:not-in-snapshot:rna_expression_level:NEUROD1",
)

# Hand-label results recorded in NOTES.md after the A/B/B2/C/C2 hand-checks.
HAND_CHECKS = {
    "scorer_20_item": {
        "source": "NOTES.md: Task 7 diagnosis hand-check and scorer-rule sections",
        "total": 20,
        "human_correct": 19,
        "original_scorer_correct": 2,
        "original_disagreements": 17,
        "all_disagreements_schema_or_status": True,
        "frozen_before_fixes": True,
        "declared_before_implementation": True,
        "intermediate_rules_1_3": {
            "exact_agreement": 9,
            "content_agreement": 15,
        },
        "fixed_rules_1_5": {
            "human_correct_items_scored_right_content": 19,
            "content_agreement": 20,
            "exact_agreement": 14,
            "exact_disagreements": 6,
            "human_wrong_item": (
                "type-2-diabetes:multi-hop:genetic_association:NDUFS4"
            ),
            "false_positive_right_content": 0,
        },
    },
    "misattributed_samples": {
        "source": "NOTES.md: B2 and C2 misattributed-claim hand-checks",
        "B2": {
            "seed": 20261224,
            "total": 10,
            "genuine_misattributed": 0,
            "auditor_matching_failures": 10,
            "reclassified_supported_after_rules_6_8": 10,
        },
        "C2": {
            "seed": 20261225,
            "total": 10,
            "genuine_misattributed": 0,
            "auditor_matching_failures": 10,
        },
        "pooled": {
            "total": 20,
            "genuine_misattributed": 0,
            "auditor_matching_failures": 20,
            "upper_bound_95_pct": 15.0,
            "upper_bound_note": "about 15% (rule-of-three approximation for 0/20)",
        },
    },
}

SERVICE_DETAILS = {
    "framework": "FastAPI",
    "run_command": (
        ".venv/bin/uvicorn service.app:app --host 127.0.0.1 --port 8000"
    ),
    "local_url": "http://127.0.0.1:8000/",
    "page_file": "service/static/index.html",
    "endpoints": [
        "POST /ask",
        "GET /health",
        "GET /records/{record_id:path}",
        "POST /feedback",
    ],
    "endpoints_text": (
        "POST /ask, GET /health, GET /records/{record_id:path}, and POST /feedback"
    ),
    "screenshots": {
        "mixed_audit": {
            "path": "docs/service-screenshot.png",
            "alt": (
                "Target Evidence Audit service page for CEP68 showing three "
                "supported claims and one flagged misattributed claim"
            ),
            "question": (
                "CEP68 multi-hop genetic association, tractability and safety "
                "liability question"
            ),
        },
        "limits": {
            "path": "docs/service-screenshot-limits.png",
            "alt": (
                "Target Evidence Audit service page showing a not_in_snapshot "
                "refusal for a CAMK1D RNA expression level question"
            ),
            "question": "CAMK1D RNA expression level in type 2 diabetes mellitus",
        },
    },
    "feedback_log": "results/feedback.jsonl",
    "feedback_log_gitignored": True,
    "feedback_summary_command": ".venv/bin/python scripts/summarise_feedback.py",
    "no_real_users": True,
    "record_link_note": (
        "Every cited record id links to /records/<record_id>, which returns "
        "the pinned snapshot record JSON."
    ),
    "audit_status_note": (
        "Each claim is shown separately with its cited record ids and audit "
        "status: supported, misattributed, unsupported or uncheckable."
    ),
    "service_readme": "service/README.md",
}


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _load_questions(path: Path) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc
        if isinstance(item, dict):
            questions.append(item)
    return questions


def _load_config(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return loaded


def _item_answer_status(item: Mapping[str, Any]) -> str | None:
    answer = item.get("answer")
    if isinstance(answer, Mapping):
        status = answer.get("status")
        if isinstance(status, str) and status:
            return status
    return None


def _item_outcome(item: Mapping[str, Any]) -> str:
    outcome = item.get("outcome")
    if isinstance(outcome, str) and outcome:
        return outcome
    return "correct" if item.get("correct") is True else "wrong"


def _item_is_correct(item: Mapping[str, Any]) -> bool:
    if isinstance(item.get("correct"), bool):
        return bool(item["correct"])
    return _item_outcome(item) == "correct"


def _item_count(item: Mapping[str, Any], key: str) -> int:
    value = item.get(key)
    if value is None:
        audit = item.get("audit")
        if isinstance(audit, Mapping):
            value = audit.get(key)
    if isinstance(value, bool):
        return 0
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _support_bucket(item: Mapping[str, Any]) -> str:
    raw = item.get("support_status")
    if raw in SUPPORT_BUCKETS:
        return str(raw)
    checkable = _item_count(item, "checkable_claims")
    supported = _item_count(item, "supported_claims")
    if checkable == 0:
        return "no_checkable_claims"
    if supported == checkable:
        return "supported"
    return "not_supported"


def _refusal_statuses(config: Mapping[str, Any]) -> tuple[str, ...]:
    scoring = config.get("scoring")
    if isinstance(scoring, Mapping):
        raw = scoring.get("refusal_statuses")
        if isinstance(raw, (list, tuple)):
            values = tuple(str(value) for value in raw if isinstance(value, str))
            if values:
                return values
    return DEFAULT_REFUSAL_STATUSES


def summarize_items(
    items: Sequence[Mapping[str, Any]],
    *,
    refusal_statuses: Sequence[str] = DEFAULT_REFUSAL_STATUSES,
) -> dict[str, Any]:
    """Aggregate the stored item fields used by the dev evaluation."""
    n_items = len(items)
    refusal_set = set(refusal_statuses)
    question_ids = {
        item.get("question_id")
        for item in items
        if item.get("question_id") is not None
    }
    outcomes = Counter(_item_outcome(item) for item in items)
    correct = sum(1 for item in items if _item_is_correct(item))
    correct_answers = sum(
        1
        for item in items
        if _item_is_correct(item) and _item_answer_status(item) == "answered"
    )
    refusals = sum(
        1 for item in items if _item_answer_status(item) in refusal_set
    )
    correct_refusals = sum(
        1
        for item in items
        if _item_is_correct(item) and _item_answer_status(item) in refusal_set
    )
    total_claims = sum(_item_count(item, "total_claims") for item in items)
    checkable_claims = sum(_item_count(item, "checkable_claims") for item in items)
    uncheckable_claims = sum(
        _item_count(item, "uncheckable_claims") for item in items
    )
    supported_claims = sum(_item_count(item, "supported_claims") for item in items)
    unsupported_claims = sum(
        _item_count(item, "unsupported_claims") for item in items
    )
    misattributed_claims = sum(
        _item_count(item, "misattributed_claims") for item in items
    )
    extra_supported_claims = sum(
        _item_count(item, "extra_supported_claims") for item in items
    )
    correct_and_supported = sum(
        1
        for item in items
        if _item_is_correct(item) and _support_bucket(item) == "supported"
    )
    correct_but_unsupported = sum(
        1
        for item in items
        if _item_is_correct(item) and _support_bucket(item) == "not_supported"
    )
    return {
        "n_items": n_items,
        "n_questions": len(question_ids),
        "correct": correct,
        "correctness": correct / n_items if n_items else 0.0,
        "correct_answers": correct_answers,
        "correct_refusals": correct_refusals,
        "refusals": refusals,
        "refusal_rate": refusals / n_items if n_items else 0.0,
        "wrong_status_right_content": outcomes.get("wrong_status_right_content", 0),
        "outcome_counts": dict(sorted(outcomes.items())),
        "total_claims": total_claims,
        "checkable_claims": checkable_claims,
        "uncheckable_claims": uncheckable_claims,
        "supported_claims": supported_claims,
        "unsupported_claims": unsupported_claims,
        "misattributed_claims": misattributed_claims,
        "extra_supported_claims": extra_supported_claims,
        "claim_coverage": (
            checkable_claims / total_claims if total_claims else 0.0
        ),
        "evidence_support": (
            supported_claims / checkable_claims if checkable_claims else 0.0
        ),
        "correct_and_supported": correct_and_supported,
        "correct_but_unsupported": correct_but_unsupported,
    }


def correctness_by_support(
    items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    rows: dict[str, dict[str, int]] = {
        "correct": {bucket: 0 for bucket in SUPPORT_BUCKETS},
        "incorrect": {bucket: 0 for bucket in SUPPORT_BUCKETS},
    }
    for item in items:
        row = "correct" if _item_is_correct(item) else "incorrect"
        rows[row][_support_bucket(item)] += 1
    for row in rows.values():
        row["total"] = sum(row[bucket] for bucket in SUPPORT_BUCKETS)
    totals = {
        bucket: rows["correct"][bucket] + rows["incorrect"][bucket]
        for bucket in SUPPORT_BUCKETS
    }
    totals["total"] = len(items)
    return {
        "columns": list(SUPPORT_BUCKETS),
        "rows": rows,
        "totals": totals,
        "correct_and_supported": rows["correct"]["supported"],
        "correct_but_unsupported": rows["correct"]["not_supported"],
    }


def repeat_spread(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[int, list[Mapping[str, Any]]] = {}
    for item in items:
        raw = item.get("repeat")
        if isinstance(raw, bool) or raw is None:
            continue
        try:
            repeat = int(raw)
        except (TypeError, ValueError):
            continue
        groups.setdefault(repeat, []).append(item)
    by_repeat: dict[str, dict[str, Any]] = {}
    for repeat in sorted(groups):
        by_repeat[str(repeat)] = summarize_items(groups[repeat])
    spread: dict[str, dict[str, Any]] = {}
    for key in ("correctness", "claim_coverage", "evidence_support"):
        values = [float(block[key]) for block in by_repeat.values()]
        spread[key] = {
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "range": max(values) - min(values) if values else 0.0,
            "stdev": statistics.pstdev(values) if values else 0.0,
            "n_repeats": len(values),
        }
    return {"by_repeat": by_repeat, "spread": spread}


def usage_summary(
    result: Mapping[str, Any],
    *,
    result_file: str,
) -> dict[str, Any]:
    analysis = result.get("analysis")
    analysis = analysis if isinstance(analysis, Mapping) else {}
    analysis_usage = analysis.get("usage")
    analysis_usage = analysis_usage if isinstance(analysis_usage, Mapping) else {}
    workers_raw = (result.get("settings") or {}).get("workers", 4)
    try:
        workers = int(workers_raw)
    except (TypeError, ValueError):
        workers = 4
    usage_keys = (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cost_usd",
        "llm_calls",
        "tool_calls",
        "wall_clock_seconds",
    )

    def block(label: str) -> dict[str, Any]:
        raw = analysis_usage.get(label)
        source = raw if isinstance(raw, Mapping) else {}
        out = {key: source.get(key) for key in usage_keys}
        wall = source.get("wall_clock_seconds")
        out["wall_clock_seconds_at_workers"] = (
            float(wall) / workers
            if isinstance(wall, (int, float)) and workers > 0
            else None
        )
        return out

    budget_raw = result.get("budget")
    budget = budget_raw if isinstance(budget_raw, Mapping) else {}
    budget_keys = (
        "max_model_calls_per_run",
        "max_tokens_per_run",
        "max_cost_usd_per_run",
        "model_calls",
        "total_tokens",
        "total_cost_usd",
        "cost_cap_enforced",
        "stopped",
        "stop_reason",
    )
    return {
        "result_file": result_file,
        "workers": workers,
        "agent": block("agent"),
        "all_configurations": block("overall"),
        "budget": {key: budget.get(key) for key in budget_keys},
        "budget_stopped": result.get("budget_stopped"),
        "budget_stop_reason": result.get("budget_stop_reason"),
        "cost_note": (
            "The router reports token usage but no monetary cost; cost_usd is "
            "null and the configured cost cap is recorded as unenforced."
        ),
    }


def _snapshot_summary(snapshot_raw: Mapping[str, Any]) -> dict[str, Any]:
    platform = snapshot_raw.get("platform")
    platform = platform if isinstance(platform, Mapping) else {}
    release = platform.get("data_release")
    release = release if isinstance(release, Mapping) else {}
    api_version = platform.get("api_version")
    api_version = api_version if isinstance(api_version, Mapping) else {}
    release_label = ".".join(
        str(part)
        for part in (release.get("year"), release.get("month"))
        if part is not None
    )
    api_label = ".".join(
        str(part)
        for part in (
            api_version.get("x"),
            api_version.get("y"),
            api_version.get("z"),
        )
        if part is not None
    )
    licence = snapshot_raw.get("licence")
    licence = licence if isinstance(licence, Mapping) else {}
    diseases_raw = snapshot_raw.get("diseases")
    diseases_raw = diseases_raw if isinstance(diseases_raw, Mapping) else {}
    diseases: dict[str, dict[str, Any]] = {}
    for slug, raw in sorted(diseases_raw.items()):
        if not isinstance(raw, Mapping):
            continue
        diseases[str(slug)] = {
            "id": raw.get("id"),
            "name": raw.get("name"),
            "target_count": raw.get("target_count"),
            "record_counts": raw.get("record_counts"),
        }
    policy = snapshot_raw.get("snapshot_policy")
    policy = policy if isinstance(policy, Mapping) else {}
    target_selection = policy.get("target_selection")
    target_selection = (
        target_selection if isinstance(target_selection, Mapping) else {}
    )
    return {
        "source": "Open Targets Platform",
        "query_date": snapshot_raw.get("query_date"),
        "platform_name": platform.get("name"),
        "data_prefix": platform.get("data_prefix"),
        "data_release": release_label,
        "api_version": api_label,
        "endpoint": platform.get("endpoint"),
        "licence": {
            "name": licence.get("name"),
            "url": licence.get("url"),
            "platform_docs": licence.get("platform_docs"),
            "note": licence.get("note"),
            "citation": licence.get("citation"),
        },
        "diseases": diseases,
        "targets_per_disease": target_selection.get("count_per_disease"),
        "snapshot_file": SNAPSHOT_PATH,
        "config_hash": snapshot_raw.get("config_hash"),
        "git_commit": snapshot_raw.get("git_commit"),
    }


def _remaining_wrong_status(
    agent_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    wrong = [
        item
        for item in agent_items
        if _item_outcome(item) == "wrong_status_right_content"
    ]
    question_ids = sorted(
        {
            str(item.get("question_id"))
            for item in wrong
            if item.get("question_id") is not None
        }
    )
    categories = sorted(
        {str(item.get("category")) for item in wrong if item.get("category")}
    )
    diseases = sorted(
        {str(item.get("disease")) for item in wrong if item.get("disease")}
    )
    actual_statuses = sorted(
        {
            str(_item_answer_status(item))
            for item in wrong
            if _item_answer_status(item) is not None
        }
    )
    expected_statuses: set[str] = set()
    for item in wrong:
        scoring = item.get("scoring")
        if isinstance(scoring, Mapping) and scoring.get("expected_status"):
            expected_statuses.add(str(scoring["expected_status"]))
    prefixes = sorted({":".join(qid.split(":")[:3]) for qid in question_ids})
    families = sorted(
        {":".join(prefix.split(":")[1:]) for prefix in prefixes if ":" in prefix}
    )
    repeats = sorted(
        {
            int(item["repeat"])
            for item in wrong
            if isinstance(item.get("repeat"), int)
            and not isinstance(item.get("repeat"), bool)
        }
    )
    return {
        "count": len(wrong),
        "n_questions": len(question_ids),
        "question_ids": question_ids,
        "repeats": len(repeats),
        "categories": categories,
        "diseases": diseases,
        "actual_statuses": actual_statuses,
        "expected_statuses": sorted(expected_statuses),
        "question_families": families,
        "question_family": families[0] if len(families) == 1 else ", ".join(families),
        "category": categories[0] if len(categories) == 1 else ", ".join(categories),
        "disease": diseases[0] if len(diseases) == 1 else ", ".join(diseases),
        "actual_status": (
            actual_statuses[0]
            if len(actual_statuses) == 1
            else ", ".join(actual_statuses)
        ),
        "expected_status": (
            sorted(expected_statuses)[0]
            if len(expected_statuses) == 1
            else ", ".join(sorted(expected_statuses))
        ),
    }


def _lookup_comparison(
    items: Sequence[Mapping[str, Any]],
    *,
    refusal_statuses: Sequence[str],
) -> dict[str, Any]:
    agent = [
        item
        for item in items
        if item.get("config") == "agent" and item.get("category") == "lookup"
    ]
    no_tools = [
        item
        for item in items
        if item.get("config") == "no_tools" and item.get("category") == "lookup"
    ]
    agent_summary = summarize_items(agent, refusal_statuses=refusal_statuses)
    no_tools_summary = summarize_items(no_tools, refusal_statuses=refusal_statuses)
    return {
        "agent_correct": agent_summary["correct"],
        "agent_n_items": agent_summary["n_items"],
        "agent_correctness": agent_summary["correctness"],
        "no_tools_correct": no_tools_summary["correct"],
        "no_tools_n_items": no_tools_summary["n_items"],
        "no_tools_correctness": no_tools_summary["correctness"],
        "delta": agent_summary["correctness"] - no_tools_summary["correctness"],
    }

def _metric_gap(
    dev: Mapping[str, Any],
    test: Mapping[str, Any],
) -> dict[str, float]:
    """Return test-minus-dev gaps for the reported headline metrics."""
    return {
        key: float(test.get(key, 0.0)) - float(dev.get(key, 0.0))
        for key in ("correctness", "claim_coverage", "evidence_support")
    }

def build_summary(repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    """Build the complete summary payload from stored results and metadata."""
    root = Path(repo_root).resolve()
    config = _load_config(root / CONFIG_PATH)
    questions = _load_questions(root / QUESTIONS_PATH)
    test_questions = _load_questions(root / TEST_QUESTIONS_PATH)
    refusal_statuses = _refusal_statuses(config)
    snapshot_raw = _load_json(root / SNAPSHOT_PATH)

    results: dict[str, dict[str, Any]] = {}
    for label, result_file, _description, _scoring, _prompt in REVISION_SPECS:
        results[label] = _load_json(root / result_file)
    c2_result = results["C2"]
    c2_items = list(c2_result.get("items") or [])
    c2_agent_items = [
        item for item in c2_items if item.get("config") == "agent"
    ]
    test_result = _load_json(root / TEST_RESULT_PATH)
    test_items = list(test_result.get("items") or [])
    test_agent_items = [
        item for item in test_items if item.get("config") == "agent"
    ]

    counts = c2_result.get("counts")
    counts = counts if isinstance(counts, Mapping) else {}
    settings = c2_result.get("settings")
    settings = settings if isinstance(settings, Mapping) else {}
    questions_meta = c2_result.get("questions")
    questions_meta = questions_meta if isinstance(questions_meta, Mapping) else {}
    provenance = c2_result.get("provenance")
    provenance = provenance if isinstance(provenance, Mapping) else {}
    disease_slugs = [
        str(entry.get("slug"))
        for entry in (config.get("diseases") or [])
        if isinstance(entry, Mapping) and entry.get("slug")
    ]

    scope = {
        "split": "dev",
        "test_split_sealed": False,
        "test_split_untouched": False,
        "test_split_runs": 1,
        "test_split_first_and_only": True,
        "configurations": list(CONFIGURATIONS),
        "n_questions": len(questions),
        "n_categories": len(CATEGORY_ORDER),
        "n_diseases": len(disease_slugs),
        "repeats": counts.get("repeats"),
        "items_per_configuration": len(c2_agent_items),
        "planned_items": counts.get("planned_items"),
        "completed_items": counts.get("completed_items"),
        "failed_items": counts.get("failed_items"),
        "skipped_items": counts.get("skipped_items"),
        "workers": settings.get("workers"),
        "question_categories": questions_meta.get("categories_selected", {}),
        "diseases_selected": questions_meta.get("diseases_selected", {}),
        "model": {
            "provider": provenance.get("provider"),
            "configured": provenance.get("configured_model"),
            "resolved": provenance.get("model") or provenance.get("model_version"),
            "model_changed": provenance.get("model_changed"),
        },
        "provenance": {
            "git_commit": provenance.get("git_commit"),
            "config_hash": provenance.get("config_hash"),
            "question_set_hash": provenance.get("question_set_hash"),
        },
    }

    revision_entries: dict[str, dict[str, Any]] = {}
    revision_items: dict[str, list[Mapping[str, Any]]] = {}
    for label, result_file, description, scoring_stage, prompt_stage in REVISION_SPECS:
        result = results[label]
        items = list(result.get("items") or [])
        agent_items = [item for item in items if item.get("config") == "agent"]
        revision_items[label] = agent_items
        revision_entries[label] = {
            "label": label,
            "description": description,
            "result_file": result_file,
            "mode": result.get("mode"),
            "scoring_stage": scoring_stage,
            "prompt_stage": prompt_stage,
            "agent": summarize_items(
                agent_items, refusal_statuses=refusal_statuses
            ),
        }

    a_result = results["A"]
    a_items = list(a_result.get("items") or [])
    a_by_config = {
        config_label: summarize_items(
            [
                item
                for item in a_items
                if item.get("config") == config_label
            ],
            refusal_statuses=refusal_statuses,
        )
        for config_label in CONFIGURATIONS
    }
    a_no_tools_by_category = {
        category: summarize_items(
            [
                item
                for item in a_items
                if item.get("config") == "no_tools"
                and item.get("category") == category
            ],
            refusal_statuses=refusal_statuses,
        )
        for category in CATEGORY_ORDER
    }
    first_measurement = {
        "revision": "A",
        "result_file": "results/eval_dev_baseline.json",
        "agent": a_by_config["agent"],
        "no_tools": a_by_config["no_tools"],
        "unhelpful_prompt": a_by_config["unhelpful_prompt"],
        "no_tools_correct": a_by_config["no_tools"]["correct"],
        "no_tools_correct_answers": a_by_config["no_tools"]["correct_answers"],
        "no_tools_correct_refusals": a_by_config["no_tools"]["correct_refusals"],
        "no_tools_correct_by_category": a_no_tools_by_category,
    }

    headline_configurations = {
        config_label: summarize_items(
            [
                item
                for item in c2_items
                if item.get("config") == config_label
            ],
            refusal_statuses=refusal_statuses,
        )
        for config_label in CONFIGURATIONS
    }
    headline_categories: dict[str, dict[str, Any]] = {}
    for category in CATEGORY_ORDER:
        category_items = [
            item for item in c2_items if item.get("category") == category
        ]
        agent_category_items = [
            item for item in category_items if item.get("config") == "agent"
        ]
        headline_categories[category] = {
            "n_items": len(agent_category_items),
            "n_questions": len(
                {
                    item.get("question_id")
                    for item in agent_category_items
                    if item.get("question_id") is not None
                }
            ),
            "configurations": {
                config_label: summarize_items(
                    [
                        item
                        for item in category_items
                        if item.get("config") == config_label
                    ],
                    refusal_statuses=refusal_statuses,
                )
                for config_label in CONFIGURATIONS
            },
        }
    agent_by_disease = {
        slug: summarize_items(
            [item for item in c2_agent_items if item.get("disease") == slug],
            refusal_statuses=refusal_statuses,
        )
        for slug in disease_slugs
    }
    agent_by_well_studied = {
        "true": summarize_items(
            [
                item
                for item in c2_agent_items
                if item.get("well_studied") is True
            ],
            refusal_statuses=refusal_statuses,
        ),
        "false": summarize_items(
            [
                item
                for item in c2_agent_items
                if item.get("well_studied") is False
            ],
            refusal_statuses=refusal_statuses,
        ),
    }
    weakest_agent_category = min(
        CATEGORY_ORDER,
        key=lambda category: headline_categories[category]["configurations"][
            "agent"
        ]["correctness"],
    )
    headline = {
        "revision": "C2",
        "result_file": "results/eval_dev_c2.json",
        "by_configuration": headline_configurations,
        "categories": headline_categories,
        "agent_correctness_by_support": correctness_by_support(c2_agent_items),
        "agent_by_disease": agent_by_disease,
        "agent_by_well_studied": agent_by_well_studied,
        "agent_repeat_spread": repeat_spread(c2_agent_items),
        "lookup_agent_vs_no_tools": _lookup_comparison(
            c2_items, refusal_statuses=refusal_statuses
        ),
        "usage": usage_summary(c2_result, result_file="results/eval_dev_c2.json"),
        "remaining_wrong_status": _remaining_wrong_status(c2_agent_items),
        "weakest_agent_category": weakest_agent_category,
    }

    test_counts_raw = test_result.get("counts")
    test_counts = (
        test_counts_raw if isinstance(test_counts_raw, Mapping) else {}
    )
    test_settings_raw = test_result.get("settings")
    test_settings = (
        test_settings_raw if isinstance(test_settings_raw, Mapping) else {}
    )
    test_questions_meta_raw = test_result.get("questions")
    test_questions_meta = (
        test_questions_meta_raw
        if isinstance(test_questions_meta_raw, Mapping)
        else {}
    )
    test_provenance_raw = test_result.get("provenance")
    test_provenance = (
        test_provenance_raw
        if isinstance(test_provenance_raw, Mapping)
        else {}
    )
    test_scope = {
        "split": "test",
        "first_and_only_run": True,
        "configurations": list(CONFIGURATIONS),
        "n_questions": len(test_questions),
        "n_categories": len(CATEGORY_ORDER),
        "n_diseases": len(disease_slugs),
        "repeats": test_counts.get("repeats"),
        "items_per_configuration": len(test_agent_items),
        "planned_items": test_counts.get("planned_items"),
        "completed_items": test_counts.get("completed_items"),
        "failed_items": test_counts.get("failed_items"),
        "skipped_items": test_counts.get("skipped_items"),
        "workers": test_settings.get("workers"),
        "question_categories": test_questions_meta.get(
            "categories_selected", {}
        ),
        "diseases_selected": test_questions_meta.get("diseases_selected", {}),
        "model": {
            "provider": test_provenance.get("provider"),
            "configured": test_provenance.get("configured_model"),
            "resolved": (
                test_provenance.get("model")
                or test_provenance.get("model_version")
            ),
            "model_changed": test_provenance.get("model_changed"),
        },
        "provenance": {
            "git_commit": test_provenance.get("git_commit"),
            "config_hash": test_provenance.get("config_hash"),
            "question_set_hash": test_provenance.get("question_set_hash"),
        },
    }
    test_configurations = {
        config_label: summarize_items(
            [
                item
                for item in test_items
                if item.get("config") == config_label
            ],
            refusal_statuses=refusal_statuses,
        )
        for config_label in CONFIGURATIONS
    }
    test_categories: dict[str, dict[str, Any]] = {}
    for category in CATEGORY_ORDER:
        test_category_items = [
            item for item in test_items if item.get("category") == category
        ]
        test_agent_category_items = [
            item
            for item in test_category_items
            if item.get("config") == "agent"
        ]
        test_categories[category] = {
            "n_items": len(test_agent_category_items),
            "n_questions": len(
                {
                    item.get("question_id")
                    for item in test_agent_category_items
                    if item.get("question_id") is not None
                }
            ),
            "configurations": {
                config_label: summarize_items(
                    [
                        item
                        for item in test_category_items
                        if item.get("config") == config_label
                    ],
                    refusal_statuses=refusal_statuses,
                )
                for config_label in CONFIGURATIONS
            },
        }
    test_agent_by_disease = {
        slug: summarize_items(
            [
                item
                for item in test_agent_items
                if item.get("disease") == slug
            ],
            refusal_statuses=refusal_statuses,
        )
        for slug in disease_slugs
    }
    test_agent_by_well_studied = {
        "true": summarize_items(
            [
                item
                for item in test_agent_items
                if item.get("well_studied") is True
            ],
            refusal_statuses=refusal_statuses,
        ),
        "false": summarize_items(
            [
                item
                for item in test_agent_items
                if item.get("well_studied") is False
            ],
            refusal_statuses=refusal_statuses,
        ),
    }
    test_section = {
        "result_file": TEST_RESULT_PATH,
        "first_and_only_run": True,
        "scope": test_scope,
        "by_configuration": test_configurations,
        "categories": test_categories,
        "agent_correctness_by_support": correctness_by_support(
            test_agent_items
        ),
        "agent_by_disease": test_agent_by_disease,
        "agent_by_well_studied": test_agent_by_well_studied,
        "agent_repeat_spread": repeat_spread(test_agent_items),
        "lookup_agent_vs_no_tools": _lookup_comparison(
            test_items, refusal_statuses=refusal_statuses
        ),
        "usage": usage_summary(
            test_result, result_file=TEST_RESULT_PATH
        ),
        "remaining_wrong_status": _remaining_wrong_status(test_agent_items),
    }
    dev_test_gap = {
        "definition": "test minus dev; positive means the test score is higher",
        "search_status": "not_run",
        "search_configurations_evaluated": 0,
        "search_note": (
            "The design-evaluate-improve loop was not run; no improved "
            "configuration exists."
        ),
        "by_configuration": {
            config_label: _metric_gap(
                headline_configurations[config_label],
                test_configurations[config_label],
            )
            for config_label in CONFIGURATIONS
        },
        "by_category": {
            category: _metric_gap(
                headline_categories[category]["configurations"]["agent"],
                test_categories[category]["configurations"]["agent"],
            )
            for category in CATEGORY_ORDER
        },
        "agent": _metric_gap(
            headline_configurations["agent"],
            test_configurations["agent"],
        ),
    }

    current_dev_result = _load_json(root / CURRENT_DEV_RESULT_PATH)
    current_dev_items = list(current_dev_result.get("items") or [])
    current_dev_agent_items = [
        item
        for item in current_dev_items
        if item.get("config") == "agent"
    ]
    current_dev_counts_raw = current_dev_result.get("counts")
    current_dev_counts = (
        current_dev_counts_raw
        if isinstance(current_dev_counts_raw, Mapping)
        else {}
    )
    current_dev_settings_raw = current_dev_result.get("settings")
    current_dev_settings = (
        current_dev_settings_raw
        if isinstance(current_dev_settings_raw, Mapping)
        else {}
    )
    current_dev_provenance_raw = current_dev_result.get("provenance")
    current_dev_provenance = (
        current_dev_provenance_raw
        if isinstance(current_dev_provenance_raw, Mapping)
        else {}
    )
    current_dev_configurations = {
        config_label: summarize_items(
            [
                item
                for item in current_dev_items
                if item.get("config") == config_label
            ],
            refusal_statuses=refusal_statuses,
        )
        for config_label in CONFIGURATIONS
    }
    current_dev_scope = {
        "split": "dev",
        "n_questions": len(questions),
        "n_categories": len(CATEGORY_ORDER),
        "n_diseases": len(disease_slugs),
        "repeats": current_dev_counts.get("repeats"),
        "items_per_configuration": len(current_dev_agent_items),
        "planned_items": current_dev_counts.get("planned_items"),
        "completed_items": current_dev_counts.get("completed_items"),
        "failed_items": current_dev_counts.get("failed_items"),
        "skipped_items": current_dev_counts.get("skipped_items"),
        "workers": current_dev_settings.get("workers"),
        "cache_dir": current_dev_settings.get("cache_dir"),
        "model": {
            "provider": current_dev_provenance.get("provider"),
            "configured": current_dev_provenance.get("configured_model"),
            "resolved": (
                current_dev_provenance.get("model")
                or current_dev_provenance.get("model_version")
            ),
            "model_changed": current_dev_provenance.get("model_changed"),
        },
        "provenance": {
            "git_commit": current_dev_provenance.get("git_commit"),
            "config_hash": current_dev_provenance.get("config_hash"),
            "question_set_hash": current_dev_provenance.get("question_set_hash"),
        },
    }
    current_dev_section = {
        "result_file": CURRENT_DEV_RESULT_PATH,
        "scope": current_dev_scope,
        "by_configuration": current_dev_configurations,
        "agent_correctness_by_support": correctness_by_support(
            current_dev_agent_items
        ),
        "usage": usage_summary(
            current_dev_result, result_file=CURRENT_DEV_RESULT_PATH
        ),
    }
    earlier_dev_agent = headline_configurations["agent"]
    current_dev_agent = current_dev_configurations["agent"]
    current_test_agent = test_configurations["agent"]
    model_comparison = {
        "definition": "Agent metrics for the earlier and current resolved models.",
        "earlier_dev": {
            "result_file": "results/eval_dev_c2.json",
            "model": scope["model"]["resolved"],
            "agent": earlier_dev_agent,
            "by_configuration": headline_configurations,
        },
        "current_dev": {
            "result_file": CURRENT_DEV_RESULT_PATH,
            "model": current_dev_scope["model"]["resolved"],
            "agent": current_dev_agent,
            "by_configuration": current_dev_configurations,
        },
        "current_test": {
            "result_file": TEST_RESULT_PATH,
            "model": test_scope["model"]["resolved"],
            "agent": current_test_agent,
            "by_configuration": test_configurations,
        },
        "decomposition": {
            "original_test_minus_earlier_dev": _metric_gap(
                earlier_dev_agent,
                current_test_agent,
            ),
            "model_version_current_dev_minus_earlier_dev": _metric_gap(
                earlier_dev_agent,
                current_dev_agent,
            ),
            "split_current_test_minus_current_dev": _metric_gap(
                current_dev_agent,
                current_test_agent,
            ),
        },
    }
    leakage_revisions: dict[str, dict[str, Any]] = {}
    for label in ("A", "B", "B2", "C", "C2"):
        agent_items = revision_items[label]
        excluded = [
            item
            for item in agent_items
            if item.get("question_id") not in EXCLUDED_QUESTION_IDS
        ]
        leakage_revisions[label] = summarize_items(
            excluded, refusal_statuses=refusal_statuses
        )
    leakage_excluded = {
        "excluded_question_ids": list(EXCLUDED_QUESTION_IDS),
        "excluded_questions": len(EXCLUDED_QUESTION_IDS),
        "excluded_items_per_configuration": (
            len(EXCLUDED_QUESTION_IDS) * int(scope.get("repeats") or 1)
        ),
        "remaining_questions": len(questions) - len(EXCLUDED_QUESTION_IDS),
        "remaining_items_per_configuration": (
            len(c2_agent_items)
            - len(EXCLUDED_QUESTION_IDS) * int(scope.get("repeats") or 1)
        ),
        "revisions": leakage_revisions,
    }

    return {
        "schema_version": 1,
        "generated_by": "scripts/build_summary.py",
        "scope": scope,
        "snapshot": _snapshot_summary(snapshot_raw),
        "revision_sequence": {
            "order": ["A", "B", "B2", "C", "C2"],
            "revisions": revision_entries,
        },
        "first_measurement": first_measurement,
        "headline": headline,
        "dev_test_gap": dev_test_gap,
        "test": test_section,
        "current_dev": current_dev_section,
        "model_comparison": model_comparison,
        "hand_checks": HAND_CHECKS,
        "leakage_excluded": leakage_excluded,
        "service": SERVICE_DETAILS,
    }


def serialize_summary(summary: Mapping[str, Any]) -> str:
    return json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Summary JSON path (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if the committed summary differs from a fresh build.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = (Path.cwd() / output_path).resolve()
        if not output_path.exists() and not args.output.startswith("."):
            output_path = (REPO_ROOT / args.output).resolve()
    try:
        summary = build_summary()
        rendered = serialize_summary(summary)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.check:
        try:
            committed = output_path.read_text(encoding="utf-8")
        except OSError:
            committed = ""
        if committed != rendered:
            print(
                f"summary is out of date: {output_path}; run scripts/build_summary.py",
                file=sys.stderr,
            )
            return 1
        print(f"summary matches {output_path}")
        return 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
