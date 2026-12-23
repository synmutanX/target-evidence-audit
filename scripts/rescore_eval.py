#!/usr/bin/env python3
"""Rescore a stored evaluation result with the declared scoring rules.

Only stored answers, stored trace paths, the question set and the config are
read. No model, tool or network call is made. The output preserves the
original provenance and records rescore metadata separately.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from evals.provenance import sha256_json
from evals.scoring import load_scoring_config
from evals.snapshot_records import build_question_record_index
from mcp_server.store import SnapshotStore
from scripts.run_eval import (
    REPO_ROOT,
    SNAPSHOT_DIR,
    _repo_path,
    _resolve_input_path,
    _resolve_output_path,
    build_analysis,
    build_scoring_fields,
    load_questions,
)

DEFAULT_INPUT = "results/eval_dev_baseline.json"
DEFAULT_QUESTIONS = "evals/questions_dev.jsonl"
DEFAULT_CONFIG = "configs/default.yaml"
DEFAULT_OUTPUT = "results/eval_dev_baseline_rescored.json"


def _load_config(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, Mapping):
        return dict(config)
    path = Path(config)
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise ValueError(f"config at {path} must be a YAML mapping")
    return dict(loaded)


def _question_map(questions: Any) -> dict[str, Mapping[str, Any]]:
    if isinstance(questions, Mapping):
        return {
            str(key): value
            for key, value in questions.items()
            if isinstance(value, Mapping)
        }
    if isinstance(questions, (str, Path)):
        loaded = load_questions(questions)
    else:
        loaded = list(questions)
    result: dict[str, Mapping[str, Any]] = {}
    for question in loaded:
        if isinstance(question, Mapping) and question.get("id") is not None:
            result[str(question["id"])] = question
    return result


def _fallback_question(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": item.get("question_id"),
        "category": item.get("category"),
        "disease": item.get("disease"),
        "well_studied": item.get("well_studied"),
    }


def _resolve_trace_arg(
    trace_path: Any, *, source_dir: Path | None = None
) -> Any:
    if not isinstance(trace_path, (str, Path)):
        return []
    raw = Path(trace_path)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(Path.cwd() / raw)
        candidates.append(REPO_ROOT / raw)
        if source_dir is not None:
            candidates.append(source_dir / raw)
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return []


def rescore_result(
    result: Mapping[str, Any],
    *,
    questions: Any,
    config: Any = None,
    scoring_config: Any = None,
    source_result: str | Path | None = None,
    questions_path: str | Path | None = None,
    config_path: str | Path | None = None,
    record_indexes: Mapping[str, Mapping[str, Any]] | None = None,
    snapshot_store: Any | None = None,
) -> dict[str, Any]:
    """Rescore a stored result payload in memory and return the new payload."""
    if not isinstance(result, Mapping):
        raise ValueError("stored result must be a JSON object")
    raw_items = result.get("items")
    if not isinstance(raw_items, list):
        raise ValueError("stored result must contain an items list")

    config_dict = _load_config(config)
    raw_scoring = (
        scoring_config if scoring_config is not None else config_dict.get("scoring")
    )
    effective_scoring_config = (
        load_scoring_config(raw_scoring)
        if raw_scoring is not None
        else load_scoring_config()
    )
    question_meta = _question_map(questions)
    source_dir = (
        Path(source_result).parent
        if isinstance(source_result, (str, Path))
        else None
    )
    store = snapshot_store
    index_cache: dict[str, Mapping[str, Any]] = {}
    items: list[dict[str, Any]] = []
    for raw_item in raw_items:
        if not isinstance(raw_item, Mapping):
            raise ValueError("each stored result item must be a JSON object")
        item = dict(raw_item)
        question_id = item.get("question_id")
        question_key = str(question_id) if question_id is not None else None
        question = (
            question_meta.get(question_key) if question_key is not None else None
        )
        if question is None:
            question = _fallback_question(item)
        answer = item.get("answer")
        status = item.get("status")
        has_answer = isinstance(answer, Mapping) and status in (None, "completed")
        trace_arg = _resolve_trace_arg(item.get("trace_path"), source_dir=source_dir)
        if has_answer:
            record_index: Mapping[str, Any] = {}
            if (
                record_indexes is not None
                and question_key is not None
                and isinstance(record_indexes.get(question_key), Mapping)
            ):
                record_index = record_indexes[question_key]
            elif question_key is not None and question_key in index_cache:
                record_index = index_cache[question_key]
            else:
                if store is None:
                    store = SnapshotStore(SNAPSHOT_DIR)
                record_index = build_question_record_index(question, store)
                if question_key is not None:
                    index_cache[question_key] = record_index
            fields = build_scoring_fields(
                question,
                answer,
                trace=trace_arg,
                record_index=record_index,
                scoring_config=effective_scoring_config,
            )
        else:
            fields = build_scoring_fields(
                question,
                {},
                trace=trace_arg,
                record_index={},
                scoring_config=effective_scoring_config,
            )
        item.update(fields)
        items.append(item)

    disease_slugs = [
        str(entry.get("slug"))
        for entry in (config_dict.get("diseases") or [])
        if isinstance(entry, Mapping) and entry.get("slug")
    ]
    budget = result.get("budget")
    analysis = build_analysis(
        items,
        question_meta=question_meta,
        disease_slugs=disease_slugs or None,
        budget_snapshot=budget if isinstance(budget, Mapping) else None,
        scoring_config=effective_scoring_config,
    )

    output = dict(result)
    output["items"] = items
    output["analysis"] = analysis
    output["mode"] = "rescored"
    output["rescore"] = {
        "mode": "rescored",
        "source_result": str(source_result) if source_result is not None else None,
        "source_mode": result.get("mode"),
        "questions_path": (
            str(questions_path) if questions_path is not None else None
        ),
        "config_path": str(config_path) if config_path is not None else None,
        "new_model_calls": 0,
        "new_tool_calls": 0,
        "new_network_calls": 0,
        "scoring_config_hash": sha256_json(effective_scoring_config),
        "scoring_rules": copy.deepcopy(effective_scoring_config),
        "rescored_items": len(items),
    }
    return output


def rescore_file(
    input_path: str | Path,
    *,
    questions_path: str | Path = DEFAULT_QUESTIONS,
    config_path: str | Path = DEFAULT_CONFIG,
    output_path: str | Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    """Load a stored result, rescore it, and write the new result JSON."""
    input_path = Path(input_path)
    questions_path = Path(questions_path)
    config_path = Path(config_path)
    output_path = Path(output_path)

    result = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(result, Mapping):
        raise ValueError("stored result must be a JSON object")
    config_loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config_loaded, Mapping):
        raise ValueError("config must be a YAML mapping")
    questions = load_questions(questions_path)
    rescored = rescore_result(
        result,
        questions=questions,
        config=config_loaded,
        source_result=input_path,
        questions_path=questions_path,
        config_path=config_path,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(rescored, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return rescored


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Rescore a stored evaluation result with the declared scoring rules "
            "without model or tool calls."
        )
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help=f"Stored result JSON (default: {DEFAULT_INPUT}).",
    )
    parser.add_argument(
        "--questions",
        default=DEFAULT_QUESTIONS,
        help=f"Question JSONL (default: {DEFAULT_QUESTIONS}).",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=f"YAML config with scoring rules (default: {DEFAULT_CONFIG}).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Rescored result JSON (default: {DEFAULT_OUTPUT}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    input_path = _resolve_input_path(args.input)
    questions_path = _resolve_input_path(args.questions)
    config_path = _resolve_input_path(args.config)
    if args.output == DEFAULT_OUTPUT:
        output_path = _repo_path(args.output)
    else:
        output_path = _resolve_output_path(args.output)

    try:
        rescored = rescore_file(
            input_path,
            questions_path=questions_path,
            config_path=config_path,
            output_path=output_path,
        )
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    metadata = rescored.get("rescore", {})
    print(
        json.dumps(
            {
                "mode": rescored.get("mode"),
                "input": str(input_path),
                "output": str(output_path),
                "rescored_items": len(rescored.get("items", [])),
                "new_model_calls": metadata.get("new_model_calls", 0),
                "scoring_config_hash": metadata.get("scoring_config_hash"),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
