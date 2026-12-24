#!/usr/bin/env python3
"""Summarise the local feedback JSONL log as deterministic counts.

Only claim types, question categories, event names and ratings are aggregated.
Question text, run ids and any other record fields are never included in the
summary output. Blank and malformed lines are skipped and counted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = "results/feedback.jsonl"
VALID_EVENTS = ("claim_expanded", "claim_rating")
VALID_RATINGS = ("useful", "not_useful")
UNKNOWN_LABEL = "unknown"


def _zero_bucket() -> dict[str, int]:
    return {"expanded": 0, "useful": 0, "not_useful": 0}


def _empty_summary() -> dict[str, Any]:
    return {
        "total_events": 0,
        "malformed_lines": 0,
        "events": {"claim_expanded": 0, "claim_rating": 0},
        "ratings": {"useful": 0, "not_useful": 0},
        "by_claim_type": {},
        "by_question_category": {},
    }


def _resolve_log_path(log_path: str | Path) -> Path:
    path = Path(log_path)
    if path.is_absolute():
        return path
    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (REPO_ROOT / path).resolve()


def _label(value: Any) -> str:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped
    return UNKNOWN_LABEL


def _bucket(summary: dict[str, Any], group: str, label: str) -> dict[str, int]:
    buckets = summary[group]
    bucket = buckets.get(label)
    if bucket is None:
        bucket = _zero_bucket()
        buckets[label] = bucket
    return bucket


def summarise_feedback(log_path: str | Path = DEFAULT_LOG) -> dict[str, Any]:
    """Read a feedback JSONL log and return aggregate counts.

    A missing log file yields zero counts. Malformed lines are ignored and
    counted in ``malformed_lines``; their contents are never echoed.
    """
    path = _resolve_log_path(log_path)
    summary = _empty_summary()
    try:
        handle = path.open("r", encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return summary

    with handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                summary["malformed_lines"] += 1
                continue
            if not isinstance(record, dict):
                summary["malformed_lines"] += 1
                continue

            event = record.get("event")
            if event not in VALID_EVENTS:
                summary["malformed_lines"] += 1
                continue

            rating: str | None = None
            if event == "claim_rating":
                rating_value = record.get("rating")
                if rating_value not in VALID_RATINGS:
                    summary["malformed_lines"] += 1
                    continue
                rating = str(rating_value)

            claim_type = _label(record.get("claim_type"))
            question_category = _label(record.get("question_category"))

            summary["total_events"] += 1
            summary["events"][event] += 1
            type_bucket = _bucket(summary, "by_claim_type", claim_type)
            category_bucket = _bucket(summary, "by_question_category", question_category)
            if event == "claim_expanded":
                type_bucket["expanded"] += 1
                category_bucket["expanded"] += 1
            else:
                assert rating is not None
                summary["ratings"][rating] += 1
                type_bucket[rating] += 1
                category_bucket[rating] += 1

    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarise the local feedback JSONL log into JSON counts."
    )
    parser.add_argument(
        "--log",
        default=DEFAULT_LOG,
        help=f"Feedback JSONL path (default: {DEFAULT_LOG}).",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print the summary JSON with indentation.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = summarise_feedback(args.log)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    indent = 2 if args.pretty else None
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=indent))
    return 0


if __name__ == "__main__":
    sys.exit(main())
