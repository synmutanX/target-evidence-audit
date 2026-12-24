"""Tests for the local feedback summary script."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.summarise_feedback import main, summarise_feedback


def _write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _record(
    *,
    run_id: str,
    question: str,
    question_category: str | None,
    claim_type: str,
    event: str,
    rating: str | None = None,
    claim_index: int = 0,
) -> str:
    return json.dumps(
        {
            "run_id": run_id,
            "question": question,
            "question_category": question_category,
            "claim_index": claim_index,
            "claim_type": claim_type,
            "event": event,
            "rating": rating,
            "timestamp": "2026-01-01T00:00:00Z",
        }
    )


def _mixed_lines() -> list[str]:
    return [
        _record(
            run_id="run-1",
            question="SENTINEL QUESTION ONE",
            question_category="lookup",
            claim_type="association_score",
            event="claim_expanded",
        ),
        _record(
            run_id="run-1",
            question="SENTINEL QUESTION ONE",
            question_category="lookup",
            claim_type="association_score",
            event="claim_rating",
            rating="useful",
        ),
        _record(
            run_id="run-1",
            question="SENTINEL QUESTION ONE",
            question_category="lookup",
            claim_type="tractability",
            event="claim_rating",
            rating="not_useful",
            claim_index=1,
        ),
        _record(
            run_id="run-2",
            question="SENTINEL QUESTION TWO",
            question_category="multi_hop",
            claim_type="association_score",
            event="claim_expanded",
        ),
        _record(
            run_id="run-2",
            question="SENTINEL QUESTION TWO",
            question_category="multi_hop",
            claim_type="association_score",
            event="claim_rating",
            rating="not_useful",
        ),
        _record(
            run_id="run-3",
            question="SENTINEL QUESTION THREE",
            question_category="multi_hop",
            claim_type="safety_liability_count",
            event="claim_expanded",
        ),
    ]


def _mixed_summary() -> dict[str, Any]:
    return {
        "total_events": 6,
        "malformed_lines": 0,
        "events": {"claim_expanded": 3, "claim_rating": 3},
        "ratings": {"useful": 1, "not_useful": 2},
        "by_claim_type": {
            "association_score": {"expanded": 2, "useful": 1, "not_useful": 1},
            "safety_liability_count": {"expanded": 1, "useful": 0, "not_useful": 0},
            "tractability": {"expanded": 0, "useful": 0, "not_useful": 1},
        },
        "by_question_category": {
            "lookup": {"expanded": 1, "useful": 1, "not_useful": 1},
            "multi_hop": {"expanded": 2, "useful": 0, "not_useful": 1},
        },
    }


def test_missing_log_returns_zero_counts(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.jsonl"
    summary = summarise_feedback(missing)
    assert summary == {
        "total_events": 0,
        "malformed_lines": 0,
        "events": {"claim_expanded": 0, "claim_rating": 0},
        "ratings": {"useful": 0, "not_useful": 0},
        "by_claim_type": {},
        "by_question_category": {},
    }
    assert main(["--log", str(missing)]) == 0


def test_mixed_events_counts_by_claim_type_and_category(tmp_path: Path) -> None:
    log_path = tmp_path / "feedback.jsonl"
    _write_lines(log_path, _mixed_lines())

    summary = summarise_feedback(log_path)

    assert summary == _mixed_summary()
    assert summary["events"]["claim_expanded"] == 3
    assert summary["events"]["claim_rating"] == 3
    assert summary["ratings"]["useful"] == 1
    assert summary["ratings"]["not_useful"] == 2
    serialized = json.dumps(summary, sort_keys=True)
    assert "SENTINEL QUESTION" not in serialized
    assert "run-1" not in serialized
    assert "question" not in summary


def test_cli_prints_parseable_json(tmp_path: Path, capsys: Any) -> None:
    log_path = tmp_path / "feedback.jsonl"
    _write_lines(log_path, _mixed_lines())

    assert main(["--log", str(log_path)]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out) == _mixed_summary()

    assert main(["--log", str(log_path), "--pretty"]) == 0
    pretty_captured = capsys.readouterr()
    assert pretty_captured.err == ""
    assert "\n  " in pretty_captured.out
    assert json.loads(pretty_captured.out) == _mixed_summary()


def test_malformed_and_blank_lines_are_skipped_safely(tmp_path: Path, capsys: Any) -> None:
    log_path = tmp_path / "feedback.jsonl"
    _write_lines(
        log_path,
        [
            "",
            "   ",
            "{not json",
            '["a", "json", "array"]',
            '{"event": "unknown_event", "claim_type": "x", "question_category": "y"}',
            (
                '{"event": "claim_rating", "rating": "maybe", '
                '"claim_type": "x", "question_category": "y"}'
            ),
            '{"event": "claim_rating", "claim_type": "x", "question_category": "y"}',
            _record(
                run_id="r",
                question="SENTINEL MALFORMED LINE",
                question_category="lookup",
                claim_type="association_score",
                event="claim_rating",
                rating="useful",
            ),
            _record(
                run_id="r",
                question="SENTINEL NULL CATEGORY",
                question_category=None,
                claim_type="tractability",
                event="claim_expanded",
            ),
        ],
    )

    summary = summarise_feedback(log_path)
    assert summary == {
        "total_events": 2,
        "malformed_lines": 5,
        "events": {"claim_expanded": 1, "claim_rating": 1},
        "ratings": {"useful": 1, "not_useful": 0},
        "by_claim_type": {
            "association_score": {"expanded": 0, "useful": 1, "not_useful": 0},
            "tractability": {"expanded": 1, "useful": 0, "not_useful": 0},
        },
        "by_question_category": {
            "lookup": {"expanded": 0, "useful": 1, "not_useful": 0},
            "unknown": {"expanded": 1, "useful": 0, "not_useful": 0},
        },
    }
    serialized = json.dumps(summary, sort_keys=True)
    assert "SENTINEL MALFORMED LINE" not in serialized
    assert "SENTINEL NULL CATEGORY" not in serialized

    assert main(["--log", str(log_path)]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == summary
    assert "SENTINEL" not in captured.out
