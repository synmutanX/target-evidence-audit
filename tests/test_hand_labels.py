"""Hand-label agreement checks for the declared scoring rules."""

from __future__ import annotations

import json
from pathlib import Path

from evals.scoring import load_scoring_config, score_answer

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "scorer_hand_labels.json"
RIGHT_CONTENT_OUTCOMES = {"correct", "wrong_status_right_content"}


def _load_items() -> list[dict]:
    with FIXTURE_PATH.open(encoding="utf-8") as handle:
        items = json.load(handle)
    assert isinstance(items, list)
    return items


def _score_all(items: list[dict]) -> list[tuple[dict, dict]]:
    config = load_scoring_config()
    return [(item, score_answer(item["question"], item["answer"], config)) for item in items]


def test_hand_label_fixture_shape() -> None:
    items = _load_items()
    assert len(items) == 20
    assert len({item["id"] for item in items}) == 20
    assert sum(1 for item in items if item["human_correct"]) == 19
    assert [
        item["id"] for item in items if not item["human_correct"]
    ] == ["type-2-diabetes:multi-hop:genetic_association:NDUFS4"]


def test_fixed_scorer_exact_and_content_agreement_on_hand_labels() -> None:
    items = _load_items()
    scored = _score_all(items)

    exact_agreement = 0
    human_correct_right_content = 0
    exact_mismatches = []
    content_mismatches = []
    false_positive_right_content = []
    for item, result in scored:
        human_correct = bool(item["human_correct"])
        outcome = result["outcome"]
        right_content = outcome in RIGHT_CONTENT_OUTCOMES
        exact_match = (outcome == "correct") == human_correct
        content_match = right_content == human_correct
        if exact_match:
            exact_agreement += 1
        else:
            exact_mismatches.append(
                {
                    "id": item["id"],
                    "human_correct": human_correct,
                    "outcome": outcome,
                    "reason": result["reason"],
                }
            )
        if human_correct and right_content:
            human_correct_right_content += 1
        if not human_correct and right_content:
            false_positive_right_content.append(item["id"])
        if not content_match:
            content_mismatches.append(
                {
                    "id": item["id"],
                    "human_correct": human_correct,
                    "outcome": outcome,
                    "reason": result["reason"],
                }
            )

    # All 19 human-correct items are right-content; NDUFS4 stays wrong.
    assert human_correct_right_content == 19, content_mismatches
    assert content_mismatches == []
    assert false_positive_right_content == []
    assert exact_agreement == 14, exact_mismatches
    assert len(exact_mismatches) == 6


def test_per_subject_comparison_values_are_checked_against_snapshot() -> None:
    items = {item["id"]: item for item in _load_items()}
    item = items[
        "rheumatoid-arthritis:comparison:literature:CD80,PTPN22,SPRED2"
    ]
    answer = json.loads(json.dumps(item["answer"]))
    for claim in answer["claims"]:
        if claim["subject"] == "CD80" and isinstance(claim["object"], float):
            claim["object"] = 0.5
    result = score_answer(item["question"], answer)
    assert result["outcome"] == "wrong"
