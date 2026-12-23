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
    content_agreement = 0
    exact_mismatches = []
    content_mismatches = []
    for item, result in scored:
        human_correct = bool(item["human_correct"])
        outcome = result["outcome"]
        exact_match = (outcome == "correct") == human_correct
        content_match = (outcome in RIGHT_CONTENT_OUTCOMES) == human_correct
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
        if content_match:
            content_agreement += 1
        else:
            content_mismatches.append(
                {
                    "id": item["id"],
                    "human_correct": human_correct,
                    "outcome": outcome,
                    "reason": result["reason"],
                }
            )

    # The declared rules produce these agreements without hand tuning.
    assert exact_agreement == 9, exact_mismatches
    assert content_agreement == 15, content_mismatches

    assert {entry["id"] for entry in content_mismatches} == {
        "type-2-diabetes:lookup:genetic_association:GIPR",
        "type-2-diabetes:comparison:genetic_association:ARID1B,PLXND1,PTPRQ,ZNF641",
        "rheumatoid-arthritis:comparison:literature:CD80,PTPN22,SPRED2",
        "rheumatoid-arthritis:comparison:clinical:CD80,MS4A1,PTGS1",
        "rheumatoid-arthritis:comparison:literature:CLEC16A,NR3C1,PADI4",
    }
    assert len(exact_mismatches) == 11
