"""Tests for snapshot-derived audit records (evals.snapshot_records)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evals.audit import audit_answer
from evals.snapshot_records import build_question_record_index
from mcp_server.store import SnapshotStore

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshot"
DEV_QUESTIONS_PATH = REPO_ROOT / "evals" / "questions_dev.jsonl"


def _load_dev_questions() -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    with DEV_QUESTIONS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


@pytest.fixture(scope="module")
def store() -> SnapshotStore:
    return SnapshotStore(SNAPSHOT_DIR)


@pytest.fixture(scope="module")
def dev_questions() -> list[dict[str, Any]]:
    return _load_dev_questions()


def _question(questions: list[dict[str, Any]], **criteria: Any) -> dict[str, Any]:
    for question in questions:
        if all(question.get(key) == value for key, value in criteria.items()):
            return question
    raise AssertionError(f"no dev question matched {criteria}")


def _trace(*record_ids: str) -> list[dict[str, Any]]:
    return [{"tool": "test", "status": "ok", "record_ids": list(record_ids)}]


def test_lookup_question_audits_supported_with_full_coverage(store, dev_questions):
    question = _question(
        dev_questions, id="rheumatoid-arthritis:lookup:clinical:HRH2"
    )
    record_index = build_question_record_index(question, store)
    target_ids = question["target_ids"]

    assert set(record_index) == set(target_ids)
    assert all(isinstance(records, list) for records in record_index.values())
    assert any(
        record["type"] == "association_score"
        and record["predicate"] == "clinical"
        for record in record_index[target_ids[0]]
    )

    audit = audit_answer(
        question["expected_answer"], _trace(*target_ids), record_index
    )
    assert audit["total_claims"] == 1
    assert audit["claim_coverage"] == 1.0
    assert audit["supported_claims"] == 1
    assert audit["evidence_support"] == 1.0
    assert audit["details"][0]["status"] == "supported"


def test_multihop_question_audits_association_and_tractability_supported(
    store, dev_questions
):
    question = _question(
        dev_questions, id="rheumatoid-arthritis:multi-hop:literature:CLNK"
    )
    record_index = build_question_record_index(question, store)
    target_ids = question["target_ids"]

    audit = audit_answer(
        question["expected_answer"], _trace(*target_ids), record_index
    )
    assert audit["claim_coverage"] == 1.0
    assert audit["evidence_support"] == 1.0
    by_type = {detail["type"]: detail for detail in audit["details"]}
    assert by_type["association_score"]["status"] == "supported"
    assert by_type["tractability"]["status"] == "supported"


def test_comparison_ranking_claim_audits_supported(store, dev_questions):
    question = _question(
        dev_questions,
        id="rheumatoid-arthritis:comparison:clinical:CD80,MS4A1,PTGS1",
    )
    record_index = build_question_record_index(question, store)
    claim = question["expected_answer"]["claims"][0]
    evidence_ids = claim["evidence_ids"]

    for evidence_id in evidence_ids:
        ranking_records = [
            record
            for record in record_index[evidence_id]
            if record["type"] == "ranking"
        ]
        assert ranking_records
        assert ranking_records[0]["subject"] == "targets"
        assert ranking_records[0]["predicate"] == claim["predicate"]
        assert ranking_records[0]["object"] == claim["object"]

    audit = audit_answer(
        question["expected_answer"], _trace(*evidence_ids), record_index
    )
    assert audit["claim_coverage"] == 1.0
    assert audit["supported_claims"] == 1
    assert audit["evidence_support"] == 1.0
    assert audit["details"][0]["status"] == "supported"


def test_wrong_score_claim_is_misattributed(store, dev_questions):
    question = _question(
        dev_questions, id="rheumatoid-arthritis:lookup:clinical:HRH2"
    )
    record_index = build_question_record_index(question, store)
    target_ids = question["target_ids"]
    claim = dict(question["expected_answer"]["claims"][0])
    claim["object"] = 0.0 if float(claim["object"]) > 0.01 else 1.0
    answer = {"verdict": "wrong", "status": "answered", "claims": [claim]}

    audit = audit_answer(answer, _trace(*target_ids), record_index)
    assert audit["checkable_claims"] == 1
    assert audit["supported_claims"] == 0
    assert audit["misattributed_claims"] == 1
    assert audit["evidence_support"] == 0.0
    assert audit["details"][0]["status"] == "misattributed"


def test_drug_stage_and_safety_claims_audit_supported(store, dev_questions):
    drug_question = _question(
        dev_questions,
        id="rheumatoid-arthritis:multi-hop:literature:MS4A1",
    )
    drug_index = build_question_record_index(drug_question, store)
    drug_audit = audit_answer(
        drug_question["expected_answer"],
        _trace(*drug_question["target_ids"]),
        drug_index,
    )
    assert drug_audit["evidence_support"] == 1.0

    safety_question = _question(
        dev_questions,
        id="rheumatoid-arthritis:multi-hop:literature:PDE4A",
    )
    safety_index = build_question_record_index(safety_question, store)
    safety_audit = audit_answer(
        safety_question["expected_answer"],
        _trace(*safety_question["target_ids"]),
        safety_index,
    )
    assert safety_audit["evidence_support"] == 1.0


def test_missing_target_and_unknown_disease_are_handled_defensively(store):
    question = {
        "disease": "rheumatoid-arthritis",
        "target_ids": ["ENSG_MISSING"],
        "expected_answer": {
            "claims": [
                {
                    "type": "ranking",
                    "subject": "targets",
                    "predicate": "clinical",
                    "object": ["UNKNOWN"],
                    "evidence_ids": ["ENSG_MISSING"],
                }
            ]
        },
    }
    index = build_question_record_index(question, store)
    assert index == {"ENSG_MISSING": []}

    unknown_disease = {
        "disease": "not-a-disease",
        "target_ids": ["ENSG_MISSING"],
        "expected_answer": {"claims": []},
    }
    assert build_question_record_index(unknown_disease, store) == {
        "ENSG_MISSING": []
    }


def test_association_records_skip_missing_scores(store, dev_questions):
    question = _question(
        dev_questions,
        id="rheumatoid-arthritis:evidence-limits:animal_model:CDKN1A",
    )
    target_id = question["target_ids"][0]
    target = store.diseases["rheumatoid-arthritis"].targets_by_id[target_id]
    records = build_question_record_index(question, store)[target_id]
    association_predicates = {
        record["predicate"]
        for record in records
        if record["type"] == "association_score"
    }
    assert target["approvedSymbol"] == "CDKN1A"
    assert "association_score" in association_predicates
    assert "animal_model" not in association_predicates
