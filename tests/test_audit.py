"""Tests for the evidence audit (evals.audit)."""

from __future__ import annotations

import json

from evals.audit import audit_answer
from evals.scoring import normalize_predicate, normalize_subject, score_answer


def make_claim(**overrides):
    claim = {
        "text": "TARGET_A has a genetic association score of 0.8",
        "type": "association_score",
        "subject": "TARGET_A",
        "predicate": "genetic_association",
        "object": 0.8,
        "evidence_ids": ["rec-1"],
    }
    claim.update(overrides)
    return claim


def make_record(**overrides):
    record = {
        "type": "association_score",
        "subject": "TARGET_A",
        "predicate": "genetic_association",
        "object": 0.8,
    }
    record.update(overrides)
    return record


def make_answer(claims, status="answered"):
    return {"verdict": "test verdict", "status": status, "claims": claims}


def make_trace(*record_id_groups):
    entries = []
    for group in record_id_groups:
        entries.append(
            {
                "tool": "get_association_evidence",
                "arguments": {"target": "TARGET_A"},
                "status": "ok",
                "record_ids": list(group),
                "result_count": len(group),
            }
        )
    return entries


def test_correct_and_supported_claim():
    claim = make_claim()
    question = {
        "expected_status": "answered",
        "expected_answer": {"status": "answered", "claims": [claim]},
    }
    answer = make_answer([claim])

    assert score_answer(question, answer)["outcome"] == "correct"

    audit = audit_answer(answer, make_trace(["rec-1"]), {"rec-1": make_record()})
    assert audit["total_claims"] == 1
    assert audit["checkable_claims"] == 1
    assert audit["uncheckable_claims"] == 0
    assert audit["claim_coverage"] == 1.0
    assert audit["supported_claims"] == 1
    assert audit["unsupported_claims"] == 0
    assert audit["misattributed_claims"] == 0
    assert audit["evidence_support"] == 1.0
    assert audit["details"][0]["status"] == "supported"
    assert audit["details"][0]["matched_record_id"] == "rec-1"


def test_correct_but_unsupported_when_trace_lacks_cited_record():
    claim = make_claim(evidence_ids=["rec-missing"])
    question = {
        "expected_status": "answered",
        "expected_answer": {"status": "answered", "claims": [claim]},
    }
    answer = make_answer([claim])

    assert score_answer(question, answer)["outcome"] == "correct"

    audit = audit_answer(
        answer,
        make_trace(["rec-other"]),
        {"rec-missing": make_record(), "rec-other": make_record(subject="OTHER")},
    )
    assert audit["supported_claims"] == 0
    assert audit["unsupported_claims"] == 1
    assert audit["misattributed_claims"] == 0
    assert audit["evidence_support"] == 0.0
    assert audit["details"][0]["status"] == "unsupported"


def test_misattributed_when_retrieved_record_does_not_bear_claim():
    claim = make_claim(object=0.8)
    answer = make_answer([claim])
    # The record was retrieved, but it reports a different association score.
    wrong_record = make_record(object=0.35)

    audit = audit_answer(answer, make_trace(["rec-1"]), {"rec-1": wrong_record})
    assert audit["supported_claims"] == 0
    assert audit["unsupported_claims"] == 0
    assert audit["misattributed_claims"] == 1
    assert audit["evidence_support"] == 0.0
    assert audit["details"][0]["status"] == "misattributed"
    assert audit["details"][0]["checkable"] is True



def test_partially_misattributed_when_one_retrieved_record_disagrees():
    claim = make_claim(evidence_ids=["rec-good", "rec-bad"])
    audit = audit_answer(
        make_answer([claim]),
        make_trace(["rec-good", "rec-bad"]),
        {"rec-good": make_record(), "rec-bad": make_record(object=0.35)},
    )
    assert audit["supported_claims"] == 0
    assert audit["unsupported_claims"] == 0
    assert audit["misattributed_claims"] == 1
    assert audit["evidence_support"] == 0.0


def test_uncheckable_claim_counts_for_coverage_only():
    supported_claim = make_claim()
    uncheckable_claim = {
        "text": "This target is biologically compelling.",
        "type": "interpretation",
        "subject": "TARGET_A",
        "predicate": "is_compelling",
        "object": True,
        "evidence_ids": ["rec-1"],
    }
    answer = make_answer([supported_claim, uncheckable_claim])

    audit = audit_answer(answer, make_trace(["rec-1"]), {"rec-1": make_record()})
    assert audit["total_claims"] == 2
    assert audit["checkable_claims"] == 1
    assert audit["uncheckable_claims"] == 1
    assert audit["claim_coverage"] == 0.5
    assert audit["supported_claims"] == 1
    assert audit["evidence_support"] == 1.0
    assert audit["details"][1]["checkable"] is False
    assert audit["details"][1]["status"] == "uncheckable"


def test_empty_evidence_ids_and_partially_unretrieved_are_unsupported():
    no_evidence = make_claim(evidence_ids=[])
    partial = make_claim(evidence_ids=["rec-1", "rec-2"])
    answer = make_answer([no_evidence, partial])

    audit = audit_answer(
        answer,
        make_trace(["rec-1"]),
        {"rec-1": make_record(), "rec-2": make_record()},
    )
    assert audit["checkable_claims"] == 2
    assert audit["unsupported_claims"] == 2
    assert audit["supported_claims"] == 0
    assert audit["misattributed_claims"] == 0
    assert audit["evidence_support"] == 0.0
    assert all(detail["status"] == "unsupported" for detail in audit["details"])


def test_wrong_answer_with_supported_claim_still_gets_support_one():
    expected = make_claim(object=0.95)
    answer_claim = make_claim(object=0.8)
    question = {
        "expected_status": "answered",
        "expected_answer": {"status": "answered", "claims": [expected]},
    }
    answer = make_answer([answer_claim])

    assert score_answer(question, answer)["outcome"] == "wrong"

    audit = audit_answer(
        answer, make_trace(["rec-1"]), {"rec-1": make_record(object=0.8)}
    )
    assert audit["supported_claims"] == 1
    assert audit["evidence_support"] == 1.0
    assert audit["claim_coverage"] == 1.0


def test_overclaim_and_hallucination_scored_but_audit_is_independent():
    overclaim_question = {
        "expected_status": "insufficient_evidence",
        "expected_answer": {"status": "insufficient_evidence", "claims": []},
    }
    overclaim_answer = make_answer([make_claim()])
    assert score_answer(overclaim_question, overclaim_answer)["outcome"] == "overclaim"
    overclaim_audit = audit_answer(
        overclaim_answer, make_trace(["rec-1"]), {"rec-1": make_record()}
    )
    assert overclaim_audit["evidence_support"] == 1.0

    hallucination_question = {
        "expected_status": "not_in_snapshot",
        "expected_answer": {"status": "not_in_snapshot", "claims": []},
    }
    hallucination_answer = make_answer([make_claim()])
    assert (
        score_answer(hallucination_question, hallucination_answer)["outcome"]
        == "hallucination"
    )
    hallucination_audit = audit_answer(
        hallucination_answer, make_trace(), {"rec-1": make_record()}
    )
    assert hallucination_audit["unsupported_claims"] == 1
    assert hallucination_audit["evidence_support"] == 0.0


def test_trace_as_jsonl_file(tmp_path):
    claim = make_claim()
    answer = make_answer([claim])
    trace_path = tmp_path / "trace.jsonl"
    lines = [
        json.dumps(make_trace(["rec-other"])[0]),
        "",
        json.dumps(make_trace(["rec-1"])[0]),
    ]
    trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    audit = audit_answer(answer, trace_path, {"rec-1": make_record()})
    assert audit["supported_claims"] == 1
    assert audit["unsupported_claims"] == 0
    assert audit["evidence_support"] == 1.0

    as_list = audit_answer(answer, make_trace(["rec-other"], ["rec-1"]), {"rec-1": make_record()})
    assert as_list["evidence_support"] == audit["evidence_support"]


def test_retrieved_id_missing_from_record_index_is_misattributed():
    answer = make_answer([make_claim()])
    audit = audit_answer(answer, make_trace(["rec-1"]), {})
    assert audit["misattributed_claims"] == 1
    assert audit["evidence_support"] == 0.0


def test_normalized_matching_and_tolerance():
    association = make_claim(
        subject="target_a",
        predicate=" Genetic_Association ",
        object=0.839,
        tolerance=0.001,
    )
    ranking = make_claim(
        type="ranking",
        subject=" TargetS ",
        predicate="genetic_association",
        object=["alpha", "beta"],
        evidence_ids=["rec-rank"],
    )
    answer = make_answer([association, ranking])
    records = {
        "rec-1": make_record(
            subject="TARGET_A",
            predicate="genetic_association",
            object=0.8392,
            tolerance=0.001,
        ),
        "rec-rank": make_record(
            type="ranking",
            subject="targets",
            predicate="genetic_association",
            object=["ALPHA", "BETA"],
        ),
    }

    audit = audit_answer(answer, make_trace(["rec-1", "rec-rank"]), records)
    assert audit["supported_claims"] == 2
    assert audit["evidence_support"] == 1.0


def test_zero_denominators():
    empty = audit_answer(make_answer([]), make_trace(), {})
    assert empty["total_claims"] == 0
    assert empty["checkable_claims"] == 0
    assert empty["claim_coverage"] == 0.0
    assert empty["evidence_support"] == 0.0

    only_uncheckable = audit_answer(
        make_answer([{"type": "interpretation", "evidence_ids": []}]),
        make_trace(),
        {},
    )
    assert only_uncheckable["total_claims"] == 1
    assert only_uncheckable["checkable_claims"] == 0
    assert only_uncheckable["uncheckable_claims"] == 1
    assert only_uncheckable["claim_coverage"] == 0.0
    assert only_uncheckable["evidence_support"] == 0.0


def test_one_to_many_candidate_records_match_when_any_bears_claim():
    claim = make_claim(object=0.8)
    candidates = [
        make_record(object=0.35),
        make_record(predicate="literature", object=0.8),
        make_record(),
    ]
    audit = audit_answer(
        make_answer([claim]),
        make_trace(["rec-1"]),
        {"rec-1": candidates},
    )
    assert audit["supported_claims"] == 1
    assert audit["misattributed_claims"] == 0
    assert audit["evidence_support"] == 1.0
    assert audit["details"][0]["status"] == "supported"
    assert audit["details"][0]["matched_record_id"] == "rec-1"

    no_match = [make_record(object=0.35), make_record(subject="OTHER")]
    misattributed = audit_answer(
        make_answer([claim]),
        make_trace(["rec-1"]),
        {"rec-1": no_match},
    )
    assert misattributed["supported_claims"] == 0
    assert misattributed["misattributed_claims"] == 1
    assert misattributed["evidence_support"] == 0.0
    assert misattributed["details"][0]["status"] == "misattributed"


def test_predicate_normalizer_matches_aliased_predicates():
    claim = make_claim(predicate="datatype_score.clinical", object=0.8)
    answer = make_answer([claim])
    record = make_record(predicate="clinical", object=0.8)

    without_normalizer = audit_answer(
        answer, make_trace(["rec-1"]), {"rec-1": record}
    )
    assert without_normalizer["misattributed_claims"] == 1
    assert without_normalizer["supported_claims"] == 0

    with_normalizer = audit_answer(
        answer,
        make_trace(["rec-1"]),
        {"rec-1": record},
        predicate_normalizer=lambda predicate: normalize_predicate(predicate),
    )
    assert with_normalizer["supported_claims"] == 1
    assert with_normalizer["misattributed_claims"] == 0
    assert with_normalizer["evidence_support"] == 1.0
    assert with_normalizer["details"][0]["status"] == "supported"


def test_predicate_normalizer_handles_candidate_record_lists():
    claim = make_claim(
        predicate="literature association score in rheumatoid arthritis",
        object=0.8,
    )
    answer = make_answer([claim])
    records = [
        make_record(predicate="clinical", object=0.8),
        make_record(predicate="literature", object=0.8),
    ]

    audit = audit_answer(
        answer,
        make_trace(["rec-1"]),
        {"rec-1": records},
        predicate_normalizer=lambda predicate: normalize_predicate(predicate),
    )
    assert audit["supported_claims"] == 1
    assert audit["misattributed_claims"] == 0


def test_subject_normalizer_matches_question_qualified_subject():
    question = {
        "disease": "type-2-diabetes",
        "disease_name": "type 2 diabetes mellitus",
        "question": "What is the score for TARGET_A in type 2 diabetes mellitus?",
    }
    claim = make_claim(
        subject="TARGET_A in type 2 diabetes mellitus",
        object=0.8,
    )
    answer = make_answer([claim])
    record = make_record(subject="TARGET_A", object=0.8)

    without_normalizer = audit_answer(
        answer, make_trace(["rec-1"]), {"rec-1": record}
    )
    assert without_normalizer["misattributed_claims"] == 1

    with_normalizer = audit_answer(
        answer,
        make_trace(["rec-1"]),
        {"rec-1": record},
        subject_normalizer=lambda subject: normalize_subject(
            subject, question=question
        ),
    )
    assert with_normalizer["supported_claims"] == 1
    assert with_normalizer["misattributed_claims"] == 0
    assert with_normalizer["details"][0]["status"] == "supported"
