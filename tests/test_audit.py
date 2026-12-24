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


def test_absence_claims_supported_by_exact_field_no_record_trace():
    trace = [
        {
            "tool": "get_association_evidence",
            "arguments": {
                "target": "PPARG",
                "disease": "type 2 diabetes mellitus",
                "evidence_type": "rna_expression",
            },
            "status": "no_record",
            "record_ids": ["ENSG00000132170"],
            "result_count": 1,
        }
    ]
    for claim_object in (None, "no_record", "no_record (null)"):
        claim = make_claim(
            subject="PPARG",
            predicate="datatype_score[rna_expression]",
            object=claim_object,
            evidence_ids=["ENSG00000132170"],
        )
        audit = audit_answer(
            make_answer([claim]),
            trace,
            {},
            predicate_normalizer=lambda predicate: normalize_predicate(predicate),
        )
        assert audit["supported_claims"] == 1
        assert audit["misattributed_claims"] == 0
        assert audit["details"][0]["status"] == "supported"
        assert audit["details"][0]["matched_record_id"] == "ENSG00000132170"


def test_absence_claim_for_wrong_field_is_misattributed():
    claim = make_claim(
        subject="TLR7",
        predicate="somatic_mutation datatype score (rheumatoid arthritis)",
        object=None,
        evidence_ids=["ENSG00000196664"],
    )
    trace = [
        {
            "tool": "get_association_evidence",
            "arguments": {
                "target": "TLR7",
                "disease": "rheumatoid arthritis",
                "evidence_type": "animal_model",
            },
            "status": "no_record",
            "record_ids": ["ENSG00000196664"],
            "result_count": 1,
        }
    ]
    presence_record = make_record(
        subject="TLR7",
        predicate="somatic_mutation",
        object=0.0,
    )
    audit = audit_answer(
        make_answer([claim]),
        trace,
        {"ENSG00000196664": presence_record},
        predicate_normalizer=lambda predicate: normalize_predicate(predicate),
    )
    assert audit["supported_claims"] == 0
    assert audit["misattributed_claims"] == 1
    assert audit["details"][0]["status"] == "misattributed"


def test_datasource_score_aliases_and_subject_with_evidence_id():
    cases = [
        (
            "datasource_score.clinical_precedence",
            "datasource_score:clinical_precedence",
            0.7,
        ),
        (
            "datasourceScores.gwas_credible_sets",
            "datasource_score:gwas_credible_sets",
            0.7771476169557928,
        ),
        (
            "datasourceScores[gwas_credible_sets].score",
            "datasource_score:gwas_credible_sets",
            0.7771476169557928,
        ),
        (
            "datasourceScore(clinical_precedence)",
            "datasource_score:clinical_precedence",
            0.7,
        ),
    ]

    def predicate_normalizer(predicate):
        return normalize_predicate(predicate)

    def subject_normalizer(subject):
        return normalize_subject(subject)
    for claimed_predicate, record_predicate, value in cases:
        claim = make_claim(
            subject="TSPAN8 (ENSG00000127324)",
            predicate=claimed_predicate,
            object=value,
            evidence_ids=["ENSG00000127324"],
        )
        record = make_record(
            subject="TSPAN8",
            predicate=record_predicate,
            object=value,
        )
        audit = audit_answer(
            make_answer([claim]),
            make_trace(["ENSG00000127324"]),
            {"ENSG00000127324": record},
            predicate_normalizer=predicate_normalizer,
            subject_normalizer=subject_normalizer,
        )
        assert audit["supported_claims"] == 1
        assert audit["misattributed_claims"] == 0
        assert audit["details"][0]["status"] == "supported"


def test_tractability_record_alias_matches_canonical_record():
    claim = make_claim(
        type="tractability",
        subject="CLNK",
        predicate="tractability record (SM, Approved Drug)",
        object=False,
        evidence_ids=["ENSG00000109684"],
    )
    record = make_record(
        type="tractability",
        subject="CLNK",
        predicate="tractability:SM:Approved Drug",
        object=False,
    )
    audit = audit_answer(
        make_answer([claim]),
        make_trace(["ENSG00000109684"]),
        {"ENSG00000109684": record},
        predicate_normalizer=lambda predicate: normalize_predicate(predicate),
    )
    assert audit["supported_claims"] == 1
    assert audit["misattributed_claims"] == 0
    assert audit["details"][0]["status"] == "supported"


def test_field_definition_record_matches_association_score_claim():
    claim = make_claim(
        type="association_score",
        subject="rna_expression",
        predicate="field_definition",
        object="Association score for the rna_expression datatype (0 to 1)",
        evidence_ids=["field_definition:rna_expression"],
    )
    record = {
        "type": "field_definition",
        "subject": "rna_expression",
        "predicate": "field_definition",
        "object": "Association score for the rna_expression datatype (0 to 1)",
        "description": "Association score for the rna_expression datatype (0 to 1).",
        "snapshot_field": (
            "target.association.datatypeScores[id='rna_expression'].score"
        ),
        "value_type": "float or null when absent",
    }
    audit = audit_answer(
        make_answer([claim]),
        make_trace(["field_definition:rna_expression"]),
        {"field_definition:rna_expression": [record]},
        predicate_normalizer=lambda predicate: normalize_predicate(predicate),
    )
    assert audit["supported_claims"] == 1
    assert audit["misattributed_claims"] == 0
    assert audit["details"][0]["status"] == "supported"


def test_aggregate_datatype_presence_claim_ignores_list_order():
    claim = make_claim(
        subject="TLR7",
        predicate="datatypeScores present",
        object=["clinical", "literature", "rna_expression"],
        evidence_ids=["ENSG00000196664"],
    )
    record = make_record(
        subject="TLR7",
        predicate="datatypeScores present",
        object=["rna_expression", "clinical", "literature"],
    )
    audit = audit_answer(
        make_answer([claim]),
        make_trace(["ENSG00000196664"]),
        {"ENSG00000196664": record},
        predicate_normalizer=lambda predicate: normalize_predicate(predicate),
    )
    assert audit["supported_claims"] == 1
    assert audit["misattributed_claims"] == 0
    assert audit["details"][0]["status"] == "supported"


def test_per_subject_numeric_ranking_claim_uses_subject_record():
    claim = make_claim(
        type="ranking",
        subject="MS4A1",
        predicate="clinical association score in rheumatoid arthritis",
        object=0.9866230509748818,
        evidence_ids=["ENSG00000156738"],
    )
    record = make_record(
        subject="MS4A1",
        predicate="clinical",
        object=0.9866230509748818,
    )
    normalizers = {
        "predicate_normalizer": lambda predicate: normalize_predicate(predicate),
        "subject_normalizer": lambda subject: normalize_subject(subject),
    }
    audit = audit_answer(
        make_answer([claim]),
        make_trace(["ENSG00000156738"]),
        {"ENSG00000156738": record},
        **normalizers,
    )
    assert audit["supported_claims"] == 1
    assert audit["misattributed_claims"] == 0
    assert audit["details"][0]["status"] == "supported"

    wrong_claim = dict(claim, object=0.5)
    wrong_audit = audit_answer(
        make_answer([wrong_claim]),
        make_trace(["ENSG00000156738"]),
        {"ENSG00000156738": record},
        **normalizers,
    )
    assert wrong_audit["supported_claims"] == 0
    assert wrong_audit["misattributed_claims"] == 1


def test_ranked_list_claim_uses_per_subject_records_and_order():
    target_ids = {
        "TNF": "ENSG00000232810",
        "MIF": "ENSG00000240972",
        "HDAC8": "ENSG00000147099",
    }
    scores = {
        "TNF": 0.9975543906497333,
        "MIF": 0.9528598584317596,
        "HDAC8": 0.09957062116548339,
    }
    record_index = {
        target_ids[symbol]: [
            make_record(subject=symbol, predicate="literature", object=scores[symbol])
        ]
        for symbol in target_ids
    }
    trace = make_trace(list(target_ids.values()))
    normalizers = {
        "predicate_normalizer": lambda predicate: normalize_predicate(predicate),
        "subject_normalizer": lambda subject: normalize_subject(subject),
    }

    def audit_for(object_symbols):
        claim = make_claim(
            type="ranking",
            subject="HDAC8, MIF, TNF",
            predicate="rank by literature association score (rheumatoid arthritis)",
            object=object_symbols,
            evidence_ids=list(target_ids.values()),
        )
        return audit_answer(
            make_answer([claim]),
            trace,
            record_index,
            **normalizers,
        )

    supported = audit_for(["TNF", "MIF", "HDAC8"])
    assert supported["supported_claims"] == 1
    assert supported["misattributed_claims"] == 0
    assert supported["details"][0]["status"] == "supported"

    reversed_audit = audit_for(["HDAC8", "MIF", "TNF"])
    assert reversed_audit["supported_claims"] == 0
    assert reversed_audit["misattributed_claims"] == 1
    assert reversed_audit["details"][0]["status"] == "misattributed"

    out_of_order = audit_for(["TNF", "HDAC8", "MIF"])
    assert out_of_order["supported_claims"] == 0
    assert out_of_order["misattributed_claims"] == 1
