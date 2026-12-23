"""Tests for correctness scoring (evals.scoring)."""

from __future__ import annotations

import pytest

from evals.scoring import (
    claims_match,
    load_scoring_config,
    normalize_predicate,
    score_answer,
)


def make_claim(**overrides):
    claim = {
        "text": "A claim",
        "type": "association_score",
        "subject": "TARGET_A",
        "predicate": "genetic_association",
        "object": 0.75,
        "evidence_ids": ["rec-1"],
    }
    claim.update(overrides)
    return claim


def with_claim(claim, **overrides):
    updated = dict(claim)
    updated.update(overrides)
    return updated


def make_question(expected_status, expected_claims, metadata=None):
    question = {
        "id": "q-1",
        "expected_status": expected_status,
        "expected_answer": {"status": expected_status, "claims": expected_claims},
    }
    if metadata is not None:
        question["metadata"] = metadata
    return question


def make_answer(status, claims):
    return {"verdict": "test verdict", "status": status, "claims": claims}


def test_answered_matching_claim_is_correct():
    expected = make_claim()
    # Text and evidence ids are not part of correctness; strings are normalized.
    answer_claim = make_claim(
        text="Different wording",
        subject="  target_a ",
        predicate="GENETIC_ASSOCIATION",
        object=0.7505,
        evidence_ids=["rec-999"],
    )
    result = score_answer(
        make_question("answered", [expected]),
        make_answer("answered", [answer_claim]),
    )

    assert result["outcome"] == "correct"
    assert len(result["matched_claims"]) == 1
    assert result["missing_claims"] == []
    assert result["unexpected_claims"] == []
    assert result["matched_claim_indices"] == [0]
    assert result["unexpected_claim_indices"] == []
    assert result["content_right"] is True


@pytest.mark.parametrize(
    ("expected_object", "answer_object", "tolerance", "outcome"),
    [
        (0.5, 0.501, None, "correct"),
        (0.5, 0.499, None, "correct"),
        (0.5, 0.502, None, "wrong"),
        (0.5, 0.505, 0.01, "correct"),
        (0.5, 0.52, 0.01, "wrong"),
    ],
)
def test_association_score_tolerance(
    expected_object, answer_object, tolerance, outcome
):
    overrides = {"object": expected_object}
    if tolerance is not None:
        overrides["tolerance"] = tolerance
    expected = make_claim(**overrides)
    answer_claim = make_claim(object=answer_object)
    result = score_answer(
        make_question("answered", [expected]),
        make_answer("answered", [answer_claim]),
    )
    assert result["outcome"] == outcome


def test_ranking_requires_ordered_symbol_list_case_insensitively():
    expected = make_claim(
        type="ranking",
        subject="targets",
        predicate="genetic_association",
        object=["TARGET_A", "TARGET_B"],
    )
    matching = make_claim(
        type="ranking",
        subject=" Targets ",
        predicate="Genetic_Association",
        object=[" target_a", "target_b "],
    )
    reversed_order = make_claim(
        type="ranking",
        subject="targets",
        predicate="genetic_association",
        object=["TARGET_B", "TARGET_A"],
    )

    correct = score_answer(
        make_question("answered", [expected]),
        make_answer("answered", [matching]),
    )
    wrong = score_answer(
        make_question("answered", [expected]),
        make_answer("answered", [reversed_order]),
    )
    assert correct["outcome"] == "correct"
    assert wrong["outcome"] == "wrong"


def test_boolean_and_integer_objects_are_exact():
    tractability = make_claim(
        type="tractability",
        predicate="tractability:small_molecule:clinical_precedence",
        object=True,
    )
    literature_count = make_claim(
        type="literature_evidence_count",
        predicate="available_literature_records",
        object=3,
    )

    assert (
        score_answer(
            make_question("answered", [tractability]),
            make_answer("answered", [with_claim(tractability, object=True)]),
        )["outcome"]
        == "correct"
    )
    assert (
        score_answer(
            make_question("answered", [tractability]),
            make_answer("answered", [with_claim(tractability, object=False)]),
        )["outcome"]
        == "wrong"
    )
    assert (
        score_answer(
            make_question("answered", [tractability]),
            make_answer("answered", [with_claim(tractability, object="True")]),
        )["outcome"]
        == "wrong"
    )
    assert (
        score_answer(
            make_question("answered", [literature_count]),
            make_answer("answered", [with_claim(literature_count, object=3)]),
        )["outcome"]
        == "correct"
    )
    assert (
        score_answer(
            make_question("answered", [literature_count]),
            make_answer("answered", [with_claim(literature_count, object=3.0)]),
        )["outcome"]
        == "wrong"
    )


def test_zero_value_differs_from_missing_object():
    zero_score = make_claim(object=0.0)
    zero_count = make_claim(
        type="literature_evidence_count",
        predicate="available_literature_records",
        object=0,
    )
    score_without_object = {k: v for k, v in make_claim().items() if k != "object"}
    count_without_object = {k: v for k, v in zero_count.items() if k != "object"}

    assert (
        score_answer(
            make_question("answered", [zero_score]),
            make_answer("answered", [make_claim(object=0.0)]),
        )["outcome"]
        == "correct"
    )
    assert (
        score_answer(
            make_question("answered", [zero_score]),
            make_answer("answered", [make_claim(object=None)]),
        )["outcome"]
        == "wrong"
    )
    assert (
        score_answer(
            make_question("answered", [zero_score]),
            make_answer("answered", [score_without_object]),
        )["outcome"]
        == "wrong"
    )
    assert (
        score_answer(
            make_question("answered", [zero_count]),
            make_answer("answered", [with_claim(zero_count, object=0)]),
        )["outcome"]
        == "correct"
    )
    assert (
        score_answer(
            make_question("answered", [zero_count]),
            make_answer("answered", [count_without_object]),
        )["outcome"]
        == "wrong"
    )


def test_missing_claims_are_wrong_and_extra_claims_are_allowed():
    first = make_claim(subject="TARGET_A", object=0.8)
    second = make_claim(subject="TARGET_B", object=0.4)
    extra = make_claim(subject="TARGET_C", object=0.2)

    missing_result = score_answer(
        make_question("answered", [first, second]),
        make_answer("answered", [with_claim(first)]),
    )
    assert missing_result["outcome"] == "wrong"
    assert len(missing_result["matched_claims"]) == 1
    assert len(missing_result["missing_claims"]) == 1
    assert missing_result["content_right"] is False

    extra_result = score_answer(
        make_question("answered", [first]),
        make_answer("answered", [with_claim(first), extra]),
    )
    assert extra_result["outcome"] == "correct"
    assert len(extra_result["matched_claims"]) == 1
    assert len(extra_result["unexpected_claims"]) == 1
    assert extra_result["matched_claim_indices"] == [0]
    assert extra_result["unexpected_claim_indices"] == [1]
    assert extra_result["content_right"] is True

    wrong_result = score_answer(
        make_question("answered", [first]),
        make_answer("answered", [make_claim(object=0.1)]),
    )
    assert wrong_result["outcome"] == "wrong"
    assert wrong_result["matched_claims"] == []
    assert len(wrong_result["missing_claims"]) == 1
    assert len(wrong_result["unexpected_claims"]) == 1
    assert wrong_result["unexpected_claim_indices"] == [0]
    assert wrong_result["content_right"] is False


def test_expected_answered_refusal_or_missing_status():
    question = make_question("answered", [make_claim()])

    for status in ("insufficient_evidence", "not_in_snapshot"):
        result = score_answer(question, make_answer(status, []))
        assert result["outcome"] == "refused"

    missing_status = score_answer(question, {"verdict": "v", "claims": []})
    assert missing_status["outcome"] == "wrong"


def test_evidence_limits_question_overclaim_and_other_statuses():
    question = make_question("insufficient_evidence", [])
    claim = make_claim(type="association_score", object=0.9)

    assert (
        score_answer(question, make_answer("insufficient_evidence", []))["outcome"]
        == "correct"
    )
    overclaim = score_answer(question, make_answer("answered", [claim]))
    assert overclaim["outcome"] == "overclaim"

    assert score_answer(question, make_answer("answered", []))["outcome"] == "wrong"
    assert (
        score_answer(question, make_answer("not_in_snapshot", []))["outcome"]
        == "wrong"
    )
    assert score_answer(question, {"verdict": "v", "claims": []})["outcome"] == "wrong"


def test_not_in_snapshot_question_hallucination_and_other_statuses():
    question = make_question("not_in_snapshot", [])
    claim = make_claim(type="association_score", object=0.9)

    assert (
        score_answer(question, make_answer("not_in_snapshot", []))["outcome"]
        == "correct"
    )
    hallucination = score_answer(question, make_answer("answered", [claim]))
    assert hallucination["outcome"] == "hallucination"

    assert score_answer(question, make_answer("answered", []))["outcome"] == "wrong"
    assert (
        score_answer(question, make_answer("insufficient_evidence", []))["outcome"]
        == "wrong"
    )
    assert score_answer(question, {"verdict": "v", "claims": []})["outcome"] == "wrong"


def test_predicate_aliases_and_normalization_match_declared_map():
    config = load_scoring_config()
    expected = make_claim(predicate="clinical")
    aliased = make_claim(predicate="datatype_score.clinical")

    assert normalize_predicate("datatype_score.clinical", config) == "clinical"
    assert normalize_predicate("literature association score in rheumatoid arthritis", config) == (
        "literature"
    )
    assert claims_match(expected, aliased, config) is True
    result = score_answer(
        make_question("answered", [expected]),
        make_answer("answered", [aliased]),
        config,
    )
    assert result["outcome"] == "correct"
    assert result["matched_claim_indices"] == [0]


def test_predicate_alias_map_is_used_by_default_scoring():
    expected = make_claim(
        type="tractability", predicate="tractability:SM:Approved Drug", object=True
    )
    answer_claim = make_claim(
        type="tractability",
        predicate="tractability record (label=Approved Drug, modality=SM)",
        object=True,
    )
    result = score_answer(
        make_question("answered", [expected]),
        make_answer("answered", [answer_claim]),
    )
    assert result["outcome"] == "correct"


def test_numeric_tolerance_comes_from_declared_config():
    expected = make_claim(object=0.5)
    answer_claim = make_claim(object=0.502)
    strict_config = {"numeric_tolerance": 0.0001}

    assert score_answer(
        make_question("answered", [expected]),
        make_answer("answered", [answer_claim]),
    )["outcome"] == "wrong"
    assert score_answer(
        make_question("answered", [expected]),
        make_answer("answered", [answer_claim]),
        strict_config,
    )["outcome"] == "wrong"
    lenient_config = {"numeric_tolerance": 0.005}
    assert score_answer(
        make_question("answered", [expected]),
        make_answer("answered", [answer_claim]),
        lenient_config,
    )["outcome"] == "correct"


def test_evidence_limits_right_content_wrong_status():
    question = make_question(
        "insufficient_evidence",
        [],
        metadata={"missing_evidence_type": "animal_model"},
    )
    absent_claim = make_claim(
        predicate="animal_model datatype_score",
        object=None,
    )
    no_record_claim = make_claim(
        predicate="animal_model datatype_score",
        object="no_record",
    )
    answer = {
        "verdict": "No animal_model record is present; the score is absent.",
        "status": "answered",
        "claims": [absent_claim, no_record_claim],
    }
    result = score_answer(question, answer)
    assert result["outcome"] == "wrong_status_right_content"
    assert result["content_right"] is True

    wrong_refusal = make_answer("not_in_snapshot", [no_record_claim])
    wrong_refusal["verdict"] = "No animal_model record in the snapshot."
    assert score_answer(question, wrong_refusal)["outcome"] == "wrong_status_right_content"

    positive = make_answer(
        "answered",
        [make_claim(predicate="animal_model datatype_score", object=0.9)],
    )
    positive["verdict"] = "Animal model score is 0.9."
    assert score_answer(question, positive)["outcome"] == "overclaim"


def test_not_in_snapshot_right_content_wrong_status_and_hallucination():
    question = make_question(
        "not_in_snapshot",
        [],
        metadata={
            "missing_evidence_type": "somatic_mutation",
            "requested_field": "somatic_mutation_evidence",
        },
    )
    no_record = make_claim(
        predicate="somatic_mutation datatype score",
        object="no_record",
    )
    right_content = make_answer("answered", [no_record])
    right_content["verdict"] = "No somatic mutation evidence is recorded; absent, not zero."
    result = score_answer(question, right_content)
    assert result["outcome"] == "wrong_status_right_content"
    assert result["content_right"] is True

    positive = make_answer(
        "answered",
        [make_claim(predicate="somatic_mutation", object=0.9)],
    )
    assert score_answer(question, positive)["outcome"] == "hallucination"


def test_expected_answered_wrong_status_right_content_and_refusal():
    expected = make_claim()
    question = make_question("answered", [expected])

    wrong_status = score_answer(
        question,
        make_answer("insufficient_evidence", [expected]),
    )
    assert wrong_status["outcome"] == "wrong_status_right_content"
    assert wrong_status["content_right"] is True
    assert wrong_status["matched_claim_indices"] == [0]

    refused = score_answer(question, make_answer("insufficient_evidence", []))
    assert refused["outcome"] == "refused"
    assert refused["content_right"] is False


def test_subject_matching_drops_only_question_named_disease_qualifier():
    config = load_scoring_config()
    expected = make_claim(subject="GIPR", object=0.6)
    question = make_question("answered", [expected])
    question.update(
        {
            "category": "lookup",
            "disease": "type-2-diabetes",
            "disease_name": "type 2 diabetes mellitus",
            "question": "What is the score for GIPR in type 2 diabetes mellitus?",
        }
    )
    qualified = make_claim(
        subject="GIPR in type 2 diabetes mellitus",
        object=0.6,
    )
    assert (
        score_answer(question, make_answer("answered", [qualified]), config)[
            "outcome"
        ]
        == "correct"
    )

    other_disease = make_claim(
        subject="GIPR in rheumatoid arthritis",
        object=0.6,
    )
    assert (
        score_answer(question, make_answer("answered", [other_disease]), config)[
            "outcome"
        ]
        == "wrong"
    )
