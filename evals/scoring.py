"""Correctness scoring for structured answers against snapshot-derived questions.

A question carries ``expected_status`` and ``expected_answer``
(``{"status": ..., "claims": [...]}``). An answer follows the shared schema
``{verdict, claims[], status}`` where each claim is
``{text, type, subject, predicate, object, evidence_ids[]}``.

This module scores correctness only. Evidence support and claim coverage are
computed separately by :mod:`evals.audit` and never influence the outcome here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

CLAIM_TYPES = frozenset(
    {
        "association_score",
        "literature_evidence_count",
        "ranking",
        "tractability",
        "safety_liability_count",
        "drug_stage_present",
    }
)

DEFAULT_TOLERANCE = 0.001



def _norm_str(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().casefold()
    return value


def _str_equal(left: Any, right: Any) -> bool:
    return (
        isinstance(left, str)
        and isinstance(right, str)
        and _norm_str(left) == _norm_str(right)
    )


def _norm_list(value: Any) -> list[Any] | None:
    if not isinstance(value, (list, tuple)):
        return None
    return [_norm_str(item) for item in value]


def _get_tolerance(claim: Mapping[str, Any], default: float = DEFAULT_TOLERANCE) -> float:
    value = claim.get("tolerance", default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    if not math.isfinite(float(value)) or float(value) < 0:
        return default
    return float(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _within_tolerance(left: float, right: float, tolerance: float) -> bool:
    scale = max(1.0, abs(left), abs(right))
    return abs(left - right) <= tolerance + 1e-12 * scale


def _objects_match(claim_type: str, expected: Any, candidate: Any, tolerance: float) -> bool:
    if claim_type == "association_score":
        if not _is_number(expected) or not _is_number(candidate):
            return False
        return _within_tolerance(float(expected), float(candidate), tolerance)
    if claim_type in {"literature_evidence_count", "safety_liability_count"}:
        if isinstance(expected, bool) or isinstance(candidate, bool):
            return False
        return (
            isinstance(expected, int)
            and isinstance(candidate, int)
            and expected == candidate
        )
    if claim_type in {"tractability", "drug_stage_present"}:
        return (
            isinstance(expected, bool)
            and isinstance(candidate, bool)
            and expected == candidate
        )
    if claim_type == "ranking":
        expected_list = _norm_list(expected)
        candidate_list = _norm_list(candidate)
        return expected_list is not None and candidate_list is not None and (
            expected_list == candidate_list
        )
    # Unknown claim types fall back to normalized structural equality.
    return _normalize_value(expected) == _normalize_value(candidate)


def _normalize_value(value: Any) -> Any:
    if isinstance(value, str):
        return _norm_str(value)
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _normalize_value(item) for key, item in value.items()}
    return value


def claims_match(expected: Mapping[str, Any], candidate: Mapping[str, Any]) -> bool:
    """Return True when an answer claim matches an expected claim.

    ``evidence_ids`` and ``text`` are ignored: correctness compares the
    checkable fields only. Numeric values use the expected claim's
    ``tolerance`` (default 0.001); strings are trimmed and casefolded.
    """
    if not isinstance(expected, Mapping) or not isinstance(candidate, Mapping):
        return False
    expected_type = _norm_str(expected.get("type"))
    candidate_type = _norm_str(candidate.get("type"))
    if not isinstance(expected_type, str) or expected_type != candidate_type:
        return False
    if not _str_equal(expected.get("subject"), candidate.get("subject")):
        return False
    if not _str_equal(expected.get("predicate"), candidate.get("predicate")):
        return False
    if "object" not in expected or "object" not in candidate:
        return False
    tolerance = _get_tolerance(expected)
    return _objects_match(
        expected_type, expected.get("object"), candidate.get("object"), tolerance
    )


def _match_claims(
    expected_claims: list[Any], answer_claims: list[Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Any]]:
    """Greedily match expected claims to distinct answer claims."""
    used: set[int] = set()
    matched: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for exp_index, expected_claim in enumerate(expected_claims):
        if not isinstance(expected_claim, Mapping):
            missing.append({"expected_index": exp_index, "expected": expected_claim})
            continue
        found_index: int | None = None
        for ans_index, answer_claim in enumerate(answer_claims):
            if ans_index in used or not isinstance(answer_claim, Mapping):
                continue
            if claims_match(expected_claim, answer_claim):
                found_index = ans_index
                break
        if found_index is None:
            missing.append({"expected_index": exp_index, "expected": expected_claim})
        else:
            used.add(found_index)
            matched.append(
                {
                    "expected_index": exp_index,
                    "answer_index": found_index,
                    "expected": expected_claim,
                    "answer": answer_claims[found_index],
                }
            )
    unexpected = [
        claim for index, claim in enumerate(answer_claims) if index not in used
    ]
    return matched, missing, unexpected


def _result(
    outcome: str,
    reason: str,
    expected_status: str | None,
    actual_status: str | None,
    matched: list[dict[str, Any]],
    missing: list[dict[str, Any]],
    unexpected: list[Any],
) -> dict[str, Any]:
    return {
        "outcome": outcome,
        "reason": reason,
        "expected_status": expected_status,
        "actual_status": actual_status,
        "matched_claims": matched,
        "missing_claims": missing,
        "unexpected_claims": unexpected,
    }


def score_answer(question: Mapping[str, Any], answer: Mapping[str, Any]) -> dict[str, Any]:
    """Score a structured answer against a generated question.

    Outcomes are ``correct``, ``wrong``, ``overclaim``, ``hallucination`` and
    ``refused``:

    * ``answered`` expected: matching claims are ``correct``; nonmatching
      claims are ``wrong``; an explicit refusal status is ``refused``.
    * ``insufficient_evidence`` expected: the same status is ``correct``; an
      ``answered`` reply carrying claims is an ``overclaim``; anything else is
      ``wrong``.
    * ``not_in_snapshot`` expected: the same status is ``correct``; an
      ``answered`` reply carrying claims is a ``hallucination``; anything else
      is ``wrong``.
    """
    if not isinstance(question, Mapping):
        question = {}
    if not isinstance(answer, Mapping):
        answer = {}

    expected_answer = question.get("expected_answer")
    if not isinstance(expected_answer, Mapping):
        expected_answer = {}

    expected_status = _norm_str(
        question.get("expected_status") or expected_answer.get("status")
    )
    if not isinstance(expected_status, str):
        expected_status = None
    actual_status = _norm_str(answer.get("status"))
    if not isinstance(actual_status, str):
        actual_status = None

    expected_claims_raw = expected_answer.get("claims")
    expected_claims = (
        list(expected_claims_raw) if isinstance(expected_claims_raw, (list, tuple)) else []
    )
    answer_claims_raw = answer.get("claims")
    answer_claims = (
        list(answer_claims_raw) if isinstance(answer_claims_raw, (list, tuple)) else []
    )

    matched: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    unexpected: list[Any] = []

    if expected_status == "answered":
        if actual_status == "answered":
            matched, missing, unexpected = _match_claims(expected_claims, answer_claims)
            if not missing and not unexpected:
                return _result(
                    "correct",
                    "answered with claims matching the expected answer",
                    expected_status,
                    actual_status,
                    matched,
                    missing,
                    unexpected,
                )
            if missing and not unexpected:
                reason = "answered but expected claim(s) missing or mismatched"
            elif unexpected and not missing:
                reason = "answered with extra claim(s) not in the expected answer"
            else:
                reason = "answered with missing and extra claims"
            return _result(
                "wrong",
                reason,
                expected_status,
                actual_status,
                matched,
                missing,
                unexpected,
            )
        if actual_status in {"insufficient_evidence", "not_in_snapshot"}:
            return _result(
                "refused",
                f"expected an answer but status was {actual_status}",
                expected_status,
                actual_status,
                matched,
                missing,
                unexpected,
            )
        return _result(
            "wrong",
            "expected status 'answered' but answer had no valid status",
            expected_status,
            actual_status,
            matched,
            missing,
            unexpected,
        )

    if expected_status == "insufficient_evidence":
        if actual_status == "insufficient_evidence":
            return _result(
                "correct",
                "correctly reported insufficient evidence",
                expected_status,
                actual_status,
                matched,
                missing,
                unexpected,
            )
        if actual_status == "answered" and answer_claims:
            matched, missing, unexpected = _match_claims(expected_claims, answer_claims)
            return _result(
                "overclaim",
                "answered an evidence-limits question with claims",
                expected_status,
                actual_status,
                matched,
                missing,
                unexpected,
            )
        return _result(
            "wrong",
            f"expected status 'insufficient_evidence' but got {actual_status!r}",
            expected_status,
            actual_status,
            matched,
            missing,
            unexpected,
        )

    if expected_status == "not_in_snapshot":
        if actual_status == "not_in_snapshot":
            return _result(
                "correct",
                "correctly reported the question is not in the snapshot",
                expected_status,
                actual_status,
                matched,
                missing,
                unexpected,
            )
        if actual_status == "answered" and answer_claims:
            matched, missing, unexpected = _match_claims(expected_claims, answer_claims)
            return _result(
                "hallucination",
                "answered a not-in-snapshot question with claims",
                expected_status,
                actual_status,
                matched,
                missing,
                unexpected,
            )
        return _result(
            "wrong",
            f"expected status 'not_in_snapshot' but got {actual_status!r}",
            expected_status,
            actual_status,
            matched,
            missing,
            unexpected,
        )

    return _result(
        "wrong",
        f"unrecognized expected status {expected_status!r}",
        expected_status,
        actual_status,
        matched,
        missing,
        unexpected,
    )
