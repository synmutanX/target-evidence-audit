"""Evidence audit: claim coverage and evidence support.

The audit is independent of correctness scoring. It answers two questions
about an answer's claims using only the run's tool trace and the records those
tools returned:

* **Claim coverage** = checkable claims / all claims.
* **Evidence support** = supported claims / checkable claims.

A checkable claim must cite retrieved records whose content bears the claim
out. It is **unsupported** when it cites no record or any cited record was
never returned by a tool call in the run. It is **misattributed** when all
cited records were retrieved but at least one does not bear the claim out.
Claims of types outside the shared checkable vocabulary count toward total
claims and coverage only.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

CHECKABLE_TYPES = frozenset(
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


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _get_tolerance(claim: Mapping[str, Any], record: Mapping[str, Any]) -> float:
    for source in (record, claim):
        if "tolerance" in source:
            value = source["tolerance"]
            if (
                not isinstance(value, bool)
                and isinstance(value, (int, float))
                and math.isfinite(float(value))
                and float(value) >= 0
            ):
                return float(value)
    return DEFAULT_TOLERANCE


def _within_tolerance(left: float, right: float, tolerance: float) -> bool:
    scale = max(1.0, abs(left), abs(right))
    return abs(left - right) <= tolerance + 1e-12 * scale


def _objects_match(claim_type: str, claimed: Any, recorded: Any, tolerance: float) -> bool:
    if claim_type == "association_score":
        if not _is_number(claimed) or not _is_number(recorded):
            return False
        return _within_tolerance(float(claimed), float(recorded), tolerance)
    if claim_type in {"literature_evidence_count", "safety_liability_count"}:
        if isinstance(claimed, bool) or isinstance(recorded, bool):
            return False
        return (
            isinstance(claimed, int)
            and isinstance(recorded, int)
            and claimed == recorded
        )
    if claim_type in {"tractability", "drug_stage_present"}:
        return (
            isinstance(claimed, bool)
            and isinstance(recorded, bool)
            and claimed == recorded
        )
    if claim_type == "ranking":
        claimed_list = _norm_list(claimed)
        recorded_list = _norm_list(recorded)
        return claimed_list is not None and recorded_list is not None and (
            claimed_list == recorded_list
        )
    return _normalize_value(claimed) == _normalize_value(recorded)


def _normalize_value(value: Any) -> Any:
    if isinstance(value, str):
        return _norm_str(value)
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _normalize_value(item) for key, item in value.items()}
    return value


def _record_matches(
    claim: Mapping[str, Any],
    record: Any,
    predicate_normalizer: Callable[[Any], Any] | None = None,
    subject_normalizer: Callable[[Any], Any] | None = None,
) -> bool:
    """Return True when a retrieved record (or any candidate) bears out a claim."""
    if isinstance(record, (list, tuple)):
        return any(
            _record_matches(
                claim, candidate, predicate_normalizer, subject_normalizer
            )
            for candidate in record
        )
    if not isinstance(record, Mapping):
        return False
    claim_type = _norm_str(claim.get("type"))
    record_type = _norm_str(record.get("type"))
    if not isinstance(claim_type, str) or claim_type != record_type:
        return False
    if subject_normalizer is not None:
        claim_subject = subject_normalizer(claim.get("subject"))
        record_subject = subject_normalizer(record.get("subject"))
        if not isinstance(claim_subject, str) or not isinstance(record_subject, str):
            return False
        if claim_subject != record_subject:
            return False
    elif not _str_equal(claim.get("subject"), record.get("subject")):
        return False
    claim_predicate = claim.get("predicate")
    record_predicate = record.get("predicate")
    if predicate_normalizer is not None:
        claim_predicate = predicate_normalizer(claim_predicate)
        record_predicate = predicate_normalizer(record_predicate)
        if not isinstance(claim_predicate, str) or not isinstance(
            record_predicate, str
        ):
            return False
        if claim_predicate != record_predicate:
            return False
    elif not _str_equal(claim_predicate, record_predicate):
        return False
    if "object" not in claim or "object" not in record:
        return False
    tolerance = _get_tolerance(claim, record)
    return _objects_match(
        claim_type, claim.get("object"), record.get("object"), tolerance
    )


def _load_trace(trace: Any) -> list[Any]:
    if trace is None:
        return []
    if isinstance(trace, (str, os.PathLike)):
        entries: list[Any] = []
        with Path(trace).open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                entries.append(json.loads(line))
        return entries
    return list(trace)


def _retrieved_record_ids(trace_entries: list[Any]) -> set[Any]:
    retrieved: set[Any] = set()
    for entry in trace_entries:
        if not isinstance(entry, Mapping):
            continue
        record_ids = entry.get("record_ids")
        if record_ids is None:
            continue
        if isinstance(record_ids, str):
            retrieved.add(record_ids)
        elif isinstance(record_ids, (list, tuple, set, frozenset)):
            for record_id in record_ids:
                if record_id is not None:
                    retrieved.add(record_id)
    return retrieved


def _evidence_ids(claim: Mapping[str, Any]) -> list[Any]:
    raw = claim.get("evidence_ids")
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (list, tuple)):
        return [item for item in raw if item is not None]
    return []


def _base_detail(index: int, claim: Mapping[str, Any], evidence_ids: list[Any]) -> dict[str, Any]:
    return {
        "index": index,
        "text": claim.get("text"),
        "type": claim.get("type"),
        "subject": claim.get("subject"),
        "predicate": claim.get("predicate"),
        "object": claim.get("object"),
        "evidence_ids": evidence_ids,
        "checkable": False,
        "status": "uncheckable",
        "supported": False,
        "matched_record_id": None,
        "reason": "",
    }


def audit_answer(
    answer: Mapping[str, Any],
    trace: Any,
    record_index: Mapping[str, Any],
    *,
    predicate_normalizer: Callable[[Any], Any] | None = None,
    subject_normalizer: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Audit an answer's claims against records actually retrieved in the run.

    ``trace`` is a list of trace dicts or a path to a JSONL file; each entry
    may carry ``record_ids``. ``record_index`` maps record ids to fixture
    records with claim-like fields (``type``, ``subject``, ``predicate``,
    ``object``, optional ``tolerance``); a record id may map to a single
    record or to a list/tuple of candidate records, in which case the id
    bears out the claim if any candidate record does.
    """
    if not isinstance(answer, Mapping):
        answer = {}
    if not isinstance(record_index, Mapping):
        record_index = {}

    raw_claims = answer.get("claims")
    claims = list(raw_claims) if isinstance(raw_claims, (list, tuple)) else []
    retrieved_ids = _retrieved_record_ids(_load_trace(trace))

    total_claims = len(claims)
    checkable_claims = 0
    uncheckable_claims = 0
    supported_claims = 0
    unsupported_claims = 0
    misattributed_claims = 0
    details: list[dict[str, Any]] = []

    for index, raw_claim in enumerate(claims):
        if not isinstance(raw_claim, Mapping):
            uncheckable_claims += 1
            detail = {
                "index": index,
                "text": None,
                "type": None,
                "subject": None,
                "predicate": None,
                "object": None,
                "evidence_ids": [],
                "checkable": False,
                "status": "uncheckable",
                "supported": False,
                "matched_record_id": None,
                "reason": "claim is not a mapping",
            }
            details.append(detail)
            continue

        evidence_ids = _evidence_ids(raw_claim)
        detail = _base_detail(index, raw_claim, evidence_ids)
        claim_type = _norm_str(raw_claim.get("type"))
        if not isinstance(claim_type, str) or claim_type not in CHECKABLE_TYPES:
            uncheckable_claims += 1
            detail["reason"] = "claim type is not in the checkable vocabulary"
            details.append(detail)
            continue

        checkable_claims += 1
        detail["checkable"] = True

        if not evidence_ids:
            status = "unsupported"
            reason = "claim cites no evidence_ids"
            matched_record_id = None
        else:
            missing_ids = [eid for eid in evidence_ids if eid not in retrieved_ids]
            if missing_ids:
                status = "unsupported"
                reason = "claim cites record id(s) not returned by any tool call"
                matched_record_id = None
            else:
                matched_ids = [
                    eid
                    for eid in evidence_ids
                    if _record_matches(
                        raw_claim,
                        record_index.get(eid),
                        predicate_normalizer,
                        subject_normalizer,
                    )
                ]
                if len(matched_ids) != len(evidence_ids):
                    status = "misattributed"
                    reason = "a cited retrieved record does not bear out the claim"
                    matched_record_id = None
                else:
                    status = "supported"
                    reason = "all cited retrieved records bear out the claim"
                    matched_record_id = evidence_ids[0]

        detail["status"] = status
        detail["supported"] = status == "supported"
        detail["matched_record_id"] = matched_record_id
        detail["reason"] = reason
        details.append(detail)

        if status == "supported":
            supported_claims += 1
        elif status == "unsupported":
            unsupported_claims += 1
        else:
            misattributed_claims += 1

    claim_coverage = checkable_claims / total_claims if total_claims else 0.0
    evidence_support = (
        supported_claims / checkable_claims if checkable_claims else 0.0
    )

    return {
        "total_claims": total_claims,
        "checkable_claims": checkable_claims,
        "uncheckable_claims": uncheckable_claims,
        "claim_coverage": claim_coverage,
        "supported_claims": supported_claims,
        "unsupported_claims": unsupported_claims,
        "misattributed_claims": misattributed_claims,
        "evidence_support": evidence_support,
        "details": details,
    }
