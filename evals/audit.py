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
import re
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


def _norm_string_list(value: Any) -> list[str] | None:
    if not isinstance(value, (list, tuple)):
        return None
    if not all(isinstance(item, str) for item in value):
        return None
    return sorted(item.strip().casefold() for item in value)


def _objects_match(claim_type: str, claimed: Any, recorded: Any, tolerance: float) -> bool:
    if claim_type == "association_score":
        if _is_number(claimed) or _is_number(recorded):
            if not _is_number(claimed) or not _is_number(recorded):
                return False
            return _within_tolerance(float(claimed), float(recorded), tolerance)
        claimed_list = _norm_string_list(claimed)
        recorded_list = _norm_string_list(recorded)
        if claimed_list is not None and recorded_list is not None:
            return claimed_list == recorded_list
        return _normalize_value(claimed) == _normalize_value(recorded)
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


def _tokens(value: str) -> list[str]:
    return re.findall(r"[0-9a-z]+", value.casefold())


def _subject_normalized(
    value: Any, subject_normalizer: Callable[[Any], Any] | None
) -> Any:
    if subject_normalizer is not None:
        return subject_normalizer(value)
    return _norm_str(value)


def _subjects_match(
    claim_subject: Any,
    record_subject: Any,
    evidence_ids: list[Any],
    subject_normalizer: Callable[[Any], Any] | None,
) -> bool:
    if subject_normalizer is not None:
        claim_norm = subject_normalizer(claim_subject)
        record_norm = subject_normalizer(record_subject)
        if not isinstance(claim_norm, str) or not isinstance(record_norm, str):
            return False
        if claim_norm == record_norm:
            return True
    else:
        if _str_equal(claim_subject, record_subject):
            return True
        claim_norm = _norm_str(claim_subject)
        record_norm = _norm_str(record_subject)
        if not isinstance(claim_norm, str) or not isinstance(record_norm, str):
            return False
    claim_tokens = _tokens(claim_norm)
    record_tokens = _tokens(record_norm)
    if not record_tokens:
        return False
    for evidence_id in evidence_ids:
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            continue
        id_norm = _subject_normalized(evidence_id, subject_normalizer)
        if not isinstance(id_norm, str):
            continue
        id_tokens = _tokens(id_norm)
        if not id_tokens or len(id_tokens) > len(claim_tokens):
            continue
        width = len(id_tokens)
        for start in range(len(claim_tokens) - width + 1):
            if claim_tokens[start : start + width] != id_tokens:
                continue
            remaining = claim_tokens[:start] + claim_tokens[start + width :]
            if remaining == record_tokens:
                return True
            break
    return False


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
    if not isinstance(claim_type, str) or not isinstance(record_type, str):
        return False
    if claim_type != record_type and not (
        record_type == "field_definition" and claim_type in CHECKABLE_TYPES
    ):
        return False
    if not _subjects_match(
        claim.get("subject"),
        record.get("subject"),
        _evidence_ids(claim),
        subject_normalizer,
    ):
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


_NO_RECORD_RE = re.compile(r"(?<![0-9a-z_])no[_ ]record(?![0-9a-z_])")


def _entry_record_ids(entry: Any) -> list[Any]:
    if not isinstance(entry, Mapping):
        return []
    raw = entry.get("record_ids")
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, (list, tuple, set, frozenset)):
        return [record_id for record_id in raw if record_id is not None]
    return []


def _normalize_predicate_value(
    value: Any, predicate_normalizer: Callable[[Any], Any] | None
) -> Any:
    if predicate_normalizer is not None:
        return predicate_normalizer(value)
    return _norm_str(value)


def _predicates_match(
    claim_predicate: Any,
    record_predicate: Any,
    predicate_normalizer: Callable[[Any], Any] | None,
) -> bool:
    if predicate_normalizer is not None:
        left = predicate_normalizer(claim_predicate)
        right = predicate_normalizer(record_predicate)
        return isinstance(left, str) and isinstance(right, str) and left == right
    return _str_equal(claim_predicate, record_predicate)


def _is_absence_object(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return bool(_NO_RECORD_RE.search(value.strip().casefold()))
    return False


def _trace_target_matches(
    claim: Mapping[str, Any],
    target_value: Any,
    evidence_id: Any,
    subject_normalizer: Callable[[Any], Any] | None,
) -> bool:
    if _subjects_match(
        claim.get("subject"),
        target_value,
        [evidence_id],
        subject_normalizer,
    ):
        return True
    if not isinstance(target_value, str):
        return False
    target_norm = _subject_normalized(target_value, subject_normalizer)
    id_norm = _subject_normalized(evidence_id, subject_normalizer)
    return (
        isinstance(target_norm, str)
        and isinstance(id_norm, str)
        and _tokens(target_norm) == _tokens(id_norm)
        and bool(_tokens(target_norm))
    )


def _argument_field_values(entry: Mapping[str, Any]) -> list[str]:
    arguments = entry.get("arguments")
    if not isinstance(arguments, Mapping):
        return []
    if _norm_str(entry.get("tool")) == "get_association_evidence":
        raw = arguments.get("evidence_type")
        return [raw] if isinstance(raw, str) and raw.strip() else []
    values: list[str] = []
    for key in ("evidence_type", "field_name", "field", "datatype", "datatype_id"):
        raw = arguments.get(key)
        if isinstance(raw, str) and raw.strip():
            values.append(raw)
    return values


def _absence_entry_matches(
    claim: Mapping[str, Any],
    evidence_id: Any,
    entry: Any,
    predicate_normalizer: Callable[[Any], Any] | None,
    subject_normalizer: Callable[[Any], Any] | None,
) -> bool:
    if not isinstance(entry, Mapping):
        return False
    if _norm_str(entry.get("status")) != "no_record":
        return False
    if evidence_id not in _entry_record_ids(entry):
        return False
    arguments = entry.get("arguments")
    if not isinstance(arguments, Mapping):
        return False
    field_values = _argument_field_values(entry)
    if not field_values:
        return False
    claim_predicate_norm = _normalize_predicate_value(
        claim.get("predicate"), predicate_normalizer
    )
    if not isinstance(claim_predicate_norm, str):
        return False
    if not any(
        _normalize_predicate_value(value, predicate_normalizer)
        == claim_predicate_norm
        for value in field_values
    ):
        return False
    target_value = arguments.get("target")
    if target_value is None:
        target_value = arguments.get("target_id")
    if _norm_str(entry.get("tool")) == "get_association_evidence" or isinstance(
        target_value, str
    ):
        if not isinstance(target_value, str) or not target_value.strip():
            return False
        if not _trace_target_matches(
            claim, target_value, evidence_id, subject_normalizer
        ):
            return False
    return True


def _absence_supported(
    claim: Mapping[str, Any],
    evidence_ids: list[Any],
    trace_entries: list[Any],
    predicate_normalizer: Callable[[Any], Any] | None,
    subject_normalizer: Callable[[Any], Any] | None,
) -> bool:
    return all(
        any(
            _absence_entry_matches(
                claim, evidence_id, entry, predicate_normalizer, subject_normalizer
            )
            for entry in trace_entries
        )
        for evidence_id in evidence_ids
    )


def _candidate_records(value: Any) -> list[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        return [value]
    if isinstance(value, (list, tuple)):
        return [candidate for candidate in value if isinstance(candidate, Mapping)]
    return []


def _ranking_value_matches(
    claim: Mapping[str, Any],
    record: Mapping[str, Any],
    predicate_normalizer: Callable[[Any], Any] | None,
    subject_normalizer: Callable[[Any], Any] | None,
) -> bool:
    if _norm_str(record.get("type")) != "association_score":
        return False
    if not _subjects_match(
        claim.get("subject"),
        record.get("subject"),
        _evidence_ids(claim),
        subject_normalizer,
    ):
        return False
    if not _predicates_match(
        claim.get("predicate"), record.get("predicate"), predicate_normalizer
    ):
        return False
    claimed = claim.get("object")
    recorded = record.get("object")
    if not _is_number(claimed) or not _is_number(recorded):
        return False
    tolerance = _get_tolerance(claim, record)
    return _within_tolerance(float(claimed), float(recorded), tolerance)


def _ranking_numeric_matches(
    claim: Mapping[str, Any],
    evidence_ids: list[Any],
    record_index: Mapping[str, Any],
    predicate_normalizer: Callable[[Any], Any] | None,
    subject_normalizer: Callable[[Any], Any] | None,
) -> bool:
    for evidence_id in evidence_ids:
        for record in _candidate_records(record_index.get(evidence_id)):
            if _ranking_value_matches(
                claim, record, predicate_normalizer, subject_normalizer
            ):
                return True
    return False


def _ranking_list_matches(
    claim: Mapping[str, Any],
    evidence_ids: list[Any],
    record_index: Mapping[str, Any],
    predicate_normalizer: Callable[[Any], Any] | None,
    subject_normalizer: Callable[[Any], Any] | None,
) -> bool:
    claimed_symbols = claim.get("object")
    if not isinstance(claimed_symbols, (list, tuple)) or not claimed_symbols:
        return False
    if not all(
        isinstance(symbol, str) and symbol.strip() for symbol in claimed_symbols
    ):
        return False
    candidates: list[Mapping[str, Any]] = []
    for evidence_id in evidence_ids:
        candidates.extend(_candidate_records(record_index.get(evidence_id)))
    if not candidates:
        return False
    used: set[int] = set()
    scored: list[tuple[float, str]] = []
    for symbol in claimed_symbols:
        found: tuple[int, float] | None = None
        for candidate_index, record in enumerate(candidates):
            if candidate_index in used:
                continue
            if _norm_str(record.get("type")) != "association_score":
                continue
            if not _subjects_match(
                symbol,
                record.get("subject"),
                _evidence_ids(claim),
                subject_normalizer,
            ):
                continue
            if not _predicates_match(
                claim.get("predicate"),
                record.get("predicate"),
                predicate_normalizer,
            ):
                continue
            score = record.get("object")
            if not _is_number(score) or not math.isfinite(float(score)):
                continue
            found = (candidate_index, float(score))
            break
        if found is None:
            return False
        used.add(found[0])
        scored.append((found[1], symbol))
    expected_order = sorted(
        range(len(scored)),
        key=lambda index: (-scored[index][0], _norm_str(scored[index][1])),
    )
    return expected_order == list(range(len(scored)))


def _ranking_matches(
    claim: Mapping[str, Any],
    evidence_ids: list[Any],
    record_index: Mapping[str, Any],
    predicate_normalizer: Callable[[Any], Any] | None,
    subject_normalizer: Callable[[Any], Any] | None,
) -> bool:
    claimed = claim.get("object")
    if _is_number(claimed):
        return _ranking_numeric_matches(
            claim,
            evidence_ids,
            record_index,
            predicate_normalizer,
            subject_normalizer,
        )
    if isinstance(claimed, (list, tuple)):
        return _ranking_list_matches(
            claim,
            evidence_ids,
            record_index,
            predicate_normalizer,
            subject_normalizer,
        )
    return False


def _claim_supported(
    claim: Mapping[str, Any],
    claim_type: str,
    evidence_ids: list[Any],
    trace_entries: list[Any],
    record_index: Mapping[str, Any],
    predicate_normalizer: Callable[[Any], Any] | None,
    subject_normalizer: Callable[[Any], Any] | None,
) -> bool:
    if _is_absence_object(claim.get("object")):
        return _absence_supported(
            claim,
            evidence_ids,
            trace_entries,
            predicate_normalizer,
            subject_normalizer,
        )
    if claim_type == "ranking":
        if all(
            _record_matches(
                claim,
                record_index.get(evidence_id),
                predicate_normalizer,
                subject_normalizer,
            )
            for evidence_id in evidence_ids
        ):
            return True
        return _ranking_matches(
            claim,
            evidence_ids,
            record_index,
            predicate_normalizer,
            subject_normalizer,
        )
    return all(
        _record_matches(
            claim,
            record_index.get(evidence_id),
            predicate_normalizer,
            subject_normalizer,
        )
        for evidence_id in evidence_ids
    )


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
    trace_entries = _load_trace(trace)
    retrieved_ids = _retrieved_record_ids(trace_entries)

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
                if not _claim_supported(
                    raw_claim,
                    claim_type,
                    evidence_ids,
                    trace_entries,
                    record_index,
                    predicate_normalizer,
                    subject_normalizer,
                ):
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
