"""Build claim-like record indexes from snapshot targets for auditing answers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from mcp_server.store import SnapshotStore
from mcp_server.tools import _FIELD_DEFINITIONS


def _norm_str(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().casefold()
    return value


def _numeric_value(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _id_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, (list, tuple)):
        return [item for item in raw if isinstance(item, str) and item]
    return []


def _expected_claims(question: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    expected = question.get("expected_answer")
    if not isinstance(expected, Mapping):
        return []
    claims = expected.get("claims")
    if not isinstance(claims, (list, tuple)):
        return []
    return [claim for claim in claims if isinstance(claim, Mapping)]


def _target_symbol(target: Mapping[str, Any]) -> str | None:
    symbol = target.get("approvedSymbol")
    if isinstance(symbol, str) and symbol:
        return symbol
    return None


def _datatype_score(target: Mapping[str, Any], evidence_type: str) -> float | None:
    association = target.get("association")
    if not isinstance(association, Mapping):
        return None
    entries = association.get("datatypeScores")
    if not isinstance(entries, (list, tuple)):
        return None
    wanted = evidence_type.strip().casefold()
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        entry_id = entry.get("id")
        if not isinstance(entry_id, str) or entry_id.strip().casefold() != wanted:
            continue
        score = _numeric_value(entry.get("score"))
        if score is not None:
            return score
    return None


def _field_definition_record(
    field_name: str, definition: Mapping[str, Any]
) -> dict[str, Any] | None:
    description = definition.get("description")
    if not isinstance(description, str) or not description.strip():
        return None
    return {
        "type": "field_definition",
        "subject": field_name,
        "predicate": "field_definition",
        "object": description.strip().rstrip("."),
        "description": description,
        "snapshot_field": definition.get("snapshot_field"),
        "value_type": definition.get("value_type"),
    }


def _target_records(target: Mapping[str, Any]) -> list[dict[str, Any]]:
    symbol = _target_symbol(target)
    if symbol is None:
        return []
    records: list[dict[str, Any]] = []

    association = target.get("association")
    if isinstance(association, Mapping):
        datatypes_present: set[str] = set()
        entries = association.get("datatypeScores")
        if isinstance(entries, (list, tuple)):
            for entry in entries:
                if not isinstance(entry, Mapping):
                    continue
                datatype = entry.get("id")
                score = _numeric_value(entry.get("score"))
                if isinstance(datatype, str) and datatype and score is not None:
                    datatypes_present.add(datatype)
                    records.append(
                        {
                            "type": "association_score",
                            "subject": symbol,
                            "predicate": datatype,
                            "object": score,
                        }
                    )
        if datatypes_present:
            records.append(
                {
                    "type": "association_score",
                    "subject": symbol,
                    "predicate": "datatypeScores present",
                    "object": sorted(datatypes_present),
                }
            )
        overall = _numeric_value(association.get("score"))
        if overall is not None:
            records.append(
                {
                    "type": "association_score",
                    "subject": symbol,
                    "predicate": "association_score",
                    "object": overall,
                }
            )
        datasources = association.get("datasourceScores")
        if isinstance(datasources, (list, tuple)):
            for entry in datasources:
                if not isinstance(entry, Mapping):
                    continue
                datasource = entry.get("id")
                score = _numeric_value(entry.get("score"))
                if isinstance(datasource, str) and datasource and score is not None:
                    records.append(
                        {
                            "type": "association_score",
                            "subject": symbol,
                            "predicate": f"datasource_score:{datasource}",
                            "object": score,
                        }
                    )

    tractability = target.get("tractability")
    if isinstance(tractability, (list, tuple)):
        for entry in tractability:
            if not isinstance(entry, Mapping):
                continue
            modality = entry.get("modality")
            label = entry.get("label")
            if (
                not isinstance(modality, str)
                or not modality
                or not isinstance(label, str)
                or not label
            ):
                continue
            records.append(
                {
                    "type": "tractability",
                    "subject": symbol,
                    "predicate": f"tractability:{modality}:{label}",
                    "object": bool(entry.get("value")),
                }
            )

    safety = target.get("safetyLiabilities")
    safety_count = len(safety) if isinstance(safety, (list, tuple)) else 0
    records.append(
        {
            "type": "safety_liability_count",
            "subject": symbol,
            "predicate": "safety_liability_count",
            "object": safety_count,
        }
    )
    return records


def _expected_stages(claims: list[Mapping[str, Any]]) -> set[str]:
    prefix = "has_clinical_stage:"
    stages: set[str] = set()
    for claim in claims:
        predicate = claim.get("predicate")
        if not isinstance(predicate, str):
            continue
        stripped = predicate.strip()
        if stripped.casefold().startswith(prefix):
            stage = stripped[len(prefix) :].strip()
            if stage:
                stages.add(stage)
    return stages


def _drug_stage_records(
    target: Mapping[str, Any], expected_stages: set[str]
) -> list[dict[str, Any]]:
    symbol = _target_symbol(target)
    if symbol is None:
        return []
    candidates = target.get("drugAndClinicalCandidates")
    rows = candidates.get("rows") if isinstance(candidates, Mapping) else candidates
    if not isinstance(rows, (list, tuple)):
        rows = []
    present_stages: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        stage = row.get("maxClinicalStage")
        if isinstance(stage, str) and stage:
            present_stages.add(stage)
    stages = sorted(present_stages | expected_stages)
    return [
        {
            "type": "drug_stage_present",
            "subject": symbol,
            "predicate": f"has_clinical_stage:{stage}",
            "object": stage in present_stages,
        }
        for stage in stages
    ]


def _ranking_record(
    claim: Mapping[str, Any],
    targets_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    predicate = claim.get("predicate")
    if not isinstance(predicate, str) or not predicate.strip():
        return None
    scored: list[tuple[float, str]] = []
    seen: set[str] = set()
    for target_id in _id_list(claim.get("evidence_ids")):
        if target_id in seen:
            continue
        seen.add(target_id)
        target = targets_by_id.get(target_id)
        if not isinstance(target, Mapping):
            continue
        symbol = _target_symbol(target)
        score = _datatype_score(target, predicate)
        if symbol is None or score is None:
            continue
        scored.append((score, symbol))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], item[1]))
    return {
        "type": "ranking",
        "subject": "targets",
        "predicate": predicate,
        "object": [symbol for _, symbol in scored],
    }


def build_question_record_index(
    question: Mapping[str, Any], store: SnapshotStore
) -> dict[str, list[dict[str, Any]]]:
    """Return claim-like records keyed by the question's relevant evidence ids."""
    claims = _expected_claims(question)
    evidence_ids: list[str] = []
    seen: set[str] = set()
    for target_id in _id_list(question.get("target_ids")):
        if target_id not in seen:
            seen.add(target_id)
            evidence_ids.append(target_id)
    for claim in claims:
        for target_id in _id_list(claim.get("evidence_ids")):
            if target_id not in seen:
                seen.add(target_id)
                evidence_ids.append(target_id)

    slug = question.get("disease")
    disease = store.diseases.get(slug) if isinstance(slug, str) else None
    targets_by_id: Mapping[str, Mapping[str, Any]] = (
        disease.targets_by_id if disease is not None else {}
    )
    expected_stages = _expected_stages(claims)
    index: dict[str, list[dict[str, Any]]] = {
        target_id: [] for target_id in evidence_ids
    }
    for target_id in evidence_ids:
        target = targets_by_id.get(target_id)
        if not isinstance(target, Mapping):
            continue
        index[target_id].extend(_target_records(target))
        index[target_id].extend(_drug_stage_records(target, expected_stages))

    for claim in claims:
        if _norm_str(claim.get("type")) != "ranking":
            continue
        ranking = _ranking_record(claim, targets_by_id)
        if ranking is None:
            continue
        for target_id in _id_list(claim.get("evidence_ids")):
            index.setdefault(target_id, []).append(ranking)
    for field_name, definition in _FIELD_DEFINITIONS.items():
        if not isinstance(field_name, str) or not isinstance(definition, Mapping):
            continue
        record = _field_definition_record(field_name, definition)
        if record is not None:
            index[f"field_definition:{field_name}"] = [record]
    return index
