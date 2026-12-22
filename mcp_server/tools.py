"""Tool implementations over the pinned snapshot.

Every public method returns a JSON-serializable dict with a ``status`` and
``record_ids``, and appends one trace entry through the store.
"""

from __future__ import annotations

from typing import Any

from mcp_server.store import DiseaseData, SnapshotStore

TOOL_NAMES = (
    "search_targets",
    "get_association_evidence",
    "get_tractability",
    "get_safety_liabilities",
    "get_drugs_and_clinical_stage",
    "compare_targets",
    "resolve_identifier",
    "lookup_field_definition",
    "retrieve_passages",
)

TOOL_DESCRIPTIONS = {
    "search_targets": (
        "Search snapshot targets by Ensembl id, approved symbol, approved name or "
        "synonyms. Optional disease filter (slug, name or id)."
    ),
    "get_association_evidence": (
        "Get a target's overall association score and per-datatype/datasource "
        "scores for a disease. With evidence_type, return that datatype score and "
        "distinguish a missing datatype (no_record) from a stored 0.0 value."
    ),
    "get_tractability": (
        "Get tractability records (label, modality, boolean value) for a target "
        "from the snapshot."
    ),
    "get_safety_liabilities": (
        "Get structured safety liabilities for a target plus the record ids of "
        "the related safety-liability passages."
    ),
    "get_drugs_and_clinical_stage": (
        "Get drug and clinical-stage rows for a target, a disease, or both "
        "(intersected by drug id). Rows include maxClinicalStage and drug fields."
    ),
    "compare_targets": (
        "Compare several targets on one named field for a disease. Missing "
        "fields are reported as no_record/None, never as zero; unknown fields "
        "return invalid with the available fields."
    ),
    "resolve_identifier": (
        "Resolve an Ensembl id, approved symbol, name synonym or obsolete "
        "symbol/name to a snapshot target, reporting the matched field and alias."
    ),
    "lookup_field_definition": (
        "Look up a static definition for a snapshot field used by the tools and "
        "evidence questions."
    ),
    "retrieve_passages": (
        "Retrieve snapshot free-text passages (target function, safety liability, "
        "literature evidence) matching a query with BM25-style keyword scoring. "
        "Optionally filter by disease or target."
    ),
}

_KNOWN_DATATYPE_IDS = (
    "animal_model",
    "clinical",
    "genetic_association",
    "genetic_literature",
    "literature",
    "rna_expression",
    "somatic_mutation",
)

_FIELD_DEFINITIONS: dict[str, dict[str, Any]] = {
    "association_score": {
        "description": (
            "Overall Open Targets association score for a target-disease pair "
            "(0 to 1). A higher score means more association evidence in the "
            "snapshot; it is not a probability and not evidence of causality."
        ),
        "snapshot_field": "target.association.score",
        "value_type": "float",
        "notes": "Use compare_targets(field='association_score') to rank targets.",
    },
    "genetic_association": {
        "description": (
            "Association score for the genetic_association datatype (0 to 1); "
            "not a probability and not evidence of causality."
        ),
        "snapshot_field": (
            "target.association.datatypeScores[id='genetic_association'].score"
        ),
        "value_type": "float or null when the target has no such datatype record",
    },
    "literature": {
        "description": (
            "Association score for the literature datatype (0 to 1); not a "
            "probability and not evidence of causality."
        ),
        "snapshot_field": "target.association.datatypeScores[id='literature'].score",
        "value_type": "float or null when the target has no such datatype record",
    },
    "clinical": {
        "description": (
            "Association score for the clinical datatype (0 to 1); not a "
            "probability and not evidence of causality."
        ),
        "snapshot_field": "target.association.datatypeScores[id='clinical'].score",
        "value_type": "float or null when the target has no such datatype record",
    },
    "animal_model": {
        "description": "Association score for the animal_model datatype (0 to 1).",
        "snapshot_field": "target.association.datatypeScores[id='animal_model'].score",
        "value_type": "float or null when absent",
    },
    "genetic_literature": {
        "description": (
            "Association score for the genetic_literature datatype (0 to 1)."
        ),
        "snapshot_field": (
            "target.association.datatypeScores[id='genetic_literature'].score"
        ),
        "value_type": "float or null when absent",
    },
    "rna_expression": {
        "description": "Association score for the rna_expression datatype (0 to 1).",
        "snapshot_field": "target.association.datatypeScores[id='rna_expression'].score",
        "value_type": "float or null when absent",
    },
    "somatic_mutation": {
        "description": "Association score for the somatic_mutation datatype (0 to 1).",
        "snapshot_field": (
            "target.association.datatypeScores[id='somatic_mutation'].score"
        ),
        "value_type": "float or null when absent",
    },
    "literature_evidence_available": {
        "description": (
            "Number of literature evidence records available in Open Targets for "
            "the target-disease pair. The snapshot stores only a capped sample of "
            "rows; availableCount is the full count."
        ),
        "snapshot_field": "target.literatureEvidence.availableCount",
        "value_type": "int",
    },
    "literature_evidence_count": {
        "description": (
            "Alias for literature_evidence_available: available literature record "
            "count for the target-disease pair."
        ),
        "snapshot_field": "target.literatureEvidence.availableCount",
        "value_type": "int",
    },
    "safety_liability_count": {
        "description": "Number of safety liability records stored on the target.",
        "snapshot_field": "len(target.safetyLiabilities)",
        "value_type": "int",
    },
    "drug_count": {
        "description": (
            "Number of drug/clinical candidate rows stored for the target in "
            "target.drugAndClinicalCandidates."
        ),
        "snapshot_field": "target.drugAndClinicalCandidates.count",
        "value_type": "int",
    },
    "maxClinicalStage": {
        "description": (
            "Maximum clinical stage for a drug row (for example APPROVAL, "
            "PHASE_4, PHASE_3, PHASE_2 or PHASE_1_2)."
        ),
        "snapshot_field": "row.maxClinicalStage",
        "value_type": "string",
    },
    "tractability": {
        "description": (
            "Tractability records for a target: label, modality (for example SM "
            "or AB) and boolean value."
        ),
        "snapshot_field": "target.tractability[]",
        "value_type": "list of {label, modality, value}",
    },
    "safetyLiabilities": {
        "description": (
            "Structured target safety liabilities: event, datasource, literature, "
            "effects, studies and biosamples. Related free-text passages are "
            "safety_liability passages."
        ),
        "snapshot_field": "target.safetyLiabilities[]",
        "value_type": "list of objects",
    },
    "drugAndClinicalCandidates": {
        "description": (
            "Target drug and clinical candidate rows with row id, maxClinicalStage "
            "and nested drug fields."
        ),
        "snapshot_field": "target.drugAndClinicalCandidates",
        "value_type": "object with count and rows",
    },
    "literatureEvidence": {
        "description": (
            "Capped literature evidence rows plus the full availableCount and "
            "fetchedCount for a target-disease pair."
        ),
        "snapshot_field": "target.literatureEvidence",
        "value_type": "object with availableCount, fetchedCount and rows",
    },
    "association": {
        "description": (
            "Association record for a target-disease pair: overall score, score "
            "band, datatypeScores and datasourceScores."
        ),
        "snapshot_field": "target.association",
        "value_type": "object",
    },
    "approvedSymbol": {
        "description": "Current approved gene symbol for the target.",
        "snapshot_field": "target.approvedSymbol",
        "value_type": "string",
    },
    "approvedName": {
        "description": "Current approved gene name for the target.",
        "snapshot_field": "target.approvedName",
        "value_type": "string",
    },
    "obsoleteSymbols": {
        "description": (
            "Previous gene symbols recorded for the target, each with a label and "
            "source; resolve_identifier matches these aliases."
        ),
        "snapshot_field": "target.obsoleteSymbols[]",
        "value_type": "list of {label, source}",
    },
}

_FIELD_DEFINITION_LOOKUP = {
    name.casefold(): name for name in _FIELD_DEFINITIONS
}


def _disease_info(disease: DiseaseData) -> dict[str, Any]:
    return {
        "id": disease.id,
        "slug": disease.slug,
        "name": disease.name,
        "config_name": disease.config_name,
    }


def _target_summary(target: dict[str, Any]) -> dict[str, Any]:
    return {
        "target_id": target.get("id"),
        "approvedSymbol": target.get("approvedSymbol"),
        "approvedName": target.get("approvedName"),
    }


class SnapshotTools:
    """Implementations of the nine snapshot tools with shared trace logging."""

    def __init__(self, store: SnapshotStore) -> None:
        self.store = store

    # ------------------------------------------------------------------
    # Response / trace helper
    # ------------------------------------------------------------------
    def _finalize(
        self,
        tool: str,
        arguments: dict[str, Any],
        response: dict[str, Any],
        *,
        result_count: int,
    ) -> dict[str, Any]:
        raw_record_ids = response.get("record_ids") or []
        record_ids: list[str] = []
        seen: set[str] = set()
        for record_id in raw_record_ids:
            if isinstance(record_id, str) and record_id and record_id not in seen:
                seen.add(record_id)
                record_ids.append(record_id)
        response["record_ids"] = record_ids
        status = response.get("status")
        if not isinstance(status, str) or not status:
            status = "ok"
            response["status"] = status
        response["result_count"] = result_count
        self.store.log_trace(
            tool=tool,
            arguments=arguments,
            status=status,
            record_ids=record_ids,
            result_count=result_count,
        )
        return response

    # ------------------------------------------------------------------
    # 1. search_targets
    # ------------------------------------------------------------------
    def search_targets(
        self,
        query: str,
        disease: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Search target ids, symbols, names and synonyms."""

        arguments = {"query": query, "disease": disease, "limit": limit}
        if not isinstance(query, str) or not query.strip():
            return self._finalize(
                "search_targets",
                arguments,
                {
                    "status": "invalid",
                    "error": "query must be a non-empty string",
                    "results": [],
                    "record_ids": [],
                },
                result_count=0,
            )
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            return self._finalize(
                "search_targets",
                arguments,
                {
                    "status": "invalid",
                    "error": "limit must be a positive integer",
                    "results": [],
                    "record_ids": [],
                },
                result_count=0,
            )

        disease_data: DiseaseData | None = None
        if disease is not None:
            disease_data = self.store.resolve_disease(disease)
            if disease_data is None:
                return self._finalize(
                    "search_targets",
                    arguments,
                    {
                        "status": "not_found",
                        "error": f"unknown disease: {disease}",
                        "results": [],
                        "record_ids": [],
                    },
                    result_count=0,
                )

        matches = self.store.search_targets(
            query,
            disease_slug=disease_data.slug if disease_data is not None else None,
            limit=limit,
        )
        results = [
            {
                "record_id": match["target_id"],
                "target_id": match["target_id"],
                "approvedSymbol": match["approvedSymbol"],
                "approvedName": match["approvedName"],
                "matched_field": match["matched_field"],
                "matched_alias": match["matched_alias"],
                "diseases": match["diseases"],
            }
            for match in matches
        ]
        response: dict[str, Any] = {
            "status": "ok" if results else "no_record",
            "query": query.strip(),
            "results": results,
            "record_ids": [row["record_id"] for row in results],
        }
        if disease_data is not None:
            response["disease"] = _disease_info(disease_data)
        return self._finalize(
            "search_targets",
            arguments,
            response,
            result_count=len(results),
        )

    # ------------------------------------------------------------------
    # 2. get_association_evidence
    # ------------------------------------------------------------------
    def get_association_evidence(
        self,
        target: str,
        disease: str,
        evidence_type: str | None = None,
    ) -> dict[str, Any]:
        """Return overall and per-datatype/datasource association evidence."""

        arguments = {
            "target": target,
            "disease": disease,
            "evidence_type": evidence_type,
        }
        disease_data = self.store.resolve_disease(disease)
        if disease_data is None:
            return self._finalize(
                "get_association_evidence",
                arguments,
                {
                    "status": "not_found",
                    "error": f"unknown disease: {disease}",
                    "target": target,
                    "disease": disease,
                    "record_ids": [],
                },
                result_count=0,
            )
        match = self.store.resolve_target(target, disease_slug=disease_data.slug)
        if match is None:
            return self._finalize(
                "get_association_evidence",
                arguments,
                {
                    "status": "not_found",
                    "error": f"unknown target: {target}",
                    "target": target,
                    "disease": _disease_info(disease_data),
                    "record_ids": [],
                },
                result_count=0,
            )

        target_record = match["target"]
        target_id = str(target_record["id"])
        base = {
            "target": target,
            **_target_summary(target_record),
            "record_id": target_id,
            "disease": _disease_info(disease_data),
        }
        association = target_record.get("association")
        if not isinstance(association, dict):
            return self._finalize(
                "get_association_evidence",
                arguments,
                {
                    **base,
                    "status": "no_record",
                    "score": None,
                    "band": None,
                    "datatypeScores": [],
                    "datasourceScores": [],
                    "record_ids": [],
                },
                result_count=0,
            )

        datatype_scores = [
            dict(item)
            for item in (association.get("datatypeScores") or [])
            if isinstance(item, dict)
        ]
        datasource_scores = [
            dict(item)
            for item in (association.get("datasourceScores") or [])
            if isinstance(item, dict)
        ]
        response: dict[str, Any] = {
            **base,
            "status": "ok",
            "score": association.get("score"),
            "band": association.get("band"),
            "datatypeScores": datatype_scores,
            "datasourceScores": datasource_scores,
            "record_ids": [target_id],
        }

        if evidence_type is not None:
            requested = evidence_type.strip() if isinstance(evidence_type, str) else ""
            response["evidence_type"] = requested
            if not requested:
                response["status"] = "no_record"
                response["datatype_score"] = None
            else:
                matched = next(
                    (
                        item
                        for item in datatype_scores
                        if str(item.get("id", "")).casefold() == requested.casefold()
                    ),
                    None,
                )
                if matched is None:
                    response["status"] = "no_record"
                    response["datatype_score"] = None
                else:
                    response["status"] = "ok"
                    response["evidence_type"] = matched.get("id")
                    response["datatype_score"] = matched.get("score")
        return self._finalize(
            "get_association_evidence",
            arguments,
            response,
            result_count=1,
        )

    # ------------------------------------------------------------------
    # 3. get_tractability
    # ------------------------------------------------------------------
    def get_tractability(self, target: str) -> dict[str, Any]:
        """Return tractability records for a target."""

        arguments = {"target": target}
        match = self.store.resolve_target(target)
        if match is None:
            return self._finalize(
                "get_tractability",
                arguments,
                {
                    "status": "not_found",
                    "error": f"unknown target: {target}",
                    "target": target,
                    "record_ids": [],
                },
                result_count=0,
            )
        target_record = match["target"]
        target_id = str(target_record["id"])
        records = [
            dict(item)
            for item in (target_record.get("tractability") or [])
            if isinstance(item, dict)
        ]
        base = {
            "target": target,
            **_target_summary(target_record),
            "record_id": target_id,
            "disease": _disease_info(self.store.diseases[match["disease_slug"]]),
        }
        if not records:
            return self._finalize(
                "get_tractability",
                arguments,
                {
                    **base,
                    "status": "no_record",
                    "records": [],
                    "record_ids": [],
                },
                result_count=0,
            )
        return self._finalize(
            "get_tractability",
            arguments,
            {
                **base,
                "status": "ok",
                "records": records,
                "record_ids": [target_id],
            },
            result_count=len(records),
        )

    # ------------------------------------------------------------------
    # 4. get_safety_liabilities
    # ------------------------------------------------------------------
    def get_safety_liabilities(self, target: str) -> dict[str, Any]:
        """Return structured safety liabilities and related passage record ids."""

        arguments = {"target": target}
        match = self.store.resolve_target(target)
        if match is None:
            return self._finalize(
                "get_safety_liabilities",
                arguments,
                {
                    "status": "not_found",
                    "error": f"unknown target: {target}",
                    "target": target,
                    "record_ids": [],
                },
                result_count=0,
            )
        target_record = match["target"]
        target_id = str(target_record["id"])
        disease_slug = match["disease_slug"]
        raw_liabilities = target_record.get("safetyLiabilities") or []
        liabilities: list[dict[str, Any]] = []
        passage_ids: list[str] = []
        if isinstance(raw_liabilities, list):
            for index, liability in enumerate(raw_liabilities):
                if not isinstance(liability, dict):
                    continue
                row = dict(liability)
                passage_id = self.store.safety_passage_id(
                    disease_slug,
                    target_id,
                    index,
                )
                if passage_id is not None:
                    row["record_id"] = passage_id
                    if passage_id not in passage_ids:
                        passage_ids.append(passage_id)
                liabilities.append(row)

        base = {
            "target": target,
            **_target_summary(target_record),
            "record_id": target_id,
            "disease": _disease_info(self.store.diseases[disease_slug]),
        }
        if not liabilities:
            return self._finalize(
                "get_safety_liabilities",
                arguments,
                {
                    **base,
                    "status": "no_record",
                    "liabilities": [],
                    "passage_record_ids": [],
                    "record_ids": [],
                },
                result_count=0,
            )
        record_ids = [target_id, *passage_ids]
        return self._finalize(
            "get_safety_liabilities",
            arguments,
            {
                **base,
                "status": "ok",
                "liabilities": liabilities,
                "passage_record_ids": passage_ids,
                "record_ids": record_ids,
            },
            result_count=len(liabilities),
        )

    # ------------------------------------------------------------------
    # 5. get_drugs_and_clinical_stage
    # ------------------------------------------------------------------
    @staticmethod
    def _copy_drug_row(row: dict[str, Any]) -> dict[str, Any]:
        copied = dict(row)
        row_id = row.get("id")
        if isinstance(row_id, str) and row_id:
            copied["record_id"] = row_id
        return copied

    def get_drugs_and_clinical_stage(
        self,
        target: str | None = None,
        disease: str | None = None,
    ) -> dict[str, Any]:
        """Return target drug rows, disease drug rows or their intersection."""

        arguments = {"target": target, "disease": disease}
        has_target = isinstance(target, str) and bool(target.strip())
        has_disease = isinstance(disease, str) and bool(disease.strip())
        if not has_target and not has_disease:
            return self._finalize(
                "get_drugs_and_clinical_stage",
                arguments,
                {
                    "status": "invalid",
                    "error": "at least one of target or disease is required",
                    "rows": [],
                    "record_ids": [],
                },
                result_count=0,
            )

        disease_data: DiseaseData | None = None
        if has_disease:
            disease_data = self.store.resolve_disease(disease)
            if disease_data is None:
                return self._finalize(
                    "get_drugs_and_clinical_stage",
                    arguments,
                    {
                        "status": "not_found",
                        "error": f"unknown disease: {disease}",
                        "rows": [],
                        "record_ids": [],
                    },
                    result_count=0,
                )

        match: dict[str, Any] | None = None
        target_record: dict[str, Any] | None = None
        if has_target:
            if disease_data is not None:
                match = self.store.resolve_target(
                    target,
                    disease_slug=disease_data.slug,
                )
            else:
                match = self.store.resolve_target(target)
            if match is None:
                return self._finalize(
                    "get_drugs_and_clinical_stage",
                    arguments,
                    {
                        "status": "not_found",
                        "error": f"unknown target: {target}",
                        "target": target,
                        "rows": [],
                        "record_ids": [],
                    },
                    result_count=0,
                )
            target_record = match["target"]

        if target_record is not None and disease_data is None:
            target_disease = self.store.diseases[match["disease_slug"]]
            candidates = target_record.get("drugAndClinicalCandidates")
            raw_rows = (
                candidates.get("rows")
                if isinstance(candidates, dict)
                else None
            )
            rows = [
                self._copy_drug_row(row)
                for row in (raw_rows if isinstance(raw_rows, list) else [])
                if isinstance(row, dict)
            ]
            target_id = str(target_record["id"])
            record_ids = [target_id] + [
                row["record_id"] for row in rows if isinstance(row.get("record_id"), str)
            ]
            base: dict[str, Any] = {
                "target": target,
                **_target_summary(target_record),
                "disease": _disease_info(target_disease),
            }
            if not rows:
                return self._finalize(
                    "get_drugs_and_clinical_stage",
                    arguments,
                    {
                        **base,
                        "status": "no_record",
                        "rows": [],
                        "record_ids": [],
                    },
                    result_count=0,
                )
            return self._finalize(
                "get_drugs_and_clinical_stage",
                arguments,
                {
                    **base,
                    "status": "ok",
                    "rows": rows,
                    "record_ids": record_ids,
                },
                result_count=len(rows),
            )

        if target_record is None and disease_data is not None:
            rows = [
                self._copy_drug_row(row)
                for row in disease_data.clinical_rows
                if isinstance(row, dict)
            ]
            record_ids = [
                row["record_id"] for row in rows if isinstance(row.get("record_id"), str)
            ]
            base = {"disease": _disease_info(disease_data)}
            if not rows:
                return self._finalize(
                    "get_drugs_and_clinical_stage",
                    arguments,
                    {
                        **base,
                        "status": "no_record",
                        "rows": [],
                        "record_ids": [],
                    },
                    result_count=0,
                )
            return self._finalize(
                "get_drugs_and_clinical_stage",
                arguments,
                {
                    **base,
                    "status": "ok",
                    "rows": rows,
                    "record_ids": record_ids,
                },
                result_count=len(rows),
            )

        # Both target and disease given: intersect target rows with disease rows
        # by drug id. The branches above guarantee both are present here.
        disease_by_drug: dict[str, dict[str, Any]] = {}
        for row in disease_data.clinical_rows:
            if not isinstance(row, dict):
                continue
            drug = row.get("drug")
            if not isinstance(drug, dict):
                continue
            drug_id = drug.get("id")
            if isinstance(drug_id, str) and drug_id and drug_id not in disease_by_drug:
                disease_by_drug[drug_id] = row

        candidates = target_record.get("drugAndClinicalCandidates")
        raw_rows = candidates.get("rows") if isinstance(candidates, dict) else None
        rows = []
        for raw_row in raw_rows if isinstance(raw_rows, list) else []:
            if not isinstance(raw_row, dict):
                continue
            drug = raw_row.get("drug")
            if not isinstance(drug, dict):
                continue
            drug_id = drug.get("id")
            if not isinstance(drug_id, str) or drug_id not in disease_by_drug:
                continue
            disease_row = disease_by_drug[drug_id]
            row = self._copy_drug_row(raw_row)
            disease_row_id = disease_row.get("id")
            if isinstance(disease_row_id, str) and disease_row_id:
                row["disease_record_id"] = disease_row_id
            row["disease_maxClinicalStage"] = disease_row.get("maxClinicalStage")
            rows.append(row)

        target_id = str(target_record["id"])
        record_ids = [target_id]
        for row in rows:
            for key in ("record_id", "disease_record_id"):
                value = row.get(key)
                if isinstance(value, str) and value:
                    record_ids.append(value)
        base = {
            "target": target,
            **_target_summary(target_record),
            "disease": _disease_info(disease_data),
        }
        if not rows:
            return self._finalize(
                "get_drugs_and_clinical_stage",
                arguments,
                {
                    **base,
                    "status": "no_record",
                    "rows": [],
                    "record_ids": [],
                },
                result_count=0,
            )
        return self._finalize(
            "get_drugs_and_clinical_stage",
            arguments,
            {
                **base,
                "status": "ok",
                "rows": rows,
                "record_ids": record_ids,
            },
            result_count=len(rows),
        )

    # ------------------------------------------------------------------
    # 6. compare_targets
    # ------------------------------------------------------------------
    def _available_comparison_fields(self) -> list[str]:
        datatypes = set(_KNOWN_DATATYPE_IDS)
        for disease in self.store.diseases.values():
            for target in disease.targets:
                association = target.get("association")
                if not isinstance(association, dict):
                    continue
                for item in association.get("datatypeScores") or []:
                    if not isinstance(item, dict):
                        continue
                    datatype_id = item.get("id")
                    if isinstance(datatype_id, str) and datatype_id:
                        datatypes.add(datatype_id)
        return [
            "association_score",
            *sorted(datatypes),
            "literature_evidence_available",
            "safety_liability_count",
            "drug_count",
        ]

    @staticmethod
    def _extract_comparison_value(
        target_record: dict[str, Any],
        field: str,
        datatype_ids: set[str],
    ) -> Any | None:
        association = target_record.get("association")
        if field == "association_score":
            if isinstance(association, dict):
                score = association.get("score")
                if score is not None:
                    return score
            return None
        if field in datatype_ids:
            if not isinstance(association, dict):
                return None
            for item in association.get("datatypeScores") or []:
                if (
                    isinstance(item, dict)
                    and str(item.get("id", "")).casefold() == field.casefold()
                ):
                    score = item.get("score")
                    if score is not None:
                        return score
                    return None
            return None
        if field == "literature_evidence_available":
            literature = target_record.get("literatureEvidence")
            if isinstance(literature, dict):
                available = literature.get("availableCount")
                if available is not None:
                    return available
            return None
        if field == "safety_liability_count":
            if "safetyLiabilities" not in target_record:
                return None
            liabilities = target_record.get("safetyLiabilities")
            if isinstance(liabilities, list):
                return len(liabilities)
            return None
        if field == "drug_count":
            candidates = target_record.get("drugAndClinicalCandidates")
            if not isinstance(candidates, dict):
                return None
            count = candidates.get("count")
            if count is not None:
                return count
            rows = candidates.get("rows")
            if isinstance(rows, list):
                return len(rows)
            return None
        return None

    def compare_targets(
        self,
        targets: list[str],
        field: str,
        disease: str,
    ) -> dict[str, Any]:
        """Compare targets on a named snapshot field for one disease."""

        if isinstance(targets, str):
            target_list = [part.strip() for part in targets.split(",") if part.strip()]
        elif isinstance(targets, (list, tuple)):
            target_list = [
                item.strip()
                for item in targets
                if isinstance(item, str) and item.strip()
            ]
        else:
            target_list = []
        arguments = {"targets": target_list, "field": field, "disease": disease}

        if not target_list:
            return self._finalize(
                "compare_targets",
                arguments,
                {
                    "status": "invalid",
                    "error": "targets must be a non-empty list of identifiers",
                    "results": [],
                    "record_ids": [],
                },
                result_count=0,
            )

        disease_data = self.store.resolve_disease(disease)
        if disease_data is None:
            return self._finalize(
                "compare_targets",
                arguments,
                {
                    "status": "not_found",
                    "error": f"unknown disease: {disease}",
                    "results": [],
                    "record_ids": [],
                },
                result_count=0,
            )

        available_fields = self._available_comparison_fields()
        lookup = {name.casefold(): name for name in available_fields}
        requested_field = field.strip() if isinstance(field, str) else ""
        canonical_field = lookup.get(requested_field.casefold())
        if canonical_field is None:
            return self._finalize(
                "compare_targets",
                arguments,
                {
                    "status": "invalid",
                    "error": f"unknown field: {field}",
                    "field": requested_field,
                    "available_fields": available_fields,
                    "disease": _disease_info(disease_data),
                    "results": [],
                    "record_ids": [],
                },
                result_count=0,
            )

        datatype_ids = set(_KNOWN_DATATYPE_IDS)
        for name in available_fields:
            if name not in {
                "association_score",
                "literature_evidence_available",
                "safety_liability_count",
                "drug_count",
            }:
                datatype_ids.add(name)

        results: list[dict[str, Any]] = []
        for identifier in target_list:
            match = self.store.resolve_target(
                identifier,
                disease_slug=disease_data.slug,
            )
            if match is None:
                results.append(
                    {
                        "target": identifier,
                        "target_id": None,
                        "approvedSymbol": None,
                        "value": None,
                        "status": "not_found",
                        "record_id": None,
                    }
                )
                continue
            target_record = match["target"]
            target_id = str(target_record["id"])
            value = self._extract_comparison_value(
                target_record,
                canonical_field,
                datatype_ids,
            )
            if value is None:
                results.append(
                    {
                        "target": identifier,
                        "target_id": target_id,
                        "approvedSymbol": target_record.get("approvedSymbol"),
                        "value": None,
                        "status": "no_record",
                        "record_id": None,
                    }
                )
            else:
                results.append(
                    {
                        "target": identifier,
                        "target_id": target_id,
                        "approvedSymbol": target_record.get("approvedSymbol"),
                        "value": value,
                        "status": "ok",
                        "record_id": target_id,
                    }
                )

        if all(row["status"] == "not_found" for row in results):
            overall_status = "not_found"
        elif any(row["status"] == "ok" for row in results):
            overall_status = "ok"
        else:
            overall_status = "no_record"
        record_ids = [
            row["record_id"]
            for row in results
            if isinstance(row.get("record_id"), str)
        ]
        return self._finalize(
            "compare_targets",
            arguments,
            {
                "status": overall_status,
                "field": canonical_field,
                "available_fields": available_fields,
                "disease": _disease_info(disease_data),
                "results": results,
                "record_ids": record_ids,
            },
            result_count=len(results),
        )

    # ------------------------------------------------------------------
    # 7. resolve_identifier
    # ------------------------------------------------------------------
    def resolve_identifier(self, identifier: str) -> dict[str, Any]:
        """Resolve a target identifier or alias."""

        arguments = {"identifier": identifier}
        match = self.store.resolve_target(identifier)
        if match is None:
            return self._finalize(
                "resolve_identifier",
                arguments,
                {
                    "status": "not_found",
                    "identifier": identifier,
                    "record_id": None,
                    "target_id": None,
                    "approvedSymbol": None,
                    "record_ids": [],
                },
                result_count=0,
            )
        target = match["target"]
        target_id = str(target["id"])
        return self._finalize(
            "resolve_identifier",
            arguments,
            {
                "status": "ok",
                "identifier": identifier,
                "record_id": target_id,
                "target_id": target_id,
                "approvedSymbol": target.get("approvedSymbol"),
                "approvedName": target.get("approvedName"),
                "matched_field": match["matched_field"],
                "matched_alias": match["matched_alias"],
                "matched_source": match["matched_source"],
                "diseases": match["diseases"],
                "disease": _disease_info(
                    self.store.diseases[match["disease_slug"]]
                ),
                "record_ids": [target_id],
            },
            result_count=1,
        )

    # ------------------------------------------------------------------
    # 8. lookup_field_definition
    # ------------------------------------------------------------------
    def lookup_field_definition(self, field_name: str) -> dict[str, Any]:
        """Return a static definition for a snapshot field."""

        arguments = {"field_name": field_name}
        lookup_key = field_name.strip().casefold() if isinstance(field_name, str) else ""
        canonical = _FIELD_DEFINITION_LOOKUP.get(lookup_key)
        if canonical is None:
            return self._finalize(
                "lookup_field_definition",
                arguments,
                {
                    "status": "no_record",
                    "field_name": field_name,
                    "record_id": None,
                    "definition": None,
                    "record_ids": [],
                },
                result_count=0,
            )
        record_id = f"field_definition:{canonical}"
        definition = {"name": canonical, **_FIELD_DEFINITIONS[canonical]}
        return self._finalize(
            "lookup_field_definition",
            arguments,
            {
                "status": "ok",
                "field_name": canonical,
                "record_id": record_id,
                "definition": definition,
                "record_ids": [record_id],
            },
            result_count=1,
        )

    # ------------------------------------------------------------------
    # 9. retrieve_passages
    # ------------------------------------------------------------------
    def retrieve_passages(
        self,
        query: str,
        disease: str | None = None,
        target: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Retrieve free-text snapshot passages matching a query."""

        arguments = {
            "query": query,
            "disease": disease,
            "target": target,
            "limit": limit,
        }
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            return self._finalize(
                "retrieve_passages",
                arguments,
                {
                    "status": "invalid",
                    "error": "limit must be a positive integer",
                    "passages": [],
                    "record_ids": [],
                },
                result_count=0,
            )
        if not isinstance(query, str) or not query.strip():
            return self._finalize(
                "retrieve_passages",
                arguments,
                {
                    "status": "no_record",
                    "query": query,
                    "passages": [],
                    "record_ids": [],
                },
                result_count=0,
            )

        disease_data: DiseaseData | None = None
        if disease is not None:
            if not isinstance(disease, str) or not disease.strip():
                return self._finalize(
                    "retrieve_passages",
                    arguments,
                    {
                        "status": "not_found",
                        "error": f"unknown disease: {disease}",
                        "passages": [],
                        "record_ids": [],
                    },
                    result_count=0,
                )
            disease_data = self.store.resolve_disease(disease)
            if disease_data is None:
                return self._finalize(
                    "retrieve_passages",
                    arguments,
                    {
                        "status": "not_found",
                        "error": f"unknown disease: {disease}",
                        "passages": [],
                        "record_ids": [],
                    },
                    result_count=0,
                )

        target_match: dict[str, Any] | None = None
        if target is not None:
            if not isinstance(target, str) or not target.strip():
                return self._finalize(
                    "retrieve_passages",
                    arguments,
                    {
                        "status": "not_found",
                        "error": f"unknown target: {target}",
                        "passages": [],
                        "record_ids": [],
                    },
                    result_count=0,
                )
            if disease_data is not None:
                target_match = self.store.resolve_target(
                    target,
                    disease_slug=disease_data.slug,
                )
            else:
                target_match = self.store.resolve_target(target)
            if target_match is None:
                return self._finalize(
                    "retrieve_passages",
                    arguments,
                    {
                        "status": "not_found",
                        "error": f"unknown target: {target}",
                        "passages": [],
                        "record_ids": [],
                    },
                    result_count=0,
                )

        passages = self.store.retrieve_passages(
            query,
            disease_slug=disease_data.slug if disease_data is not None else None,
            target_id=(
                str(target_match["target_id"])
                if target_match is not None
                else None
            ),
            limit=limit,
        )
        response: dict[str, Any] = {
            "status": "ok" if passages else "no_record",
            "query": query,
            "passages": passages,
            "record_ids": [
                passage["record_id"]
                for passage in passages
                if isinstance(passage.get("record_id"), str)
            ],
        }
        filters: dict[str, Any] = {}
        if disease_data is not None:
            filters["disease"] = _disease_info(disease_data)
        if target_match is not None:
            filters["target"] = {
                **_target_summary(target_match["target"]),
                "record_id": target_match["target_id"],
            }
        if filters:
            response["filters"] = filters
        return self._finalize(
            "retrieve_passages",
            arguments,
            response,
            result_count=len(passages),
        )
