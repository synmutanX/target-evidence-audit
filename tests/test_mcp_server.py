"""Offline tests for the snapshot-backed MCP tool server."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from mcp_server.server import create_server
from mcp_server.store import SnapshotStore
from mcp_server.tools import TOOL_NAMES, SnapshotTools

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshot"
EXPECTED_TOOL_NAMES = {
    "search_targets",
    "get_association_evidence",
    "get_tractability",
    "get_safety_liabilities",
    "get_drugs_and_clinical_stage",
    "compare_targets",
    "resolve_identifier",
    "lookup_field_definition",
    "retrieve_passages",
}


@pytest.fixture(scope="module")
def store() -> SnapshotStore:
    return SnapshotStore(SNAPSHOT_DIR)


@pytest.fixture(scope="module")
def tools(store: SnapshotStore) -> SnapshotTools:
    return SnapshotTools(store)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _make_fixture_snapshot(root: Path) -> Path:
    slug = "test-disease"
    disease = {
        "id": "MONDO_TEST",
        "name": "test disease mellitus",
        "slug": slug,
        "config_name": "test disease",
    }
    target_a = {
        "id": "ENSG00000000001",
        "approvedSymbol": "TESTA",
        "approvedName": "test alpha kinase",
        "biotype": "protein_coding",
        "functionDescriptions": ["TESTA regulates glucose sensing in pancreatic beta cells."],
        "obsoleteSymbols": [{"label": "OLD1", "source": "HGNC"}],
        "symbolSynonyms": [{"label": "ALIAS1", "source": "HGNC"}],
        "nameSynonyms": [],
        "obsoleteNames": [],
        "synonyms": [],
        "tractability": [{"label": "Approved Drug", "modality": "SM", "value": True}],
        "safetyLiabilities": [
            {
                "eventId": "HP_0001",
                "event": "dizziness",
                "datasource": "test",
                "literature": "1",
                "url": None,
                "effects": [
                    {
                        "direction": "Inhibition/Decrease/Downregulation",
                        "dosing": "acute",
                    }
                ],
                "studies": [],
                "biosamples": [],
            }
        ],
        "drugAndClinicalCandidates": {
            "count": 1,
            "rows": [
                {
                    "id": "target-drug-1",
                    "maxClinicalStage": "PHASE_2",
                    "drug": {
                        "id": "CHEMBL1",
                        "name": "DRUGONE",
                        "maximumClinicalStage": "APPROVAL",
                        "drugType": "Small molecule",
                    },
                }
            ],
        },
        "association": {
            "score": 0.75,
            "band": "high",
            "datatypeScores": [
                {"id": "genetic_association", "score": 0.0},
                {"id": "literature", "score": 0.4},
            ],
            "datasourceScores": [{"id": "europepmc", "score": 0.4}],
        },
        "literatureEvidence": {"availableCount": 0, "fetchedCount": 0, "rows": []},
    }
    target_b = {
        "id": "ENSG00000000002",
        "approvedSymbol": "TESTB",
        "approvedName": "test beta kinase",
        "biotype": "protein_coding",
        "functionDescriptions": ["TESTB is expressed in liver tissue."],
        "obsoleteSymbols": [],
        "symbolSynonyms": [],
        "nameSynonyms": [],
        "obsoleteNames": [],
        "synonyms": [],
        "tractability": [],
        # Deliberately omit safetyLiabilities to model a missing field.
        "drugAndClinicalCandidates": {"count": 0, "rows": []},
        "association": {
            "score": 0.2,
            "band": "medium",
            "datatypeScores": [{"id": "literature", "score": 0.1}],
            "datasourceScores": [],
        },
        "literatureEvidence": {"availableCount": 5, "fetchedCount": 0, "rows": []},
    }
    passages = [
        {
            "record_id": "target_function:ENSG00000000001:0",
            "kind": "target_function",
            "target_id": "ENSG00000000001",
            "disease_id": "MONDO_TEST",
            "text": "TESTA regulates glucose sensing in pancreatic beta cells.",
            "source": {"field": "Target.functionDescriptions", "index": 0},
        },
        {
            "record_id": "safety_liability:ENSG00000000001:0",
            "kind": "safety_liability",
            "target_id": "ENSG00000000001",
            "disease_id": "MONDO_TEST",
            "text": "dizziness; effect: Inhibition/Decrease/Downregulation, acute",
            "source": {
                "field": "Target.safetyLiabilities",
                "index": 0,
                "eventId": "HP_0001",
                "event": "dizziness",
            },
        },
        {
            "record_id": "literature_evidence:ENSG00000000001:ev1:sentence:0",
            "kind": "literature_evidence",
            "target_id": "ENSG00000000001",
            "disease_id": "MONDO_TEST",
            "text": "TESTA regulates insulin secretion in beta cells.",
            "source": {"field": "Evidence.textMiningSentences", "evidenceId": "ev1"},
        },
        {
            "record_id": "target_function:ENSG00000000002:0",
            "kind": "target_function",
            "target_id": "ENSG00000000002",
            "disease_id": "MONDO_TEST",
            "text": "TESTB is expressed in liver tissue.",
            "source": {"field": "Target.functionDescriptions", "index": 0},
        },
    ]
    clinical_rows = [
        {
            "id": "disease-drug-1",
            "maxClinicalStage": "APPROVAL",
            "drug": {
                "id": "CHEMBL1",
                "name": "DRUGONE",
                "maximumClinicalStage": "APPROVAL",
                "drugType": "Small molecule",
            },
        },
        {
            "id": "disease-drug-2",
            "maxClinicalStage": "PHASE_1",
            "drug": {
                "id": "CHEMBL2",
                "name": "DRUGTWO",
                "maximumClinicalStage": "PHASE_1",
                "drugType": "Small molecule",
            },
        },
    ]

    _write_json(root / "SNAPSHOT.json", {"schema_version": 1, "diseases": {slug: disease}})
    _write_json(
        root / slug / "targets.json",
        {"disease": disease, "selection": {}, "targets": [target_a, target_b]},
    )
    _write_json(
        root / slug / "passages.json",
        {"disease": disease, "passages": passages},
    )
    _write_json(
        root / slug / "clinical_candidates.json",
        {"disease": disease, "count": len(clinical_rows), "rows": clinical_rows},
    )
    return root


@pytest.fixture
def fixture_snapshot(tmp_path: Path) -> Path:
    return _make_fixture_snapshot(tmp_path / "snapshot")


def _collect_strings(value: Any) -> set[str]:
    """Collect string values from response data, excluding top-level record_ids."""

    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "record_ids":
                continue
            found |= _collect_strings(item)
    elif isinstance(value, list):
        for item in value:
            found |= _collect_strings(item)
    elif isinstance(value, str):
        found.add(value)
    return found


def test_snapshot_store_resolves_diseases_and_aliases(store: SnapshotStore) -> None:
    for identifier in (
        "type-2-diabetes",
        "type 2 diabetes",
        "type 2 diabetes mellitus",
        "MONDO_0005148",
    ):
        disease = store.resolve_disease(identifier)
        assert disease is not None
        assert disease.slug == "type-2-diabetes"
        assert disease.id == "MONDO_0005148"

    for identifier in (
        "rheumatoid-arthritis",
        "rheumatoid arthritis",
        "MONDO_0008383",
    ):
        disease = store.resolve_disease(identifier)
        assert disease is not None
        assert disease.slug == "rheumatoid-arthritis"

    assert store.resolve_disease("not a real disease") is None

    mody2 = store.resolve_target("MODY2")
    assert mody2 is not None
    assert mody2["target_id"] == "ENSG00000106633"
    assert mody2["target"]["approvedSymbol"] == "GCK"
    assert mody2["matched_field"] == "obsoleteSymbols"
    assert mody2["matched_alias"] == "MODY2"

    ensembl = store.resolve_target("ENSG00000106633")
    assert ensembl is not None
    assert ensembl["matched_field"] == "id"

    symbol = store.resolve_target("GCK")
    assert symbol is not None
    assert symbol["matched_field"] == "approvedSymbol"
    assert store.resolve_target("NOT_A_REAL_GENE_XYZ") is None


def test_search_targets(tools: SnapshotTools) -> None:
    result = tools.search_targets("MODY2")
    assert result["status"] == "ok"
    assert result["record_ids"] == ["ENSG00000106633"]
    assert result["result_count"] == len(result["results"])
    row = result["results"][0]
    assert row["record_id"] == row["target_id"] == "ENSG00000106633"
    assert row["approvedSymbol"] == "GCK"
    assert row["approvedName"] == "glucokinase"

    by_id = tools.search_targets("ENSG00000187486", disease="type-2-diabetes")
    assert by_id["status"] == "ok"
    assert by_id["results"][0]["approvedSymbol"] == "KCNJ11"

    filtered = tools.search_targets("GCK", disease="rheumatoid-arthritis")
    assert filtered["status"] == "no_record"
    assert filtered["results"] == []
    assert filtered["record_ids"] == []

    unknown_disease = tools.search_targets("GCK", disease="no-such-disease")
    assert unknown_disease["status"] == "not_found"
    assert unknown_disease["record_ids"] == []


def test_get_association_evidence(tools: SnapshotTools) -> None:
    result = tools.get_association_evidence("GCK", "type-2-diabetes")
    assert result["status"] == "ok"
    assert result["record_id"] == "ENSG00000106633"
    assert result["record_ids"] == ["ENSG00000106633"]
    assert isinstance(result["score"], float)
    assert result["datatypeScores"]
    assert result["datasourceScores"]

    typed = tools.get_association_evidence(
        "GCK",
        "type-2-diabetes",
        evidence_type="genetic_association",
    )
    assert typed["status"] == "ok"
    assert isinstance(typed["datatype_score"], float)
    assert typed["datatype_score"] > 0.0

    # HNF1A has no clinical datatype score in this snapshot.
    missing = tools.get_association_evidence(
        "HNF1A",
        "type-2-diabetes",
        evidence_type="clinical",
    )
    assert missing["status"] == "no_record"
    assert missing["datatype_score"] is None
    assert missing["evidence_type"] == "clinical"

    unknown_target = tools.get_association_evidence("NOT_A_GENE", "type-2-diabetes")
    assert unknown_target["status"] == "not_found"
    assert unknown_target["record_ids"] == []

    unknown_disease = tools.get_association_evidence("GCK", "no-such-disease")
    assert unknown_disease["status"] == "not_found"


def test_no_record_versus_zero_with_temp_fixture(fixture_snapshot: Path) -> None:
    store = SnapshotStore(fixture_snapshot)
    tools = SnapshotTools(store)

    zero_score = tools.get_association_evidence(
        "TESTA",
        "test disease",
        evidence_type="genetic_association",
    )
    assert zero_score["status"] == "ok"
    assert zero_score["datatype_score"] == 0.0
    assert isinstance(zero_score["datatype_score"], float)
    assert zero_score["record_ids"] == ["ENSG00000000001"]

    missing_type = tools.get_association_evidence(
        "TESTA",
        "MONDO_TEST",
        evidence_type="clinical",
    )
    assert missing_type["status"] == "no_record"
    assert missing_type["datatype_score"] is None

    comparison = tools.compare_targets(
        ["TESTA", "TESTB"],
        "genetic_association",
        "test-disease",
    )
    assert comparison["status"] == "ok"
    rows = {row["target"]: row for row in comparison["results"]}
    assert rows["TESTA"]["status"] == "ok"
    assert rows["TESTA"]["value"] == 0.0
    assert rows["TESTB"]["status"] == "no_record"
    assert rows["TESTB"]["value"] is None
    assert comparison["record_ids"] == ["ENSG00000000001"]

    safety_comparison = tools.compare_targets(
        ["TESTA", "TESTB"],
        "safety_liability_count",
        "test-disease",
    )
    safety_rows = {row["target"]: row for row in safety_comparison["results"]}
    assert safety_rows["TESTA"]["value"] == 1
    assert safety_rows["TESTB"]["status"] == "no_record"
    assert safety_rows["TESTB"]["value"] is None

    drug_comparison = tools.compare_targets(
        ["TESTA", "TESTB"],
        "drug_count",
        "test-disease",
    )
    drug_rows = {row["target"]: row for row in drug_comparison["results"]}
    assert drug_rows["TESTA"]["value"] == 1
    assert drug_rows["TESTB"]["status"] == "ok"
    assert drug_rows["TESTB"]["value"] == 0

    unknown_field = tools.compare_targets(
        ["TESTA"],
        "not_a_known_field",
        "test-disease",
    )
    assert unknown_field["status"] == "invalid"
    assert unknown_field["record_ids"] == []
    for name in (
        "association_score",
        "genetic_association",
        "literature",
        "literature_evidence_available",
        "safety_liability_count",
        "drug_count",
    ):
        assert name in unknown_field["available_fields"]


def test_fixture_alias_resolution_and_retrieval(fixture_snapshot: Path) -> None:
    tools = SnapshotTools(SnapshotStore(fixture_snapshot))

    obsolete = tools.resolve_identifier("OLD1")
    assert obsolete["status"] == "ok"
    assert obsolete["target_id"] == "ENSG00000000001"
    assert obsolete["approvedSymbol"] == "TESTA"
    assert obsolete["matched_field"] == "obsoleteSymbols"
    assert obsolete["matched_alias"] == "OLD1"

    synonym = tools.resolve_identifier("ALIAS1")
    assert synonym["status"] == "ok"
    assert synonym["matched_field"] == "symbolSynonyms"

    found = tools.retrieve_passages("TESTA insulin secretion beta cells")
    assert found["status"] == "ok"
    assert found["passages"][0]["record_id"] == (
        "literature_evidence:ENSG00000000001:ev1:sentence:0"
    )
    assert found["record_ids"] == [
        passage["record_id"] for passage in found["passages"]
    ]

    absent = tools.retrieve_passages("zzzznonexistentterm")
    assert absent["status"] == "no_record"
    assert absent["passages"] == []
    assert absent["record_ids"] == []


def test_get_tractability(tools: SnapshotTools) -> None:
    result = tools.get_tractability("KCNJ11")
    assert result["status"] == "ok"
    assert result["record_id"] == "ENSG00000187486"
    assert result["record_ids"] == ["ENSG00000187486"]
    assert result["records"]
    assert {"label", "modality", "value"} <= set(result["records"][0])

    # PTPRQ has an empty tractability list in the committed snapshot.
    empty = tools.get_tractability("PTPRQ")
    assert empty["status"] == "no_record"
    assert empty["records"] == []
    assert empty["record_ids"] == []

    unknown = tools.get_tractability("NOT_A_REAL_GENE_XYZ")
    assert unknown["status"] == "not_found"
    assert unknown["record_ids"] == []


def test_get_safety_liabilities(tools: SnapshotTools) -> None:
    result = tools.get_safety_liabilities("KCNJ11")
    assert result["status"] == "ok"
    assert result["record_id"] == "ENSG00000187486"
    assert result["liabilities"]
    assert result["passage_record_ids"]
    assert result["record_ids"][0] == "ENSG00000187486"
    assert set(result["passage_record_ids"]) <= set(result["record_ids"])
    for liability in result["liabilities"]:
        assert "event" in liability
        assert liability["record_id"] in result["record_ids"]

    # GCK has no safety liabilities in the committed snapshot.
    empty = tools.get_safety_liabilities("GCK")
    assert empty["status"] == "no_record"
    assert empty["liabilities"] == []
    assert empty["record_ids"] == []

    unknown = tools.get_safety_liabilities("NOT_A_REAL_GENE_XYZ")
    assert unknown["status"] == "not_found"
    assert unknown["record_ids"] == []


def test_get_drugs_and_clinical_stage(tools: SnapshotTools) -> None:
    target_only = tools.get_drugs_and_clinical_stage(target="KCNJ11")
    assert target_only["status"] == "ok"
    assert target_only["rows"]
    assert target_only["record_ids"][0] == "ENSG00000187486"
    for row in target_only["rows"]:
        assert row["maxClinicalStage"]
        assert row["drug"]["id"]
        assert row["record_id"] == row["id"]
        assert row["record_id"] in target_only["record_ids"]

    disease_only = tools.get_drugs_and_clinical_stage(disease="type-2-diabetes")
    assert disease_only["status"] == "ok"
    assert disease_only["rows"]
    assert all(row["record_id"] in disease_only["record_ids"] for row in disease_only["rows"])

    both = tools.get_drugs_and_clinical_stage(
        target="KCNJ11",
        disease="type-2-diabetes",
    )
    assert both["status"] == "ok"
    assert both["record_ids"][0] == "ENSG00000187486"
    for row in both["rows"]:
        assert row["record_id"] in both["record_ids"]
        assert row["disease_record_id"] in both["record_ids"]
        assert row["maxClinicalStage"]
        assert row["disease_maxClinicalStage"]
        assert row["drug"]["id"]

    target_rows = target_only["rows"]
    disease_rows = disease_only["rows"]
    target_drug_ids = {row["drug"]["id"] for row in target_rows}
    disease_drug_ids = {row["drug"]["id"] for row in disease_rows}
    expected_intersection = target_drug_ids & disease_drug_ids
    assert {row["drug"]["id"] for row in both["rows"]} == expected_intersection
    assert len(both["rows"]) == len(expected_intersection)

    empty = tools.get_drugs_and_clinical_stage(target="HNF1A")
    assert empty["status"] == "no_record"
    assert empty["rows"] == []
    assert empty["record_ids"] == []

    invalid = tools.get_drugs_and_clinical_stage()
    assert invalid["status"] == "invalid"
    assert invalid["record_ids"] == []

    unknown_target = tools.get_drugs_and_clinical_stage(target="NOT_A_REAL_GENE_XYZ")
    assert unknown_target["status"] == "not_found"

    unknown_disease = tools.get_drugs_and_clinical_stage(disease="no-such-disease")
    assert unknown_disease["status"] == "not_found"


def test_compare_targets_real_snapshot(tools: SnapshotTools) -> None:
    result = tools.compare_targets(
        ["GCK", "KCNJ11"],
        "association_score",
        "type-2-diabetes",
    )
    assert result["status"] == "ok"
    assert result["record_ids"] == ["ENSG00000106633", "ENSG00000187486"]
    assert all(row["status"] == "ok" for row in result["results"])
    assert all(isinstance(row["value"], float) for row in result["results"])

    clinical = tools.compare_targets(
        ["GCK", "HNF1A"],
        "clinical",
        "type-2-diabetes",
    )
    rows = {row["target"]: row for row in clinical["results"]}
    assert clinical["status"] == "ok"
    assert rows["GCK"]["status"] == "ok"
    assert isinstance(rows["GCK"]["value"], float)
    assert rows["HNF1A"]["status"] == "no_record"
    assert rows["HNF1A"]["value"] is None
    assert clinical["record_ids"] == ["ENSG00000106633"]

    # NDUFS4 has availableCount 0: present zero, not missing.
    literature = tools.compare_targets(
        ["NDUFS4"],
        "literature_evidence_available",
        "type-2-diabetes",
    )
    assert literature["results"][0]["status"] == "ok"
    assert literature["results"][0]["value"] == 0
    assert literature["record_ids"] == ["ENSG00000164258"]

    # GCK has an empty safety list: count 0 is a real value.
    safety = tools.compare_targets(
        ["GCK"],
        "safety_liability_count",
        "type-2-diabetes",
    )
    assert safety["results"][0]["status"] == "ok"
    assert safety["results"][0]["value"] == 0

    drugs = tools.compare_targets(
        ["GCK"],
        "drug_count",
        "type-2-diabetes",
    )
    assert drugs["results"][0]["status"] == "ok"
    assert drugs["results"][0]["value"] == 6

    invalid = tools.compare_targets(
        ["GCK"],
        "not_a_real_field",
        "type-2-diabetes",
    )
    assert invalid["status"] == "invalid"
    assert "association_score" in invalid["available_fields"]
    assert "clinical" in invalid["available_fields"]
    assert "drug_count" in invalid["available_fields"]
    assert invalid["record_ids"] == []

    unknown_target = tools.compare_targets(
        ["NOT_A_REAL_GENE_XYZ"],
        "association_score",
        "type-2-diabetes",
    )
    assert unknown_target["status"] == "not_found"
    assert unknown_target["results"][0]["status"] == "not_found"
    assert unknown_target["results"][0]["value"] is None

    unknown_disease = tools.compare_targets(
        ["GCK"],
        "association_score",
        "no-such-disease",
    )
    assert unknown_disease["status"] == "not_found"


def test_resolve_identifier(tools: SnapshotTools) -> None:
    alias = tools.resolve_identifier("MODY2")
    assert alias["status"] == "ok"
    assert alias["record_id"] == "ENSG00000106633"
    assert alias["record_ids"] == ["ENSG00000106633"]
    assert alias["target_id"] == "ENSG00000106633"
    assert alias["approvedSymbol"] == "GCK"
    assert alias["matched_field"] == "obsoleteSymbols"
    assert alias["matched_alias"] == "MODY2"

    ensembl = tools.resolve_identifier("ENSG00000106633")
    assert ensembl["status"] == "ok"
    assert ensembl["matched_field"] == "id"

    synonym = tools.resolve_identifier("Kir6.2")
    assert synonym["status"] == "ok"
    assert synonym["approvedSymbol"] == "KCNJ11"
    assert synonym["matched_field"] == "symbolSynonyms"

    unknown = tools.resolve_identifier("NOT_A_REAL_GENE_XYZ")
    assert unknown["status"] == "not_found"
    assert unknown["record_ids"] == []
    assert unknown["record_id"] is None


def test_lookup_field_definition(tools: SnapshotTools) -> None:
    for field_name in (
        "association_score",
        "genetic_association",
        "literature_evidence_available",
        "safety_liability_count",
        "drug_count",
        "maxClinicalStage",
    ):
        result = tools.lookup_field_definition(field_name)
        assert result["status"] == "ok"
        assert result["field_name"] == field_name
        assert result["record_id"] == f"field_definition:{field_name}"
        assert result["record_ids"] == [result["record_id"]]
        definition = result["definition"]
        assert definition["name"] == field_name
        assert definition["description"]
        assert definition["snapshot_field"]

    unknown = tools.lookup_field_definition("not_a_snapshot_field")
    assert unknown["status"] == "no_record"
    assert unknown["definition"] is None
    assert unknown["record_ids"] == []


def test_retrieve_passages_real_corpus(tools: SnapshotTools) -> None:
    result = tools.retrieve_passages(
        "KCNJ11 epigenetic modifications promoter T2DM",
        disease="type-2-diabetes",
    )
    assert result["status"] == "ok"
    assert result["passages"]
    top = result["passages"][0]
    assert top["record_id"] == (
        "literature_evidence:ENSG00000187486:"
        "9ea875c3b4afb3a60eb87ea75439800fe1234909:sentence:0"
    )
    assert "KCNJ11" in top["text"]
    assert top["kind"] == "literature_evidence"
    assert top["target_id"] == "ENSG00000187486"
    assert top["disease_id"] == "MONDO_0005148"
    assert top["source"]
    assert top["score"] > 0.0
    assert result["record_ids"] == [passage["record_id"] for passage in result["passages"]]

    rheumatoid = tools.retrieve_passages(
        "TYK2 protein-coding variants rheumatoid arthritis",
        disease="rheumatoid-arthritis",
        limit=2,
    )
    assert rheumatoid["status"] == "ok"
    assert len(rheumatoid["passages"]) <= 2
    assert rheumatoid["passages"][0]["target_id"] == "ENSG00000105397"
    assert "TYK2" in rheumatoid["passages"][0]["text"]

    filtered = tools.retrieve_passages(
        "GCK MODY",
        disease="type-2-diabetes",
        target="GCK",
        limit=3,
    )
    assert filtered["status"] == "ok"
    assert filtered["passages"]
    assert all(p["target_id"] == "ENSG00000106633" for p in filtered["passages"])
    assert filtered["filters"]["target"]["record_id"] == "ENSG00000106633"

    unanswerable = tools.retrieve_passages("zzzzqqq nonexistentterm xyzzy")
    assert unanswerable["status"] == "no_record"
    assert unanswerable["passages"] == []
    assert unanswerable["record_ids"] == []

    unknown_disease = tools.retrieve_passages("GCK", disease="no-such-disease")
    assert unknown_disease["status"] == "not_found"

    unknown_target = tools.retrieve_passages("GCK", target="NOT_A_REAL_GENE_XYZ")
    assert unknown_target["status"] == "not_found"


def test_unknown_targets_return_not_found_across_tools(tools: SnapshotTools) -> None:
    missing = "NOT_A_REAL_GENE_XYZ"
    assert tools.get_association_evidence(missing, "type-2-diabetes")["status"] == "not_found"
    assert tools.get_tractability(missing)["status"] == "not_found"
    assert tools.get_safety_liabilities(missing)["status"] == "not_found"
    assert tools.get_drugs_and_clinical_stage(target=missing)["status"] == "not_found"
    assert (
        tools.compare_targets(
            [missing],
            "association_score",
            "type-2-diabetes",
        )["status"]
        == "not_found"
    )
    assert tools.resolve_identifier(missing)["status"] == "not_found"
    assert tools.retrieve_passages("insulin", target=missing)["status"] == "not_found"
    search = tools.search_targets(missing)
    assert search["status"] == "no_record"
    assert search["record_ids"] == []


def test_trace_logs_every_call_with_returned_record_ids(tmp_path: Path) -> None:
    trace_path = tmp_path / "traces" / "mcp_trace.jsonl"
    store = SnapshotStore(SNAPSHOT_DIR, trace_path=trace_path)
    tools = SnapshotTools(store)

    calls = [
        (
            "search_targets",
            tools.search_targets("MODY2"),
        ),
        (
            "get_association_evidence",
            tools.get_association_evidence("GCK", "type-2-diabetes"),
        ),
        ("get_tractability", tools.get_tractability("KCNJ11")),
        ("get_safety_liabilities", tools.get_safety_liabilities("KCNJ11")),
        (
            "get_drugs_and_clinical_stage",
            tools.get_drugs_and_clinical_stage(
                target="KCNJ11",
                disease="type-2-diabetes",
            ),
        ),
        (
            "compare_targets",
            tools.compare_targets(["GCK", "HNF1A"], "clinical", "type-2-diabetes"),
        ),
        ("resolve_identifier", tools.resolve_identifier("MODY2")),
        ("lookup_field_definition", tools.lookup_field_definition("association_score")),
        (
            "retrieve_passages",
            tools.retrieve_passages("KCNJ11 epigenetic T2DM", limit=2),
        ),
    ]

    assert [name for name, _ in calls] == list(TOOL_NAMES)
    assert len(store.trace) == len(calls)
    for (tool_name, response), entry in zip(calls, store.trace, strict=True):
        assert entry["tool"] == tool_name
        assert entry["status"] == response["status"]
        assert entry["record_ids"] == response["record_ids"]
        assert entry["result_count"] == response["result_count"]
        assert "arguments" in entry
        assert entry["record_ids"]
        data_strings = _collect_strings(response)
        assert set(entry["record_ids"]) <= data_strings

    # A failing call is traced too, with empty record ids.
    missing = tools.get_tractability("NOT_A_REAL_GENE_XYZ")
    assert len(store.trace) == len(calls) + 1
    last = store.trace[-1]
    assert last["tool"] == "get_tractability"
    assert last["status"] == "not_found"
    assert last["record_ids"] == []
    assert missing["record_ids"] == []

    serialized = json.dumps(store.trace)
    assert serialized
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(store.trace)
    parsed = [json.loads(line) for line in lines]
    for entry, file_entry in zip(store.trace, parsed, strict=True):
        assert file_entry["tool"] == entry["tool"]
        assert file_entry["record_ids"] == entry["record_ids"]
        assert {"tool", "arguments", "status", "record_ids", "result_count"} <= set(
            file_entry
        )


def test_server_registers_all_nine_tools() -> None:
    store = SnapshotStore(SNAPSHOT_DIR)
    server = create_server(store=store)

    registered = asyncio.run(server.list_tools())
    assert len(registered) == 9
    assert {tool.name for tool in registered} == EXPECTED_TOOL_NAMES

    result = asyncio.run(
        server.call_tool("resolve_identifier", {"identifier": "MODY2"})
    )
    assert result.is_error is False
    structured = result.structured_content
    assert isinstance(structured, dict)
    assert structured["status"] == "ok"
    assert structured["approvedSymbol"] == "GCK"
    assert structured["record_ids"] == ["ENSG00000106633"]

    assert len(store.trace) == 1
    assert store.trace[0]["tool"] == "resolve_identifier"
    assert store.trace[0]["record_ids"] == structured["record_ids"]
