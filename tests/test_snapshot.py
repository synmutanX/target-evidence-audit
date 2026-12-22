"""Offline tests for the committed Open Targets snapshot and manifest."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshot"
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
PER_DISEASE_FILES = ("targets", "passages", "clinical_candidates")
PASSAGE_KINDS = {"target_function", "safety_liability", "literature_evidence"}

REQUIRED_MANIFEST_KEYS = {
    "schema_version",
    "query_date",
    "platform",
    "licence",
    "config_hash",
    "git_commit",
    "snapshot_policy",
    "schema_fields",
    "queries",
    "diseases",
    "checksums",
}
REQUIRED_PLATFORM_KEYS = {
    "name",
    "product",
    "data_prefix",
    "data_release",
    "api_version",
    "endpoint",
}
REQUIRED_LICENCE_KEYS = {"name", "url", "platform_docs", "note", "citation"}
REQUIRED_DISEASE_MANIFEST_KEYS = {
    "config_name",
    "slug",
    "id",
    "name",
    "search_hit",
    "target_count",
    "band_counts",
    "evidence_type_target_counts",
    "passage_counts_by_kind",
    "record_counts",
}
REQUIRED_TARGET_FIELDS = {
    "id",
    "approvedSymbol",
    "approvedName",
    "biotype",
    "functionDescriptions",
    "obsoleteSymbols",
    "symbolSynonyms",
    "nameSynonyms",
    "obsoleteNames",
    "synonyms",
    "tractability",
    "safetyLiabilities",
    "drugAndClinicalCandidates",
    "association",
    "literatureEvidence",
}


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    assert isinstance(data, dict), f"{path} did not contain a JSON object"
    return data


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_nonnegative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _score_in_band(score: float, band: dict[str, Any]) -> bool:
    if score < float(band["score_min"]):
        return False
    upper = float(band["score_max"])
    if band["score_max_inclusive"]:
        return score <= upper
    return score < upper


def _assert_score_entries(entries: object, field: str) -> None:
    assert isinstance(entries, list), f"{field} must be a list"
    for entry in entries:
        assert isinstance(entry, dict), f"{field} entries must be objects"
        assert {"id", "score"} <= set(entry), f"{field} entry missing id or score"
        assert isinstance(entry["id"], str) and entry["id"]
        score = entry["score"]
        if score is not None:
            assert _is_number(score), f"{field} score must be numeric or null"
            assert math.isfinite(float(score))
            assert 0 <= score <= 1


def _assert_target_schema(target: dict[str, Any]) -> None:
    missing = REQUIRED_TARGET_FIELDS - set(target)
    assert not missing, f"target missing fields: {sorted(missing)}"

    association = target["association"]
    assert isinstance(association, dict)
    assert {"score", "band", "datatypeScores", "datasourceScores"} <= set(association)
    _assert_score_entries(association["datatypeScores"], "association.datatypeScores")
    _assert_score_entries(association["datasourceScores"], "association.datasourceScores")

    candidates = target["drugAndClinicalCandidates"]
    assert isinstance(candidates, dict)
    assert {"count", "rows"} <= set(candidates)
    assert _is_nonnegative_int(candidates["count"])
    assert isinstance(candidates["rows"], list)

    literature = target["literatureEvidence"]
    assert isinstance(literature, dict)
    assert {"availableCount", "fetchedCount", "rows"} <= set(literature)
    assert _is_nonnegative_int(literature["availableCount"])
    assert _is_nonnegative_int(literature["fetchedCount"])
    assert isinstance(literature["rows"], list)


def _recompute_evidence_type_target_counts(
    targets: list[dict[str, Any]],
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for target in targets:
        for entry in target["association"]["datatypeScores"]:
            counts[entry["id"]] += 1
    return dict(counts)


@pytest.fixture(scope="module")
def config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    assert isinstance(loaded, dict)
    return loaded


@pytest.fixture(scope="module")
def configured_diseases(config: dict[str, Any]) -> list[dict[str, Any]]:
    diseases = config["diseases"]
    assert isinstance(diseases, list) and diseases
    return diseases


@pytest.fixture(scope="module")
def snapshot() -> dict[str, Any]:
    return _load_json(SNAPSHOT_DIR / "SNAPSHOT.json")


@pytest.fixture(scope="module")
def disease_payloads(
    configured_diseases: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    payloads: dict[str, dict[str, dict[str, Any]]] = {}
    for entry in configured_diseases:
        slug = entry["slug"]
        payloads[slug] = {
            name: _load_json(SNAPSHOT_DIR / slug / f"{name}.json")
            for name in PER_DISEASE_FILES
        }
    return payloads


def test_configured_diseases_present_with_matching_slugs_and_ids(
    configured_diseases: list[dict[str, Any]],
    snapshot: dict[str, Any],
    disease_payloads: dict[str, dict[str, dict[str, Any]]],
) -> None:
    manifest_diseases = snapshot["diseases"]
    expected_slugs = {entry["slug"] for entry in configured_diseases}
    assert set(manifest_diseases) == expected_slugs

    for entry in configured_diseases:
        slug = entry["slug"]
        manifest_entry = manifest_diseases[slug]
        assert manifest_entry["slug"] == slug
        assert manifest_entry["config_name"] == entry["name"]
        assert isinstance(manifest_entry["id"], str) and manifest_entry["id"]
        assert isinstance(manifest_entry["name"], str) and manifest_entry["name"]

        for payload in disease_payloads[slug].values():
            disease = payload["disease"]
            assert disease["id"] == manifest_entry["id"]
            assert disease["slug"] == slug
            assert disease["config_name"] == entry["name"]
            assert isinstance(disease["name"], str) and disease["name"]


def test_targets_have_unique_ids_and_configured_band_counts(
    config: dict[str, Any],
    configured_diseases: list[dict[str, Any]],
    snapshot: dict[str, Any],
    disease_payloads: dict[str, dict[str, dict[str, Any]]],
) -> None:
    selection = config["target_selection"]
    bands = selection["bands"]
    expected_total = selection["count_per_disease"]
    expected_band_counts = {name: int(band["count"]) for name, band in bands.items()}

    for entry in configured_diseases:
        slug = entry["slug"]
        targets = disease_payloads[slug]["targets"]["targets"]
        assert isinstance(targets, list)
        assert len(targets) == expected_total

        target_ids = [target["id"] for target in targets]
        assert all(isinstance(target_id, str) and target_id for target_id in target_ids)
        assert len(set(target_ids)) == len(target_ids)

        band_counts: Counter[str] = Counter()
        for target in targets:
            _assert_target_schema(target)
            association = target["association"]
            score = association["score"]
            assert _is_number(score)
            assert math.isfinite(float(score))
            band_name = association["band"]
            assert band_name in bands, f"unknown band {band_name!r} for {target['id']}"
            assert _score_in_band(
                float(score), bands[band_name]
            ), f"{target['id']} score {score} outside band {band_name}"
            band_counts[band_name] += 1

        assert dict(band_counts) == expected_band_counts
        manifest_entry = snapshot["diseases"][slug]
        assert manifest_entry["target_count"] == expected_total
        assert manifest_entry["band_counts"] == expected_band_counts


def test_evidence_type_target_counts_match_manifest(
    configured_diseases: list[dict[str, Any]],
    snapshot: dict[str, Any],
    disease_payloads: dict[str, dict[str, dict[str, Any]]],
) -> None:
    for entry in configured_diseases:
        slug = entry["slug"]
        targets = disease_payloads[slug]["targets"]["targets"]
        recomputed = _recompute_evidence_type_target_counts(targets)
        manifest_counts = snapshot["diseases"][slug]["evidence_type_target_counts"]
        assert isinstance(manifest_counts, dict)
        for evidence_type, count in manifest_counts.items():
            assert isinstance(evidence_type, str) and evidence_type
            assert _is_nonnegative_int(count), f"invalid count for {evidence_type}"

        assert manifest_counts == recomputed


def test_passages_have_unique_ids_and_valid_target_references(
    configured_diseases: list[dict[str, Any]],
    snapshot: dict[str, Any],
    disease_payloads: dict[str, dict[str, dict[str, Any]]],
) -> None:
    for entry in configured_diseases:
        slug = entry["slug"]
        passages_payload = disease_payloads[slug]["passages"]
        passages = passages_payload["passages"]
        assert isinstance(passages, list)
        seen_record_ids: set[str] = set()

        target_ids = {
            target["id"] for target in disease_payloads[slug]["targets"]["targets"]
        }
        disease_id = passages_payload["disease"]["id"]
        kind_counts: Counter[str] = Counter()

        for passage in passages:
            assert isinstance(passage, dict)
            required = {"record_id", "kind", "target_id", "disease_id", "text", "source"}
            assert required <= set(passage)
            record_id = passage["record_id"]
            text = passage["text"]
            assert isinstance(record_id, str) and record_id.strip()
            assert isinstance(text, str) and text.strip()
            assert record_id not in seen_record_ids, f"duplicate record_id {record_id!r}"
            seen_record_ids.add(record_id)

            kind = passage["kind"]
            assert kind in PASSAGE_KINDS, f"invalid passage kind {kind!r}"
            kind_counts[kind] += 1
            assert passage["target_id"] in target_ids
            assert passage["disease_id"] == disease_id

        manifest_counts = snapshot["diseases"][slug]["passage_counts_by_kind"]
        assert isinstance(manifest_counts, dict)
        assert set(manifest_counts) <= PASSAGE_KINDS
        assert manifest_counts == {
            kind: kind_counts.get(kind, 0) for kind in manifest_counts
        }
        assert sum(manifest_counts.values()) == len(passages)


def test_clinical_candidate_files_have_expected_rows(
    configured_diseases: list[dict[str, Any]],
    disease_payloads: dict[str, dict[str, dict[str, Any]]],
) -> None:
    for entry in configured_diseases:
        slug = entry["slug"]
        payload = disease_payloads[slug]["clinical_candidates"]
        rows = payload["rows"]
        assert isinstance(rows, list)
        assert _is_nonnegative_int(payload["count"])

        for row in rows:
            assert isinstance(row, dict)
            assert {"id", "maxClinicalStage", "drug"} <= set(row)
            assert isinstance(row["id"], str) and row["id"]
            assert isinstance(row["drug"], dict)


def test_checksums_match_snapshot_file_bytes(
    configured_diseases: list[dict[str, Any]],
    snapshot: dict[str, Any],
) -> None:
    checksums = snapshot["checksums"]
    assert isinstance(checksums, dict)
    expected_keys = {
        f"{entry['slug']}/{name}.json"
        for entry in configured_diseases
        for name in PER_DISEASE_FILES
    }
    assert expected_keys <= set(checksums)

    for relative_path, expected_digest in checksums.items():
        path = SNAPSHOT_DIR / relative_path
        assert path.is_file(), f"checksum references missing file {relative_path}"
        actual_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual_digest == expected_digest, f"checksum mismatch for {relative_path}"


def test_snapshot_manifest_contains_required_metadata_and_counts(
    configured_diseases: list[dict[str, Any]],
    snapshot: dict[str, Any],
    disease_payloads: dict[str, dict[str, dict[str, Any]]],
) -> None:
    assert REQUIRED_MANIFEST_KEYS <= set(snapshot)

    platform = snapshot["platform"]
    assert isinstance(platform, dict)
    assert REQUIRED_PLATFORM_KEYS <= set(platform)
    for key in ("name", "product", "data_prefix", "endpoint"):
        assert isinstance(platform[key], str) and platform[key].strip()

    data_release = platform["data_release"]
    assert isinstance(data_release, dict)
    assert {"year", "month", "iteration"} <= set(data_release)
    for part in ("year", "month"):
        assert isinstance(data_release[part], str) and data_release[part].strip()
    iteration = data_release["iteration"]
    assert iteration is None or (isinstance(iteration, str) and iteration.strip())

    api_version = platform["api_version"]
    assert isinstance(api_version, dict)
    assert {"x", "y", "z", "suffix"} <= set(api_version)

    queries = snapshot["queries"]
    assert isinstance(queries, dict) and queries
    for name, query_string in queries.items():
        assert isinstance(name, str) and name.strip()
        assert isinstance(query_string, str) and query_string.strip()

    licence = snapshot["licence"]
    assert isinstance(licence, dict)
    assert REQUIRED_LICENCE_KEYS <= set(licence)
    assert "cc0 1.0" in licence["name"].casefold()
    for key in REQUIRED_LICENCE_KEYS:
        assert isinstance(licence[key], str) and licence[key].strip()

    for entry in configured_diseases:
        slug = entry["slug"]
        manifest_entry = snapshot["diseases"][slug]
        assert REQUIRED_DISEASE_MANIFEST_KEYS <= set(manifest_entry)
        assert isinstance(manifest_entry["search_hit"], dict) and manifest_entry["search_hit"]

        record_counts = manifest_entry["record_counts"]
        assert isinstance(record_counts, dict) and record_counts
        for name, count in record_counts.items():
            assert isinstance(name, str) and name
            assert _is_nonnegative_int(count)

        payloads = disease_payloads[slug]
        targets = payloads["targets"]["targets"]
        actual_counts = {
            "targets": len(targets),
            "passages": len(payloads["passages"]["passages"]),
            "tractability_records": sum(
                len(target.get("tractability") or []) for target in targets
            ),
            "safety_liability_records": sum(
                len(target.get("safetyLiabilities") or []) for target in targets
            ),
            "target_drug_rows": sum(
                len((target.get("drugAndClinicalCandidates") or {}).get("rows") or [])
                for target in targets
            ),
            "disease_drug_rows": len(payloads["clinical_candidates"]["rows"]),
            "literature_evidence_rows_fetched": sum(
                len((target.get("literatureEvidence") or {}).get("rows") or [])
                for target in targets
            ),
            "literature_evidence_available": sum(
                int((target.get("literatureEvidence") or {}).get("availableCount") or 0)
                for target in targets
            ),
        }
        for name, expected_count in actual_counts.items():
            if name in record_counts:
                assert record_counts[name] == expected_count
