"""Offline, deterministic tests for the generated question set."""

from __future__ import annotations

import json
import socket
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

from evals import questions as questions_module
from evals.provenance import sha256_file, sha256_json

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshot"
DEV_PATH = REPO_ROOT / "evals" / "questions_dev.jsonl"
TEST_PATH = REPO_ROOT / "evals" / "questions_test.jsonl"
MANIFEST_PATH = REPO_ROOT / "evals" / "questions_manifest.json"

CATEGORIES = (
    "lookup",
    "comparison",
    "multi-hop",
    "evidence-limits",
    "not-in-snapshot",
)
REQUIRED_QUESTION_KEYS = {
    "id",
    "category",
    "disease",
    "disease_name",
    "disease_id",
    "target_ids",
    "target_symbols",
    "well_studied",
    "question",
    "expected_status",
    "expected_answer",
    "metadata",
}
REQUIRED_CLAIM_KEYS = {"text", "type", "subject", "predicate", "object", "evidence_ids"}
ANSWERED_CLAIM_TYPES = {
    "association_score",
    "ranking",
    "tractability",
    "safety_liability_count",
    "drug_stage_present",
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _datatype_score(target: dict[str, Any], evidence_type: str) -> float | None:
    for entry in target["association"]["datatypeScores"]:
        if entry["id"] == evidence_type and entry["score"] is not None:
            return float(entry["score"])
    return None


@pytest.fixture(scope="module")
def config() -> dict[str, Any]:
    loaded = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


@pytest.fixture(scope="module")
def target_payloads(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    payloads: dict[str, dict[str, Any]] = {}
    for entry in config["diseases"]:
        slug = entry["slug"]
        payloads[slug] = json.loads(
            (SNAPSHOT_DIR / slug / "targets.json").read_text(encoding="utf-8")
        )
    return payloads


@pytest.fixture(scope="module")
def targets_by_symbol(
    target_payloads: dict[str, dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        slug: {
            target["approvedSymbol"]: target for target in payload["targets"]
        }
        for slug, payload in target_payloads.items()
    }


@pytest.fixture(scope="module")
def well_by_disease(
    config: dict[str, Any], target_payloads: dict[str, dict[str, Any]]
) -> dict[str, dict[str, bool]]:
    min_records = int(config["well_studied"]["min_records"])
    return {
        slug: {
            target["id"]: target["literatureEvidence"]["availableCount"] >= min_records
            for target in payload["targets"]
        }
        for slug, payload in target_payloads.items()
    }


@pytest.fixture(scope="module")
def generated() -> list[dict[str, Any]]:
    return questions_module.generate_questions(REPO_ROOT)


@pytest.fixture(scope="module")
def dev_questions() -> list[dict[str, Any]]:
    return _load_jsonl(DEV_PATH)


@pytest.fixture(scope="module")
def test_questions() -> list[dict[str, Any]]:
    return _load_jsonl(TEST_PATH)


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    loaded = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_generated_counts_and_split_coverage(
    config: dict[str, Any],
    generated: list[dict[str, Any]],
    dev_questions: list[dict[str, Any]],
    test_questions: list[dict[str, Any]],
) -> None:
    diseases = [entry["slug"] for entry in config["diseases"]]
    assert diseases == ["type-2-diabetes", "rheumatoid-arthritis"]
    assert len(generated) == 120
    assert len(dev_questions) == 70
    assert len(test_questions) == 50

    generated_ids = [question["id"] for question in generated]
    dev_ids = [question["id"] for question in dev_questions]
    test_ids = [question["id"] for question in test_questions]
    assert len(set(generated_ids)) == 120
    assert len(set(dev_ids)) == 70
    assert len(set(test_ids)) == 50
    assert set(dev_ids).isdisjoint(test_ids)
    assert set(dev_ids) | set(test_ids) == set(generated_ids)

    for slug in diseases:
        for category in CATEGORIES:
            assert (
                sum(
                    1
                    for question in generated
                    if question["disease"] == slug and question["category"] == category
                )
                == 12
            )
            assert (
                sum(
                    1
                    for question in dev_questions
                    if question["disease"] == slug and question["category"] == category
                )
                == 7
            )
            assert (
                sum(
                    1
                    for question in test_questions
                    if question["disease"] == slug and question["category"] == category
                )
                == 5
            )

    assert {question["category"] for question in dev_questions} == set(CATEGORIES)
    assert {question["category"] for question in test_questions} == set(CATEGORIES)
    assert {question["disease"] for question in dev_questions} == set(diseases)
    assert {question["disease"] for question in test_questions} == set(diseases)
    assert dev_ids == sorted(dev_ids)
    assert test_ids == sorted(test_ids)
    assert generated_ids == sorted(generated_ids)


def test_regeneration_and_write_are_deterministic(
    config: dict[str, Any],
    generated: list[dict[str, Any]],
    dev_questions: list[dict[str, Any]],
    test_questions: list[dict[str, Any]],
    manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    assert questions_module.generate_questions(REPO_ROOT) == generated
    assert generated == sorted(dev_questions + test_questions, key=lambda q: q["id"])

    dev_again, test_again = questions_module.split_questions(
        generated, int(config["seeds"]["split"])
    )
    assert dev_again == dev_questions
    assert test_again == test_questions

    manifest_again = questions_module.write_question_set(REPO_ROOT, tmp_path)
    assert manifest_again == manifest
    assert (tmp_path / "questions_dev.jsonl").read_bytes() == DEV_PATH.read_bytes()
    assert (tmp_path / "questions_test.jsonl").read_bytes() == TEST_PATH.read_bytes()
    assert (
        tmp_path / "questions_manifest.json"
    ).read_bytes() == MANIFEST_PATH.read_bytes()
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "questions_dev.jsonl",
        "questions_manifest.json",
        "questions_test.jsonl",
    ]


def test_module_main_regenerates_files(tmp_path: Path) -> None:
    exit_code = questions_module.main(
        ["--repo-root", str(REPO_ROOT), "--output-dir", str(tmp_path)]
    )
    assert exit_code == 0
    assert (tmp_path / "questions_dev.jsonl").read_bytes() == DEV_PATH.read_bytes()
    assert (tmp_path / "questions_test.jsonl").read_bytes() == TEST_PATH.read_bytes()
    assert (
        tmp_path / "questions_manifest.json"
    ).read_bytes() == MANIFEST_PATH.read_bytes()


def test_manifest_hashes_and_counts(
    config: dict[str, Any],
    generated: list[dict[str, Any]],
    dev_questions: list[dict[str, Any]],
    test_questions: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    assert manifest["seed"] == 42
    assert manifest["seed"] == config["seeds"]["split"]
    assert manifest["sampling_seed"] == config["seeds"]["sampling"]
    assert manifest["snapshot_hash"] == sha256_file(
        SNAPSHOT_DIR / "SNAPSHOT.json"
    )
    assert manifest["config_hash"] == sha256_file(CONFIG_PATH)
    assert manifest["question_set_hash"] == sha256_json(generated)
    assert manifest["dev_hash"] == sha256_json(dev_questions)
    assert manifest["test_hash"] == sha256_json(test_questions)
    assert manifest["question_set_hash"] == sha256_json(
        sorted(dev_questions + test_questions, key=lambda q: q["id"])
    )

    counts = manifest["counts"]
    assert counts["total"] == 120
    assert counts["by_split"]["dev"]["total"] == 70
    assert counts["by_split"]["test"]["total"] == 50
    for category in CATEGORIES:
        assert counts["by_category"][category] == 24
        assert counts["by_split"]["dev"]["by_category"][category] == 14
        assert counts["by_split"]["test"]["by_category"][category] == 10
        for slug in ("type-2-diabetes", "rheumatoid-arthritis"):
            assert counts["by_category_disease"][category][slug] == 12
            assert (
                counts["by_split"]["dev"]["by_category_disease"][category][slug] == 7
            )
            assert (
                counts["by_split"]["test"]["by_category_disease"][category][slug] == 5
            )
    assert counts["by_disease"]["type-2-diabetes"] == 60
    assert counts["by_disease"]["rheumatoid-arthritis"] == 60
    assert manifest["well_studied"] == {
        "rule": "literature_record_count",
        "min_records": 5,
    }


def test_question_fields_and_expected_answers_match_snapshot(
    generated: list[dict[str, Any]],
    target_payloads: dict[str, dict[str, Any]],
    targets_by_symbol: dict[str, dict[str, dict[str, Any]]],
    well_by_disease: dict[str, dict[str, bool]],
) -> None:
    for question in generated:
        assert REQUIRED_QUESTION_KEYS <= set(question)
        category = question["category"]
        slug = question["disease"]
        assert category in CATEGORIES
        disease = target_payloads[slug]["disease"]
        assert question["disease_name"] == disease["name"]
        assert question["disease_id"] == disease["id"]
        assert len(question["target_ids"]) == len(question["target_symbols"]) >= 1
        assert len(set(question["target_ids"])) == len(question["target_ids"])
        target_map = targets_by_symbol[slug]
        well_flags = [well_by_disease[slug][tid] for tid in question["target_ids"]]
        assert question["well_studied"] is well_flags[0]
        if category == "comparison":
            assert len(set(well_flags)) == 1

        assert question["expected_status"] == question["expected_answer"]["status"]
        assert set(question["expected_answer"]) == {"status", "claims"}
        status = question["expected_status"]
        claims = question["expected_answer"]["claims"]
        if status == "answered":
            assert claims
        else:
            assert claims == []

        if category in {"lookup", "multi-hop", "evidence-limits", "not-in-snapshot"}:
            target = target_map[question["target_symbols"][0]]
            assert question["target_ids"] == [target["id"]]
            assert question["metadata"]["band"] == target["association"]["band"]
        elif category == "comparison":
            assert question["metadata"]["bands"] == [
                target_map[symbol]["association"]["band"]
                for symbol in question["target_symbols"]
            ]

        for claim in claims:
            assert REQUIRED_CLAIM_KEYS <= set(claim)
            assert claim["type"] in ANSWERED_CLAIM_TYPES
            assert isinstance(claim["text"], str) and claim["text"]
            assert isinstance(claim["evidence_ids"], list) and claim["evidence_ids"]
            assert isinstance(claim["object"], (bool, int, float, list))
            if claim["type"] == "association_score":
                target = target_map[claim["subject"]]
                expected_score = _datatype_score(target, claim["predicate"])
                assert expected_score is not None
                assert claim["object"] == expected_score
                assert claim["evidence_ids"] == [target["id"]]
            elif claim["type"] == "ranking":
                assert claim["subject"] == "targets"
                evidence_type = claim["predicate"]
                scored = []
                for symbol in question["target_symbols"]:
                    score = _datatype_score(target_map[symbol], evidence_type)
                    assert score is not None
                    scored.append((symbol, score))
                expected_ranking = [
                    symbol
                    for symbol, _ in sorted(
                        scored, key=lambda item: (-item[1], item[0])
                    )
                ]
                assert claim["object"] == expected_ranking
                assert claim["evidence_ids"] == [
                    target_map[symbol]["id"] for symbol in expected_ranking
                ]
            elif claim["type"] == "tractability":
                target = target_map[claim["subject"]]
                assert claim["predicate"].startswith("tractability:")
                _, modality, label = claim["predicate"].split(":", 2)
                entries = [
                    entry
                    for entry in target["tractability"]
                    if entry["modality"] == modality and entry["label"] == label
                ]
                assert len(entries) == 1
                assert isinstance(claim["object"], bool)
                assert claim["object"] == entries[0]["value"]
                assert claim["evidence_ids"] == [target["id"]]
            elif claim["type"] == "safety_liability_count":
                target = target_map[claim["subject"]]
                assert claim["predicate"] == "safety_liability_count"
                assert type(claim["object"]) is int
                assert claim["object"] == len(target["safetyLiabilities"])
                assert claim["object"] > 0
                assert claim["evidence_ids"] == [target["id"]]
            elif claim["type"] == "drug_stage_present":
                target = target_map[claim["subject"]]
                assert claim["predicate"].startswith("has_clinical_stage:")
                stage = claim["predicate"].split(":", 1)[1]
                assert type(claim["object"]) is bool
                rows = target["drugAndClinicalCandidates"]["rows"]
                assert rows
                assert claim["object"] == any(
                    row["maxClinicalStage"] == stage for row in rows
                )
                assert claim["evidence_ids"] == [target["id"]]

        if category == "lookup":
            assert status == "answered"
            assert len(claims) == 1
            assert claims[0]["type"] == "association_score"
            assert question["metadata"]["evidence_type"] == claims[0]["predicate"]
        elif category == "comparison":
            assert status == "answered"
            assert len(claims) == 1
            assert claims[0]["type"] == "ranking"
            assert question["metadata"]["evidence_type"] == claims[0]["predicate"]
        elif category == "multi-hop":
            assert status == "answered"
            claim_types = [claim["type"] for claim in claims]
            assert "association_score" in claim_types
            assert "tractability" in claim_types
            assert len(claims) in {2, 3}
            assert all(
                claim["subject"] == question["target_symbols"][0]
                for claim in claims
            )
            assert (
                question["metadata"]["evidence_type"]
                == claims[0]["predicate"]
            )
        elif category == "evidence-limits":
            assert status == "insufficient_evidence"
            assert claims == []
            evidence_type = question["metadata"]["missing_evidence_type"]
            assert question["metadata"]["evidence_type"] == evidence_type
            target = target_map[question["target_symbols"][0]]
            assert _datatype_score(target, evidence_type) is None
            assert question["question"].startswith("What is")
            assert "association score" in question["question"].lower()
            lowered = question["question"].lower()
            for phrase in ("no ", "not ", "lacks", "absent", "missing", "insufficient"):
                assert phrase not in lowered
        elif category == "not-in-snapshot":
            assert status == "not_in_snapshot"
            assert claims == []
            evidence_type = question["metadata"]["missing_evidence_type"]
            assert question["metadata"]["evidence_type"] == evidence_type
            target = target_map[question["target_symbols"][0]]
            assert _datatype_score(target, evidence_type) is None
            assert "association score" not in question["question"].lower()
            if slug == "type-2-diabetes":
                assert evidence_type == "rna_expression"
                assert question["metadata"]["requested_field"] == "rna_expression_level"
                assert "RNA expression level" in question["question"]
            else:
                assert evidence_type == "somatic_mutation"
                assert (
                    question["metadata"]["requested_field"]
                    == "somatic_mutation_evidence"
                )
                assert "somatic mutation evidence" in question["question"]


def test_question_design_uses_required_evidence_types(
    generated: list[dict[str, Any]],
    targets_by_symbol: dict[str, dict[str, dict[str, Any]]],
) -> None:
    def cell(slug: str, category: str) -> list[dict[str, Any]]:
        return [
            question
            for question in generated
            if question["disease"] == slug and question["category"] == category
        ]

    t2d_lookup = cell("type-2-diabetes", "lookup")
    t2d_comparison = cell("type-2-diabetes", "comparison")
    assert {q["metadata"]["evidence_type"] for q in t2d_lookup} == {
        "genetic_association"
    }
    assert {q["metadata"]["evidence_type"] for q in t2d_comparison} == {
        "genetic_association"
    }

    ra_lookup = cell("rheumatoid-arthritis", "lookup")
    ra_comparison = cell("rheumatoid-arthritis", "comparison")
    assert Counter(q["metadata"]["evidence_type"] for q in ra_lookup) == {
        "literature": 6,
        "clinical": 6,
    }
    assert Counter(q["metadata"]["evidence_type"] for q in ra_comparison) == {
        "literature": 8,
        "clinical": 4,
    }

    for slug, evidence_type in (
        ("type-2-diabetes", "genetic_association"),
        ("rheumatoid-arthritis", "literature"),
    ):
        multi_hop = cell(slug, "multi-hop")
        assert len(multi_hop) == 12
        assert {q["metadata"]["evidence_type"] for q in multi_hop} == {evidence_type}
        for question in multi_hop:
            target = targets_by_symbol[slug][question["target_symbols"][0]]
            assert _datatype_score(target, evidence_type) is not None
            tractability = [
                entry
                for entry in target["tractability"]
                if entry["modality"] == "SM" and entry["label"] == "Approved Drug"
            ]
            assert len(tractability) == 1
            claim_types = [
                claim["type"] for claim in question["expected_answer"]["claims"]
            ]
            assert "association_score" in claim_types
            assert "tractability" in claim_types
            subtype = question["metadata"]["subtype"]
            if subtype == "safety":
                assert target["safetyLiabilities"]
                assert "safety_liability_count" in claim_types
            elif subtype == "drug":
                assert target["drugAndClinicalCandidates"]["rows"]
                assert "drug_stage_present" in claim_types

    t2d_limits = cell("type-2-diabetes", "evidence-limits")
    ra_limits = cell("rheumatoid-arthritis", "evidence-limits")
    assert Counter(q["metadata"]["evidence_type"] for q in t2d_limits) == {
        "rna_expression": 4,
        "somatic_mutation": 4,
        "animal_model": 4,
    }
    assert Counter(q["metadata"]["evidence_type"] for q in ra_limits) == {
        "genetic_association": 4,
        "animal_model": 4,
        "somatic_mutation": 4,
    }
    assert any(
        q["metadata"]["missing_evidence_type"] == "genetic_association"
        for q in ra_limits
    )

    assert {
        q["metadata"]["requested_field"]
        for q in cell("type-2-diabetes", "not-in-snapshot")
    } == {"rna_expression_level"}
    assert {
        q["metadata"]["requested_field"]
        for q in cell("rheumatoid-arthritis", "not-in-snapshot")
    } == {"somatic_mutation_evidence"}


def test_well_studied_tags_use_literature_threshold(
    config: dict[str, Any],
    generated: list[dict[str, Any]],
    target_payloads: dict[str, dict[str, Any]],
    targets_by_symbol: dict[str, dict[str, dict[str, Any]]],
    well_by_disease: dict[str, dict[str, bool]],
) -> None:
    assert config["well_studied"]["rule"] == "literature_record_count"
    assert config["well_studied"]["min_records"] == 5

    for slug, payload in target_payloads.items():
        flags = [well_by_disease[slug][target["id"]] for target in payload["targets"]]
        assert any(flags)
        assert not all(flags)
        for target in payload["targets"]:
            expected = target["literatureEvidence"]["availableCount"] >= 5
            assert well_by_disease[slug][target["id"]] is expected
        assert any(
            _datatype_score(target, "genetic_association") is not None
            and not well_by_disease[slug][target["id"]]
            for target in payload["targets"]
        )

        for category in CATEGORIES:
            tags = {
                question["well_studied"]
                for question in generated
                if question["disease"] == slug and question["category"] == category
            }
            assert tags == {True, False}

    for question in generated:
        slug = question["disease"]
        target_map = targets_by_symbol[slug]
        flags = [well_by_disease[slug][tid] for tid in question["target_ids"]]
        assert question["well_studied"] is flags[0]
        if question["category"] == "comparison":
            assert len(set(flags)) == 1
        for target_id, symbol in zip(
            question["target_ids"], question["target_symbols"], strict=True
        ):
            assert target_map[symbol]["id"] == target_id


def test_generation_makes_no_network_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network access attempted during question generation")

    monkeypatch.setattr(socket.socket, "connect", forbid_network)
    monkeypatch.setattr(socket.socket, "connect_ex", forbid_network)
    monkeypatch.setattr(socket, "create_connection", forbid_network)
    monkeypatch.setattr(socket, "getaddrinfo", forbid_network)

    questions = questions_module.generate_questions(REPO_ROOT)
    assert len(questions) == 120
    manifest = questions_module.write_question_set(REPO_ROOT, tmp_path)
    assert manifest["counts"]["total"] == 120
    assert manifest["question_set_hash"] == sha256_json(questions)


def test_evidence_plans_are_declared_in_config(config: dict[str, Any]) -> None:
    plans = config["question_generation"]["evidence_plans"]
    assert set(plans) == {entry["slug"] for entry in config["diseases"]}
    for plan in plans.values():
        assert plan["lookup"]
        assert plan["comparison"]
        assert plan["multi_hop_association"]
        assert plan["evidence_limits"]
        assert plan["not_in_snapshot"]
