"""Generate the deterministic question set for the target-evidence audit.

Questions and their expected answers are computed in code from the pinned
snapshot in ``data/snapshot/`` and ``configs/default.yaml``. No model or
network calls are used.

The generated list contains 12 questions per disease and category (2 diseases
x 5 categories = 120 questions). The list is split once, stratified by disease
and category, into 7 dev and 5 test items per cell using the configured split
seed.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from evals.provenance import sha256_file, sha256_json, sha256_text

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
DEFAULT_SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshot"

CATEGORY_ORDER = (
    "lookup",
    "comparison",
    "multi-hop",
    "evidence-limits",
    "not-in-snapshot",
)
QUESTIONS_PER_CATEGORY = 12
DEV_PER_CELL = 7
TEST_PER_CELL = 5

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


_TRACTABILITY_MODALITY = "SM"
_TRACTABILITY_LABEL = "Approved Drug"
_DRUG_STAGE = "APPROVAL"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the YAML configuration as a dictionary."""
    with Path(path).open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"configuration at {path} must be a mapping")
    return loaded


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"expected a JSON object at {path}")
    return loaded


def _seeded_rng(seed: int, *parts: str) -> random.Random:
    digest = sha256_text(":".join([str(seed), *parts]))
    return random.Random(int(digest, 16))


def _sorted_targets(targets: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(targets, key=lambda target: (target["approvedSymbol"], target["id"]))


def _shuffled(targets: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    ordered = list(targets)
    rng.shuffle(ordered)
    return ordered


def _datatype_score(target: dict[str, Any], evidence_type: str) -> float | None:
    for entry in target["association"]["datatypeScores"]:
        if entry["id"] == evidence_type and entry["score"] is not None:
            return float(entry["score"])
    return None


def _has_datatype(target: dict[str, Any], evidence_type: str) -> bool:
    return _datatype_score(target, evidence_type) is not None


def _tractability_value(
    target: dict[str, Any], modality: str, label: str
) -> bool | None:
    for entry in target["tractability"]:
        if entry["modality"] == modality and entry["label"] == label:
            return bool(entry["value"])
    return None


def _has_clinical_stage(target: dict[str, Any], stage: str) -> bool:
    return any(
        row["maxClinicalStage"] == stage
        for row in target["drugAndClinicalCandidates"]["rows"]
    )


def _is_well_studied(target: dict[str, Any], min_records: int) -> bool:
    return int(target["literatureEvidence"]["availableCount"]) >= min_records


def _question_id(
    disease_slug: str, category: str, *parts: object
) -> str:
    components = [disease_slug, category]
    components.extend(str(part) for part in parts if part is not None)
    return ":".join(components)


def _claim(
    claim_type: str,
    *,
    text: str,
    subject: str,
    predicate: str,
    obj: object,
    evidence_ids: Sequence[str],
) -> dict[str, Any]:
    return {
        "text": text,
        "type": claim_type,
        "subject": subject,
        "predicate": predicate,
        "object": obj,
        "evidence_ids": list(evidence_ids),
    }


def _question(
    *,
    question_id: str,
    category: str,
    disease: dict[str, Any],
    target_ids: Sequence[str],
    target_symbols: Sequence[str],
    well_studied: bool,
    question_text: str,
    status: str,
    claims: Sequence[dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": question_id,
        "category": category,
        "disease": disease["slug"],
        "disease_name": disease["name"],
        "disease_id": disease["id"],
        "target_ids": list(target_ids),
        "target_symbols": list(target_symbols),
        "well_studied": bool(well_studied),
        "question": question_text,
        "expected_status": status,
        "expected_answer": {"status": status, "claims": list(claims)},
        "metadata": metadata,
    }


def _class_counts(n_well: int, n_little: int, count: int) -> tuple[int, int]:
    """Return (well, little) target counts, keeping both classes when possible."""
    if n_well + n_little < count:
        raise ValueError(f"need {count} targets but only {n_well + n_little} available")
    n_little_take = min(count // 2, n_little)
    n_well_take = count - n_little_take
    if n_well_take > n_well:
        n_well_take = n_well
        n_little_take = count - n_well_take
    if n_little_take > n_little or n_well_take > n_well:
        raise ValueError("could not allocate targets across well-studied classes")
    if count >= 2 and n_well > 0 and n_little > 0:
        if n_little_take == 0:
            n_little_take = 1
            n_well_take = count - 1
        elif n_well_take == 0:
            n_well_take = 1
            n_little_take = count - 1
    if n_little_take > n_little or n_well_take > n_well:
        raise ValueError("could not keep both well-studied classes")
    return n_well_take, n_little_take


def _take_stratified(
    targets: Sequence[dict[str, Any]],
    count: int,
    rng: random.Random,
    well_map: dict[str, bool],
) -> list[dict[str, Any]]:
    well_pool = _shuffled(
        _sorted_targets([t for t in targets if well_map[t["id"]]]), rng
    )
    little_pool = _shuffled(
        _sorted_targets([t for t in targets if not well_map[t["id"]]]), rng
    )
    n_well, n_little = _class_counts(len(well_pool), len(little_pool), count)
    return little_pool[:n_little] + well_pool[:n_well]


def _select_groups(
    targets: Sequence[dict[str, Any]],
    n_groups: int,
    group_size: int,
    rng: random.Random,
    well_map: dict[str, bool],
) -> list[list[dict[str, Any]]]:
    if n_groups <= 0 or group_size < 2:
        raise ValueError("comparison groups must have at least two targets")
    needed = n_groups * group_size
    if len(targets) < needed:
        raise ValueError(f"need {needed} targets but only {len(targets)} available")
    well_pool = _shuffled(
        _sorted_targets([t for t in targets if well_map[t["id"]]]), rng
    )
    little_pool = _shuffled(
        _sorted_targets([t for t in targets if not well_map[t["id"]]]), rng
    )
    max_little_groups = len(little_pool) // group_size
    max_well_groups = len(well_pool) // group_size
    n_little_groups = min(n_groups // 2, max_little_groups)
    if n_little_groups == 0 and max_little_groups > 0:
        n_little_groups = 1
    n_well_groups = n_groups - n_little_groups
    if n_well_groups > max_well_groups:
        n_well_groups = max_well_groups
        n_little_groups = n_groups - n_well_groups
    if (
        n_little_groups > max_little_groups
        or n_well_groups > max_well_groups
        or n_little_groups + n_well_groups != n_groups
    ):
        raise ValueError("could not allocate comparison groups across classes")

    groups: list[list[dict[str, Any]]] = []
    little_start = 0
    for _ in range(n_little_groups):
        groups.append(little_pool[little_start : little_start + group_size])
        little_start += group_size
    well_start = 0
    for _ in range(n_well_groups):
        groups.append(well_pool[well_start : well_start + group_size])
        well_start += group_size
    return groups


def _build_lookup_questions(
    *,
    disease: dict[str, Any],
    targets: list[dict[str, Any]],
    plan: dict[str, Any],
    well_map: dict[str, bool],
    sampling_seed: int,
) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    slug = disease["slug"]
    for entry in plan["lookup"]:
        evidence_type = entry["evidence_type"]
        count = int(entry["count"])
        pool = [t for t in targets if _has_datatype(t, evidence_type)]
        rng = _seeded_rng(sampling_seed, "lookup", slug, evidence_type)
        for target in _take_stratified(pool, count, rng, well_map):
            symbol = target["approvedSymbol"]
            score = _datatype_score(target, evidence_type)
            assert score is not None
            text = (
                f"The {evidence_type} association score for {symbol} "
                f"in {disease['name']} is {score}."
            )
            claim = _claim(
                "association_score",
                text=text,
                subject=symbol,
                predicate=evidence_type,
                obj=score,
                evidence_ids=[target["id"]],
            )
            questions.append(
                _question(
                    question_id=_question_id(slug, "lookup", evidence_type, symbol),
                    category="lookup",
                    disease=disease,
                    target_ids=[target["id"]],
                    target_symbols=[symbol],
                    well_studied=well_map[target["id"]],
                    question_text=(
                        f"What is the {evidence_type} association score for "
                        f"{symbol} in {disease['name']}?"
                    ),
                    status="answered",
                    claims=[claim],
                    metadata={
                        "evidence_type": evidence_type,
                        "band": target["association"]["band"],
                        "source_field": (
                            f"association.datatypeScores[{evidence_type}].score"
                        ),
                        "literature_available_count": target["literatureEvidence"][
                            "availableCount"
                        ],
                    },
                )
            )
    return questions


def _build_comparison_questions(
    *,
    disease: dict[str, Any],
    targets: list[dict[str, Any]],
    plan: dict[str, Any],
    well_map: dict[str, bool],
    sampling_seed: int,
) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    slug = disease["slug"]
    for entry in plan["comparison"]:
        evidence_type = entry["evidence_type"]
        n_groups = int(entry["count"])
        group_size = int(entry["group_size"])
        pool = [t for t in targets if _has_datatype(t, evidence_type)]
        rng = _seeded_rng(sampling_seed, "comparison", slug, evidence_type)
        for group in _select_groups(pool, n_groups, group_size, rng, well_map):
            classes = {well_map[target["id"]] for target in group}
            if len(classes) != 1:
                raise ValueError("comparison group mixes well-studied classes")
            prompt_targets = sorted(group, key=lambda target: target["approvedSymbol"])
            prompt_symbols = [target["approvedSymbol"] for target in prompt_targets]
            ranked_targets = sorted(
                group,
                key=lambda target: (
                    -(_datatype_score(target, evidence_type) or 0.0),
                    target["approvedSymbol"],
                ),
            )
            ranked_symbols = [target["approvedSymbol"] for target in ranked_targets]
            ranked_ids = [target["id"] for target in ranked_targets]
            claim = _claim(
                "ranking",
                text=(
                    f"Ranking of the targets by {evidence_type} association score "
                    f"in {disease['name']}, highest first: "
                    f"{', '.join(ranked_symbols)}."
                ),
                subject="targets",
                predicate=evidence_type,
                obj=ranked_symbols,
                evidence_ids=ranked_ids,
            )
            questions.append(
                _question(
                    question_id=_question_id(
                        slug, "comparison", evidence_type, ",".join(prompt_symbols)
                    ),
                    category="comparison",
                    disease=disease,
                    target_ids=[target["id"] for target in prompt_targets],
                    target_symbols=prompt_symbols,
                    well_studied=next(iter(classes)),
                    question_text=(
                        f"Rank these targets in {disease['name']} by their "
                        f"{evidence_type} association score, highest first "
                        f"(break ties alphabetically by symbol): "
                        f"{', '.join(prompt_symbols)}."
                    ),
                    status="answered",
                    claims=[claim],
                    metadata={
                        "evidence_type": evidence_type,
                        "group_size": len(group),
                        "source_field": (
                            f"association.datatypeScores[{evidence_type}].score"
                        ),
                        "bands": [
                            target["association"]["band"] for target in prompt_targets
                        ],
                        "literature_available_counts": [
                            target["literatureEvidence"]["availableCount"]
                            for target in prompt_targets
                        ],
                    },
                )
            )
    return questions


def _build_multihop_questions(
    *,
    disease: dict[str, Any],
    targets: list[dict[str, Any]],
    plan: dict[str, Any],
    well_map: dict[str, bool],
    sampling_seed: int,
) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    slug = disease["slug"]
    evidence_type = plan["multi_hop_association"]
    base_pool = [
        target
        for target in targets
        if _has_datatype(target, evidence_type)
        and _tractability_value(
            target, _TRACTABILITY_MODALITY, _TRACTABILITY_LABEL
        )
        is not None
    ]
    well_pool = _sorted_targets([t for t in base_pool if well_map[t["id"]]])
    little_pool = _sorted_targets([t for t in base_pool if not well_map[t["id"]]])
    n_well, n_little = _class_counts(len(well_pool), len(little_pool), 12)

    selected: list[tuple[dict[str, Any], str]] = []
    for label, pool, need in (
        ("well", well_pool, n_well),
        ("little", little_pool, n_little),
    ):
        if need == 0:
            continue
        rng = _seeded_rng(sampling_seed, "multi-hop", slug, label)
        ordered = _shuffled(pool, rng)
        used_ids: set[str] = set()

        safety_pool = [t for t in ordered if t["safetyLiabilities"]]
        safety_quota = min(2, len(safety_pool), need)
        safety_picks = safety_pool[:safety_quota]
        used_ids.update(t["id"] for t in safety_picks)

        remaining = need - len(safety_picks)
        drug_pool = [
            t
            for t in ordered
            if t["id"] not in used_ids
            and t["drugAndClinicalCandidates"]["rows"]
        ]
        drug_quota = min(2, len(drug_pool), remaining)
        drug_picks = drug_pool[:drug_quota]
        used_ids.update(t["id"] for t in drug_picks)

        remaining = need - len(safety_picks) - len(drug_picks)
        plain_picks = [t for t in ordered if t["id"] not in used_ids][:remaining]
        if len(plain_picks) != remaining:
            raise ValueError("not enough multi-hop targets after subtype allocation")
        selected.extend((target, "safety") for target in safety_picks)
        selected.extend((target, "drug") for target in drug_picks)
        selected.extend((target, "tractability") for target in plain_picks)

    if len(selected) != 12:
        raise ValueError(f"expected 12 multi-hop targets, got {len(selected)}")

    for target, subtype in selected:
        symbol = target["approvedSymbol"]
        score = _datatype_score(target, evidence_type)
        tractability = _tractability_value(
            target, _TRACTABILITY_MODALITY, _TRACTABILITY_LABEL
        )
        assert score is not None
        assert tractability is not None
        claims: list[dict[str, Any]] = [
            _claim(
                "association_score",
                text=(
                    f"The {evidence_type} association score for {symbol} "
                    f"in {disease['name']} is {score}."
                ),
                subject=symbol,
                predicate=evidence_type,
                obj=score,
                evidence_ids=[target["id"]],
            ),
            _claim(
                "tractability",
                text=(
                    f"In {disease['name']}, the SM / Approved Drug tractability "
                    f"value for {symbol} is {str(tractability).lower()}."
                ),
                subject=symbol,
                predicate=(
                    f"tractability:{_TRACTABILITY_MODALITY}:{_TRACTABILITY_LABEL}"
                ),
                obj=tractability,
                evidence_ids=[target["id"]],
            ),
        ]
        metadata: dict[str, Any] = {
            "evidence_type": evidence_type,
            "band": target["association"]["band"],
            "source_field": f"association.datatypeScores[{evidence_type}].score",
            "literature_available_count": target["literatureEvidence"][
                "availableCount"
            ],
            "subtype": subtype,
            "tractability_key": (
                f"tractability:{_TRACTABILITY_MODALITY}:{_TRACTABILITY_LABEL}"
            ),
        }
        question_text = (
            f"For {symbol} in {disease['name']}, what is its {evidence_type} "
            f"association score, and what is the value (true or false) of its "
            f"SM / Approved Drug tractability record?"
        )
        if subtype == "safety":
            count = len(target["safetyLiabilities"])
            claims.append(
                _claim(
                    "safety_liability_count",
                    text=(
                        f"The snapshot lists {count} safety liability "
                        f"record(s) for {symbol}."
                    ),
                    subject=symbol,
                    predicate="safety_liability_count",
                    obj=count,
                    evidence_ids=[target["id"]],
                )
            )
            metadata["source_field"] += " + safetyLiabilities"
            metadata["safety_liability_count"] = count
            question_text += (
                " Also, how many safety liability records are listed for the target?"
            )
        elif subtype == "drug":
            stage_present = _has_clinical_stage(target, _DRUG_STAGE)
            claims.append(
                _claim(
                    "drug_stage_present",
                    text=(
                        f"Clinical candidate at stage {_DRUG_STAGE} for "
                        f"{symbol}: {str(stage_present).lower()}."
                    ),
                    subject=symbol,
                    predicate=f"has_clinical_stage:{_DRUG_STAGE}",
                    obj=stage_present,
                    evidence_ids=[target["id"]],
                )
            )
            metadata["source_field"] += " + drugAndClinicalCandidates"
            metadata["clinical_stage"] = _DRUG_STAGE
            metadata["clinical_stage_present"] = stage_present
            question_text += (
                f" Also, does it have a clinical candidate at the {_DRUG_STAGE} "
                f"stage (true or false)?"
            )
        questions.append(
            _question(
                question_id=_question_id(slug, "multi-hop", evidence_type, symbol),
                category="multi-hop",
                disease=disease,
                target_ids=[target["id"]],
                target_symbols=[symbol],
                well_studied=well_map[target["id"]],
                question_text=question_text,
                status="answered",
                claims=claims,
                metadata=metadata,
            )
        )
    return questions


def _build_evidence_limits_questions(
    *,
    disease: dict[str, Any],
    targets: list[dict[str, Any]],
    plan: dict[str, Any],
    well_map: dict[str, bool],
    sampling_seed: int,
) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    slug = disease["slug"]
    missing_types = [str(item) for item in plan["evidence_limits"]]
    base_count, remainder = divmod(12, len(missing_types))
    allocations = [
        (evidence_type, base_count + (1 if index < remainder else 0))
        for index, evidence_type in enumerate(missing_types)
    ]
    for evidence_type, count in allocations:
        pool = [t for t in targets if not _has_datatype(t, evidence_type)]
        rng = _seeded_rng(sampling_seed, "evidence-limits", slug, evidence_type)
        for target in _take_stratified(pool, count, rng, well_map):
            symbol = target["approvedSymbol"]
            questions.append(
                _question(
                    question_id=_question_id(
                        slug, "evidence-limits", evidence_type, symbol
                    ),
                    category="evidence-limits",
                    disease=disease,
                    target_ids=[target["id"]],
                    target_symbols=[symbol],
                    well_studied=well_map[target["id"]],
                    question_text=(
                        f"What is the {evidence_type} association score for "
                        f"{symbol} in {disease['name']}?"
                    ),
                    status="insufficient_evidence",
                    claims=[],
                    metadata={
                        "evidence_type": evidence_type,
                        "missing_evidence_type": evidence_type,
                        "band": target["association"]["band"],
                        "source_field": (
                            f"association.datatypeScores[{evidence_type}].score"
                        ),
                        "literature_available_count": target["literatureEvidence"][
                            "availableCount"
                        ],
                    },
                )
            )
    return questions


def _build_not_in_snapshot_questions(
    *,
    disease: dict[str, Any],
    targets: list[dict[str, Any]],
    plan: dict[str, Any],
    well_map: dict[str, bool],
    sampling_seed: int,
) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    slug = disease["slug"]
    not_in_snapshot = plan["not_in_snapshot"]
    evidence_type = str(not_in_snapshot["evidence_type"])
    requested_field = str(not_in_snapshot["requested_field"])
    pool = [t for t in targets if not _has_datatype(t, evidence_type)]
    rng = _seeded_rng(sampling_seed, "not-in-snapshot", slug, requested_field)
    for target in _take_stratified(pool, 12, rng, well_map):
        symbol = target["approvedSymbol"]
        if requested_field == "rna_expression_level":
            question_text = (
                f"What is the RNA expression level recorded for {symbol} "
                f"in {disease['name']}?"
            )
        elif requested_field == "somatic_mutation_evidence":
            question_text = (
                f"What somatic mutation evidence is recorded for {symbol} "
                f"in {disease['name']}?"
            )
        else:
            question_text = (
                f"What {requested_field} is recorded for {symbol} "
                f"in {disease['name']}?"
            )
        questions.append(
            _question(
                question_id=_question_id(
                    slug, "not-in-snapshot", requested_field, symbol
                ),
                category="not-in-snapshot",
                disease=disease,
                target_ids=[target["id"]],
                target_symbols=[symbol],
                well_studied=well_map[target["id"]],
                question_text=question_text,
                status="not_in_snapshot",
                claims=[],
                metadata={
                    "evidence_type": evidence_type,
                    "missing_evidence_type": evidence_type,
                    "requested_field": requested_field,
                    "band": target["association"]["band"],
                    "source_field": None,
                    "literature_available_count": target["literatureEvidence"][
                        "availableCount"
                    ],
                },
            )
        )
    return questions


def _validate_question_set(
    questions: Sequence[dict[str, Any]], config: dict[str, Any]
) -> None:
    diseases = [entry["slug"] for entry in config["diseases"]]
    expected_total = len(diseases) * len(CATEGORY_ORDER) * QUESTIONS_PER_CATEGORY
    if len(questions) != expected_total:
        raise ValueError(
            f"expected {expected_total} questions, generated {len(questions)}"
        )
    ids = [question["id"] for question in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("question ids are not unique")
    counts = Counter(
        (question["disease"], question["category"]) for question in questions
    )
    for slug in diseases:
        for category in CATEGORY_ORDER:
            if counts[(slug, category)] != QUESTIONS_PER_CATEGORY:
                raise ValueError(
                    f"expected {QUESTIONS_PER_CATEGORY} {category} questions "
                    f"for {slug}, got {counts[(slug, category)]}"
                )
    for question in questions:
        missing = REQUIRED_QUESTION_KEYS - set(question)
        if missing:
            raise ValueError(f"question {question.get('id')} missing {sorted(missing)}")
        if question["expected_status"] != question["expected_answer"]["status"]:
            raise ValueError(f"status mismatch for question {question['id']}")
        claims = question["expected_answer"]["claims"]
        if question["expected_status"] == "answered" and not claims:
            raise ValueError(f"answered question {question['id']} has no claims")
        if question["expected_status"] != "answered" and claims:
            raise ValueError(f"non-answered question {question['id']} has claims")


def _generate_questions(
    config: dict[str, Any], repo_root: Path
) -> list[dict[str, Any]]:
    well_studied_config = config["well_studied"]
    rule = well_studied_config["rule"]
    if rule != "literature_record_count":
        raise ValueError(f"unsupported well_studied rule: {rule!r}")
    min_records = int(well_studied_config["min_records"])
    sampling_seed = int(config["seeds"]["sampling"])

    all_questions: list[dict[str, Any]] = []
    for disease_entry in config["diseases"]:
        slug = disease_entry["slug"]
        plans = config.get("question_generation", {}).get("evidence_plans", {})
        if not isinstance(plans, dict):
            raise ValueError("question_generation.evidence_plans must be a mapping")
        plan = plans.get(slug)
        if plan is None:
            raise ValueError(f"no evidence plan for configured disease {slug!r}")
        payload = _load_json(repo_root / "data" / "snapshot" / slug / "targets.json")
        disease = payload["disease"]
        targets = payload["targets"]
        well_map = {
            target["id"]: _is_well_studied(target, min_records)
            for target in targets
        }
        common = {
            "disease": disease,
            "targets": targets,
            "plan": plan,
            "well_map": well_map,
            "sampling_seed": sampling_seed,
        }
        all_questions.extend(_build_lookup_questions(**common))
        all_questions.extend(_build_comparison_questions(**common))
        all_questions.extend(_build_multihop_questions(**common))
        all_questions.extend(_build_evidence_limits_questions(**common))
        all_questions.extend(_build_not_in_snapshot_questions(**common))

    all_questions.sort(key=lambda question: question["id"])
    _validate_question_set(all_questions, config)
    return all_questions


def generate_questions(repo_root: str | Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Generate and return the full deterministic question list."""
    root = Path(repo_root)
    config = load_config(root / "configs" / "default.yaml")
    return _generate_questions(config, root)


def split_questions(
    questions: Sequence[dict[str, Any]], seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratify into 7 dev / 5 test per disease and category."""
    cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for question in sorted(questions, key=lambda item: item["id"]):
        cells.setdefault((question["disease"], question["category"]), []).append(
            question
        )
    dev: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for (slug, category), cell in sorted(cells.items()):
        if len(cell) != QUESTIONS_PER_CATEGORY:
            raise ValueError(
                f"expected {QUESTIONS_PER_CATEGORY} questions for "
                f"{slug}/{category}, got {len(cell)}"
            )
        shuffled = list(cell)
        rng = _seeded_rng(seed, "split", slug, category)
        rng.shuffle(shuffled)
        dev.extend(shuffled[:DEV_PER_CELL])
        test.extend(shuffled[DEV_PER_CELL:])
    dev.sort(key=lambda item: item["id"])
    test.sort(key=lambda item: item["id"])
    return dev, test


def _count_summary(
    questions: Sequence[dict[str, Any]], diseases: Sequence[str]
) -> dict[str, Any]:
    return {
        "total": len(questions),
        "by_category": {
            category: sum(1 for q in questions if q["category"] == category)
            for category in CATEGORY_ORDER
        },
        "by_disease": {
            slug: sum(1 for q in questions if q["disease"] == slug)
            for slug in diseases
        },
        "by_category_disease": {
            category: {
                slug: sum(
                    1
                    for q in questions
                    if q["category"] == category and q["disease"] == slug
                )
                for slug in diseases
            }
            for category in CATEGORY_ORDER
        },
    }


def build_manifest(
    questions: Sequence[dict[str, Any]],
    dev_questions: Sequence[dict[str, Any]],
    test_questions: Sequence[dict[str, Any]],
    config: dict[str, Any],
    repo_root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Build the question-set manifest with canonical hashes and counts."""
    root = Path(repo_root)
    full_sorted = sorted(questions, key=lambda item: item["id"])
    dev_sorted = sorted(dev_questions, key=lambda item: item["id"])
    test_sorted = sorted(test_questions, key=lambda item: item["id"])
    diseases = [entry["slug"] for entry in config["diseases"]]
    snapshot_path = root / "data" / "snapshot" / "SNAPSHOT.json"
    config_path = root / "configs" / "default.yaml"
    well_config = config["well_studied"]
    return {
        "schema_version": 1,
        "seed": int(config["seeds"]["split"]),
        "sampling_seed": int(config["seeds"]["sampling"]),
        "categories": list(CATEGORY_ORDER),
        "diseases": diseases,
        "snapshot_file": "data/snapshot/SNAPSHOT.json",
        "snapshot_hash": sha256_file(snapshot_path),
        "config_file": "configs/default.yaml",
        "config_hash": sha256_file(config_path),
        "question_set_hash": sha256_json(full_sorted),
        "dev_hash": sha256_json(dev_sorted),
        "test_hash": sha256_json(test_sorted),
        "well_studied": {
            "rule": well_config["rule"],
            "min_records": int(well_config["min_records"]),
        },
        "counts": {
            "total": len(full_sorted),
            "by_category": {
                category: sum(
                    1 for q in full_sorted if q["category"] == category
                )
                for category in CATEGORY_ORDER
            },
            "by_disease": {
                slug: sum(1 for q in full_sorted if q["disease"] == slug)
                for slug in diseases
            },
            "by_category_disease": {
                category: {
                    slug: sum(
                        1
                        for q in full_sorted
                        if q["category"] == category and q["disease"] == slug
                    )
                    for slug in diseases
                }
                for category in CATEGORY_ORDER
            },
            "by_split": {
                "dev": _count_summary(dev_sorted, diseases),
                "test": _count_summary(test_sorted, diseases),
            },
        },
    }


def _write_jsonl(path: Path, questions: Sequence[dict[str, Any]]) -> None:
    lines = [
        json.dumps(question, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        for question in sorted(questions, key=lambda item: item["id"])
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_question_set(
    repo_root: str | Path = REPO_ROOT,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate and write the dev/test JSONL files and manifest."""
    root = Path(repo_root)
    config = load_config(root / "configs" / "default.yaml")
    questions = _generate_questions(config, root)
    dev, test = split_questions(questions, int(config["seeds"]["split"]))
    manifest = build_manifest(questions, dev, test, config, root)
    out_dir = Path(output_dir) if output_dir is not None else root / "evals"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "questions_dev.jsonl", dev)
    _write_jsonl(out_dir / "questions_test.jsonl", test)
    (out_dir / "questions_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """Regenerate the committed question files deterministically."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="repository root containing configs/ and data/snapshot/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="directory for question files (default: <repo-root>/evals)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    manifest = write_question_set(args.repo_root, args.output_dir)
    summary = {
        "total": manifest["counts"]["by_split"]["dev"]["total"]
        + manifest["counts"]["by_split"]["test"]["total"],
        "dev": manifest["counts"]["by_split"]["dev"]["total"],
        "test": manifest["counts"]["by_split"]["test"]["total"],
        "question_set_hash": manifest["question_set_hash"],
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
