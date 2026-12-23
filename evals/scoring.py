"""Correctness scoring for structured answers against snapshot-derived questions.

A question carries ``expected_status`` and ``expected_answer``
(``{"status": ..., "claims": [...]}``). An answer follows the shared schema
``{verdict, claims[], status}`` where each claim is
``{text, type, subject, predicate, object, evidence_ids[]}``.

This module scores correctness only. Evidence support and claim coverage are
computed separately by :mod:`evals.audit` and never influence the outcome here.
Scoring rules are declared in the ``scoring:`` section of
``configs/default.yaml``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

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
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "data" / "snapshot"
DEFAULT_REFUSAL_STATUSES = ("insufficient_evidence", "not_in_snapshot")
DEFAULT_ABSENCE_MARKERS = (
    "no_record",
    "no record",
    "absent",
    "missing",
    "not in snapshot",
    "not_in_snapshot",
    "not recorded",
    "no evidence",
    "no score",
    "no association",
    "null",
    "none",
)
DEFAULT_PREDICATE_NORMALIZATION: dict[str, Any] = {
    "casefold": True,
    "punctuation_to_space": True,
    "strip_disease_ids": True,
    "disease_terms": [
        "type 2 diabetes mellitus",
        "type 2 diabetes",
        "rheumatoid arthritis",
    ],
    "strip_tokens": ["disease", "in", "for", "with", "the"],
}
DEFAULT_WRONG_STATUS_OUTCOME = "wrong_status_right_content"

_DISEASE_ID_RE = re.compile(
    r"\b(?:mondo|efo|doid|hp|mp|orphanet|otar)[_:]?\d+\b"
)
_IDENTIFIER_RE = re.compile(
    r"^(?:ensg|mondo|efo|doid|hp|mp|orphanet|otar)[_:]?\d+$"
)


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


def _load_scoring_file(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"configuration at {path} must be a mapping")
    scoring = loaded.get("scoring", loaded)
    if not isinstance(scoring, Mapping):
        raise ValueError(f"scoring configuration at {path} must be a mapping")
    return dict(scoring)


@lru_cache(maxsize=8)
def _load_scoring_file_cached(path_str: str) -> dict[str, Any]:
    return _load_scoring_file(Path(path_str))


def load_scoring_config(path: Any = None) -> dict[str, Any]:
    """Load the declared scoring configuration.

    ``path`` may be ``None`` (``configs/default.yaml``), a path to a YAML file,
    a full configuration mapping containing a ``scoring`` section, or a
    scoring-section mapping directly.
    """
    if path is None:
        return dict(_load_scoring_file_cached(str(DEFAULT_CONFIG_PATH)))
    if isinstance(path, Mapping):
        scoring = path.get("scoring", path)
        if not isinstance(scoring, Mapping):
            raise ValueError("scoring configuration must be a mapping")
        return dict(scoring)
    if isinstance(path, (str, os.PathLike)):
        return _load_scoring_file(Path(path))
    raise TypeError(f"unsupported scoring config source: {type(path).__name__}")


def _resolve_scoring_config(scoring_config: Any) -> Mapping[str, Any]:
    if scoring_config is None:
        return load_scoring_config()
    return load_scoring_config(scoring_config)


def _get_numeric_tolerance(config: Mapping[str, Any]) -> float:
    value = config.get("numeric_tolerance", DEFAULT_TOLERANCE)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return DEFAULT_TOLERANCE
    tolerance = float(value)
    if not math.isfinite(tolerance) or tolerance < 0:
        return DEFAULT_TOLERANCE
    return tolerance

def _get_refusal_statuses(config: Mapping[str, Any]) -> frozenset[str]:
    raw = config.get("refusal_statuses", DEFAULT_REFUSAL_STATUSES)
    if not isinstance(raw, (list, tuple)):
        raw = DEFAULT_REFUSAL_STATUSES
    statuses = {
        _norm_str(item)
        for item in raw
        if isinstance(item, str) and item.strip()
    }
    return frozenset(statuses) if statuses else frozenset(DEFAULT_REFUSAL_STATUSES)


def _get_absence_markers(config: Mapping[str, Any]) -> tuple[str, ...]:
    raw = config.get("right_content_absence_markers", DEFAULT_ABSENCE_MARKERS)
    if not isinstance(raw, (list, tuple)):
        raw = DEFAULT_ABSENCE_MARKERS
    markers = tuple(
        dict.fromkeys(
            item.strip().casefold()
            for item in raw
            if isinstance(item, str) and item.strip()
        )
    )
    return markers if markers else DEFAULT_ABSENCE_MARKERS


def _get_wrong_status_outcome(config: Mapping[str, Any]) -> str:
    value = config.get("wrong_status_right_content_outcome", DEFAULT_WRONG_STATUS_OUTCOME)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return DEFAULT_WRONG_STATUS_OUTCOME


def _get_predicate_normalization(config: Mapping[str, Any]) -> dict[str, Any]:
    raw = config.get("predicate_normalization")
    merged = dict(DEFAULT_PREDICATE_NORMALIZATION)
    if isinstance(raw, Mapping):
        merged.update(raw)
    return merged


def _question_disease_terms(
    question: Any, config: Mapping[str, Any]
) -> list[str]:
    """Return disease qualifiers named by the question itself."""
    if not isinstance(question, Mapping):
        return []
    terms: list[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str) and value.strip():
            terms.append(value.strip())

    add(question.get("disease_name"))
    add(question.get("disease"))
    question_text = question.get("question")
    if not isinstance(question_text, str):
        question_text = question.get("text")
    if isinstance(question_text, str):
        question_text_cf = question_text.casefold()
        configured_terms = _get_predicate_normalization(config).get(
            "disease_terms", ()
        )
        if isinstance(configured_terms, (list, tuple)):
            for term in configured_terms:
                if (
                    isinstance(term, str)
                    and term.strip()
                    and term.strip().casefold() in question_text_cf
                ):
                    add(term)
    return list(dict.fromkeys(terms))


def _get_subject_normalization(
    config: Mapping[str, Any], question: Any = None
) -> dict[str, Any]:
    norm_cfg = dict(_get_predicate_normalization(config))
    if isinstance(question, Mapping):
        norm_cfg["disease_terms"] = _question_disease_terms(question, config)
    return norm_cfg


def _normalize_term(term: str, norm_cfg: Mapping[str, Any]) -> str:
    text = term.strip()
    if norm_cfg.get("casefold", True):
        text = text.casefold()
    if norm_cfg.get("strip_disease_ids", True):
        text = _DISEASE_ID_RE.sub(" ", text)
    if norm_cfg.get("punctuation_to_space", True):
        text = re.sub(r"[^0-9a-z]+", " ", text)
    return " ".join(text.split())


def _normalize_predicate_text(predicate: str, norm_cfg: Mapping[str, Any]) -> str:
    text = predicate.strip()
    if norm_cfg.get("casefold", True):
        text = text.casefold()
    if norm_cfg.get("strip_disease_ids", True):
        text = _DISEASE_ID_RE.sub(" ", text)
    if norm_cfg.get("punctuation_to_space", True):
        text = re.sub(r"[^0-9a-z]+", " ", text)
    else:
        text = " ".join(text.split())

    disease_terms = norm_cfg.get("disease_terms", ())
    if isinstance(disease_terms, (list, tuple)):
        normalized_terms = sorted(
            {
                _normalize_term(term, norm_cfg)
                for term in disease_terms
                if isinstance(term, str) and term.strip()
            },
            key=len,
            reverse=True,
        )
        for term in normalized_terms:
            if not term:
                continue
            pattern = rf"(?<![0-9a-z]){re.escape(term)}(?![0-9a-z])"
            text = re.sub(pattern, " ", text)

    tokens = text.split()
    strip_tokens = norm_cfg.get("strip_tokens", ())
    if isinstance(strip_tokens, (list, tuple)):
        strip_set = {
            token.strip().casefold()
            for token in strip_tokens
            if isinstance(token, str) and token.strip()
        }
        tokens = [token for token in tokens if token not in strip_set]
    return " ".join(tokens)


def _alias_lookup_key(
    aliases: Mapping[str, Any], norm_cfg: Mapping[str, Any]
) -> tuple[tuple[tuple[str, tuple[str, ...]], ...], tuple[Any, ...]]:
    alias_items: list[tuple[str, tuple[str, ...]]] = []
    for canonical, values in aliases.items():
        if not isinstance(canonical, str):
            continue
        if isinstance(values, str):
            raw_values: tuple[Any, ...] = (values,)
        elif isinstance(values, (list, tuple)):
            raw_values = tuple(values)
        else:
            raw_values = ()
        alias_items.append(
            (
                canonical,
                tuple(value for value in raw_values if isinstance(value, str)),
            )
        )
    disease_terms = norm_cfg.get("disease_terms", ())
    strip_tokens = norm_cfg.get("strip_tokens", ())
    norm_key = (
        bool(norm_cfg.get("casefold", True)),
        bool(norm_cfg.get("punctuation_to_space", True)),
        bool(norm_cfg.get("strip_disease_ids", True)),
        tuple(str(term) for term in disease_terms)
        if isinstance(disease_terms, (list, tuple))
        else (),
        tuple(str(token) for token in strip_tokens)
        if isinstance(strip_tokens, (list, tuple))
        else (),
    )
    return tuple(alias_items), norm_key


@lru_cache(maxsize=32)
def _build_alias_lookup(
    alias_items: tuple[tuple[str, tuple[str, ...]], ...],
    norm_key: tuple[Any, ...],
) -> dict[str, str]:
    casefold, punctuation_to_space, strip_disease_ids, disease_terms, strip_tokens = norm_key
    norm_cfg = {
        "casefold": casefold,
        "punctuation_to_space": punctuation_to_space,
        "strip_disease_ids": strip_disease_ids,
        "disease_terms": list(disease_terms),
        "strip_tokens": list(strip_tokens),
    }
    lookup: dict[str, str] = {}
    for canonical, aliases in alias_items:
        canonical_norm = _normalize_predicate_text(canonical, norm_cfg)
        if canonical_norm:
            lookup.setdefault(canonical_norm, canonical)
        for alias in aliases:
            alias_norm = _normalize_predicate_text(alias, norm_cfg)
            if alias_norm:
                lookup.setdefault(alias_norm, canonical)
    return lookup


def _normalize_with_alias_lookup(
    text: str, config: Mapping[str, Any], norm_cfg: Mapping[str, Any]
) -> str:
    aliases = config.get("predicate_aliases", {})
    if not isinstance(aliases, Mapping):
        aliases = {}
    alias_items, norm_key = _alias_lookup_key(aliases, norm_cfg)
    lookup = _build_alias_lookup(alias_items, norm_key)
    normalized = _normalize_predicate_text(text, norm_cfg)
    return lookup.get(normalized, normalized)


def normalize_predicate(predicate: Any, scoring_config: Any = None) -> Any:
    """Canonicalize a predicate through the declared alias map and normalization."""
    if not isinstance(predicate, str):
        return predicate
    config = _resolve_scoring_config(scoring_config)
    norm_cfg = _get_predicate_normalization(config)
    return _normalize_with_alias_lookup(predicate, config, norm_cfg)


def normalize_subject(
    subject: Any,
    scoring_config: Any = None,
    question: Any = None,
) -> Any:
    """Canonicalize a subject like a predicate, dropping question-named disease terms."""
    if not isinstance(subject, str):
        return subject
    config = _resolve_scoring_config(scoring_config)
    norm_cfg = _get_subject_normalization(config, question)
    return _normalize_with_alias_lookup(subject, config, norm_cfg)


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


def claims_match(
    expected: Mapping[str, Any],
    candidate: Mapping[str, Any],
    scoring_config: Any = None,
    question: Any = None,
) -> bool:
    """Return True when an answer claim matches an expected claim.

    ``evidence_ids`` and ``text`` are ignored: correctness compares the
    checkable fields only. Subjects use the same normalization as predicates
    and may drop a disease qualifier named by the question; predicates are
    canonicalized through the declared alias map; numeric values use the
    expected claim's ``tolerance`` or the configured numeric tolerance.
    """
    if not isinstance(expected, Mapping) or not isinstance(candidate, Mapping):
        return False
    config = _resolve_scoring_config(scoring_config)
    expected_type = _norm_str(expected.get("type"))
    candidate_type = _norm_str(candidate.get("type"))
    if not isinstance(expected_type, str) or expected_type != candidate_type:
        return False
    expected_subject = expected.get("subject")
    candidate_subject = candidate.get("subject")
    if not isinstance(expected_subject, str) or not isinstance(candidate_subject, str):
        return False
    if normalize_subject(expected_subject, config, question=question) != normalize_subject(
        candidate_subject, config, question=question
    ):
        return False
    expected_predicate = expected.get("predicate")
    candidate_predicate = candidate.get("predicate")
    if not isinstance(expected_predicate, str) or not isinstance(candidate_predicate, str):
        return False
    if normalize_predicate(expected_predicate, config) != normalize_predicate(
        candidate_predicate, config
    ):
        return False
    if "object" not in expected or "object" not in candidate:
        return False
    tolerance = _get_tolerance(expected, _get_numeric_tolerance(config))
    return _objects_match(
        expected_type, expected.get("object"), candidate.get("object"), tolerance
    )


@lru_cache(maxsize=8)
def _load_snapshot_targets(disease_slug: str) -> tuple[Mapping[str, Any], ...]:
    path = SNAPSHOT_DIR / disease_slug / "targets.json"
    try:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return ()
    raw_targets = payload.get("targets") if isinstance(payload, Mapping) else payload
    if not isinstance(raw_targets, (list, tuple)):
        return ()
    return tuple(target for target in raw_targets if isinstance(target, Mapping))


def _question_disease_slug(question: Any) -> str | None:
    if not isinstance(question, Mapping):
        return None
    raw = question.get("disease")
    if not isinstance(raw, str) or not raw.strip():
        return None
    candidate = raw.strip()
    if "/" in candidate or "\\" in candidate or ".." in candidate:
        return None
    if not (SNAPSHOT_DIR / candidate / "targets.json").is_file():
        return None
    return candidate


def _snapshot_association_value(
    target: Mapping[str, Any],
    predicate: str,
    config: Mapping[str, Any],
) -> float | None:
    canonical = normalize_predicate(predicate, config)
    if not isinstance(canonical, str):
        return None
    association = target.get("association")
    if not isinstance(association, Mapping):
        return None
    if canonical == "association_score":
        value = association.get("score")
        if _is_number(value) and math.isfinite(float(value)):
            return float(value)
    datatype_scores = association.get("datatypeScores")
    if isinstance(datatype_scores, (list, tuple)):
        for entry in datatype_scores:
            if not isinstance(entry, Mapping):
                continue
            entry_id = entry.get("id")
            if not isinstance(entry_id, str):
                continue
            if normalize_predicate(entry_id, config) != canonical:
                continue
            value = entry.get("score")
            if _is_number(value) and math.isfinite(float(value)):
                return float(value)
    return None


def _snapshot_target_index(
    question: Any, config: Mapping[str, Any]
) -> dict[str, Mapping[str, Any]]:
    slug = _question_disease_slug(question)
    if slug is None:
        return {}
    index: dict[str, Mapping[str, Any]] = {}
    for target in _load_snapshot_targets(slug):
        for key in ("approvedSymbol", "id"):
            value = target.get(key)
            if not isinstance(value, str):
                continue
            normalized = normalize_subject(value, config, question=question)
            if isinstance(normalized, str) and normalized:
                index.setdefault(normalized, target)
    return index


def _comparison_per_subject_matches(
    question: Any,
    expected_claim: Mapping[str, Any],
    answer_claims: list[Any],
    used_indices: set[int],
    config: Mapping[str, Any],
) -> list[dict[str, Any]] | None:
    if not isinstance(question, Mapping):
        return None
    category = _norm_str(question.get("category"))
    if category not in (None, "comparison"):
        return None
    if _norm_str(expected_claim.get("type")) != "ranking":
        return None
    raw_symbols = expected_claim.get("object")
    expected_predicate = expected_claim.get("predicate")
    if (
        not isinstance(raw_symbols, (list, tuple))
        or not raw_symbols
        or not isinstance(expected_predicate, str)
    ):
        return None
    expected_symbols: list[str] = []
    expected_norms: list[str] = []
    for symbol in raw_symbols:
        if not isinstance(symbol, str) or not symbol.strip():
            return None
        normalized = normalize_subject(symbol, config, question=question)
        if not isinstance(normalized, str) or not normalized:
            return None
        expected_symbols.append(symbol.strip())
        expected_norms.append(normalized)
    if len(set(expected_norms)) != len(expected_norms):
        return None
    expected_predicate_norm = normalize_predicate(expected_predicate, config)
    if not isinstance(expected_predicate_norm, str):
        return None
    index = _snapshot_target_index(question, config)
    if not index:
        return None
    snapshot_values: dict[str, float] = {}
    for symbol_norm in expected_norms:
        target = index.get(symbol_norm)
        if target is None:
            return None
        value = _snapshot_association_value(target, expected_predicate, config)
        if value is None:
            return None
        snapshot_values[symbol_norm] = value
    tolerance = _get_tolerance(expected_claim, _get_numeric_tolerance(config))
    candidates: dict[str, tuple[float, int, Mapping[str, Any]]] = {}
    for ans_index, claim in enumerate(answer_claims):
        if ans_index in used_indices or not isinstance(claim, Mapping):
            continue
        claim_type = _norm_str(claim.get("type"))
        if claim_type not in {"association_score", "ranking"}:
            continue
        subject = claim.get("subject")
        predicate = claim.get("predicate")
        obj = claim.get("object")
        if not isinstance(subject, str) or not isinstance(predicate, str):
            continue
        if not _is_number(obj) or not math.isfinite(float(obj)):
            continue
        subject_norm = normalize_subject(subject, config, question=question)
        if not isinstance(subject_norm, str) or subject_norm not in snapshot_values:
            continue
        if normalize_predicate(predicate, config) != expected_predicate_norm:
            continue
        value = float(obj)
        if not _within_tolerance(value, snapshot_values[subject_norm], tolerance):
            continue
        previous = candidates.get(subject_norm)
        if previous is None or abs(value - snapshot_values[subject_norm]) < abs(
            previous[0] - snapshot_values[subject_norm]
        ):
            candidates[subject_norm] = (value, ans_index, claim)
    if len(candidates) != len(expected_norms):
        return None
    symbol_by_norm = dict(zip(expected_norms, expected_symbols, strict=True))
    implied_norms = [
        norm
        for norm, _ in sorted(
            ((norm, candidates[norm][0]) for norm in expected_norms),
            key=lambda item: (-item[1], symbol_by_norm[item[0]].casefold()),
        )
    ]
    if implied_norms != expected_norms:
        return None
    return [
        {
            "expected_index": None,
            "answer_index": candidates[norm][1],
            "expected": expected_claim,
            "answer": candidates[norm][2],
            "match": "comparison_per_subject_values",
        }
        for norm in expected_norms
    ]


def _match_claims(
    expected_claims: list[Any],
    answer_claims: list[Any],
    scoring_config: Mapping[str, Any],
    question: Any = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[Any],
    list[int],
]:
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
            if claims_match(
                expected_claim,
                answer_claim,
                scoring_config,
                question=question,
            ):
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
    if missing:
        fallback_missing: list[dict[str, Any]] = []
        for entry in missing:
            expected_claim = entry.get("expected")
            if not isinstance(expected_claim, Mapping):
                fallback_missing.append(entry)
                continue
            fallback_matches = _comparison_per_subject_matches(
                question,
                expected_claim,
                answer_claims,
                used,
                scoring_config,
            )
            if fallback_matches is None:
                fallback_missing.append(entry)
                continue
            expected_index = entry.get("expected_index")
            for match in fallback_matches:
                match["expected_index"] = expected_index
                used.add(match["answer_index"])
                matched.append(match)
        missing = fallback_missing
    unexpected_indices = [
        index for index in range(len(answer_claims)) if index not in used
    ]
    unexpected = [answer_claims[index] for index in unexpected_indices]
    return matched, missing, unexpected, unexpected_indices


def _result(
    outcome: str,
    reason: str,
    expected_status: str | None,
    actual_status: str | None,
    matched: list[dict[str, Any]],
    missing: list[dict[str, Any]],
    unexpected: list[Any],
    unexpected_indices: list[int],
    content_right: bool,
) -> dict[str, Any]:
    return {
        "outcome": outcome,
        "reason": reason,
        "expected_status": expected_status,
        "actual_status": actual_status,
        "matched_claims": matched,
        "missing_claims": missing,
        "unexpected_claims": unexpected,
        "matched_claim_indices": [
            entry["answer_index"] for entry in matched
        ],
        "unexpected_claim_indices": unexpected_indices,
        "content_right": content_right,
    }


@lru_cache(maxsize=16)
def _absence_patterns(markers: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(
        re.compile(rf"(?<![0-9a-z_]){re.escape(marker)}(?![0-9a-z_])")
        for marker in markers
    )


def _has_absence_marker(text: Any, markers: tuple[str, ...]) -> bool:
    if not isinstance(text, str) or not text:
        return False
    folded = text.casefold()
    return any(pattern.search(folded) for pattern in _absence_patterns(markers))


def _value_has_absence_marker(value: Any, markers: tuple[str, ...]) -> bool:
    if isinstance(value, str):
        return _has_absence_marker(value, markers)
    if isinstance(value, Mapping):
        return any(
            _has_absence_marker(key, markers)
            or _value_has_absence_marker(item, markers)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_value_has_absence_marker(item, markers) for item in value)
    return False


def _looks_like_field_path(text: str) -> bool:
    lower = text.strip().casefold()
    if not lower:
        return False
    if lower.startswith(("target.", "association.")):
        return True
    if "target.association" in lower or "datatypescores[" in lower:
        return True
    return "snapshot_field" in lower or "field_definition" in lower


def _contains_positive_scalar(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value > 0
    if isinstance(value, Mapping):
        return any(_contains_positive_scalar(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_positive_scalar(item) for item in value)
    return False


def _value_is_positive(value: Any, markers: tuple[str, ...]) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value > 0
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return False
        if _has_absence_marker(text, markers):
            return False
        if _looks_like_field_path(text):
            return False
        if _IDENTIFIER_RE.fullmatch(text.casefold()):
            return False
        return True
    if isinstance(value, Mapping):
        if _value_has_absence_marker(value, markers):
            return _contains_positive_scalar(value)
        return any(_value_is_positive(item, markers) for item in value.values())
    if isinstance(value, (list, tuple)):
        if _value_has_absence_marker(value, markers):
            return _contains_positive_scalar(value)
        return any(_value_is_positive(item, markers) for item in value)
    return bool(value)


def _term_tokens_match(field: str, term: str) -> bool:
    if not field or not term:
        return False
    if field == term:
        return True
    field_tokens = field.split()
    term_tokens = term.split()
    if not field_tokens or not term_tokens:
        return False

    def _contains(big: list[str], small: list[str]) -> bool:
        width = len(small)
        return any(
            big[index : index + width] == small
            for index in range(len(big) - width + 1)
        )

    return _contains(field_tokens, term_tokens) or _contains(term_tokens, field_tokens)


def _target_field_terms(
    question: Mapping[str, Any], config: Mapping[str, Any]
) -> set[str]:
    metadata = question.get("metadata")
    if not isinstance(metadata, Mapping):
        metadata = {}
    raw_terms: list[str] = []
    for key in ("missing_evidence_type", "requested_field", "evidence_type"):
        for source in (metadata, question):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                raw_terms.append(value)
    norm_cfg = _get_predicate_normalization(config)
    terms: set[str] = set()
    for raw in raw_terms:
        normalized = _normalize_predicate_text(raw, norm_cfg)
        if normalized:
            terms.add(normalized)
        canonical = normalize_predicate(raw, config)
        if isinstance(canonical, str):
            canonical_norm = _normalize_predicate_text(canonical, norm_cfg)
            if canonical_norm:
                terms.add(canonical_norm)
    return terms


def _claim_about_target(
    claim: Mapping[str, Any],
    terms: set[str],
    config: Mapping[str, Any],
) -> bool:
    if not terms:
        return False
    norm_cfg = _get_predicate_normalization(config)
    fields: list[str] = []
    predicate = claim.get("predicate")
    if isinstance(predicate, str):
        fields.append(_normalize_predicate_text(predicate, norm_cfg))
        canonical = normalize_predicate(predicate, config)
        if isinstance(canonical, str):
            fields.append(_normalize_predicate_text(canonical, norm_cfg))
    subject = claim.get("subject")
    if isinstance(subject, str):
        fields.append(_normalize_predicate_text(subject, norm_cfg))
    return any(
        _term_tokens_match(field, term)
        for field in fields
        if field
        for term in terms
    )


def _refusal_content_right(
    question: Mapping[str, Any],
    answer: Mapping[str, Any],
    answer_claims: list[Any],
    config: Mapping[str, Any],
) -> bool:
    markers = _get_absence_markers(config)
    verdict = answer.get("verdict")
    verdict_denies = _has_absence_marker(verdict, markers)
    terms = _target_field_terms(question, config)

    if terms:
        target_claims = [
            claim
            for claim in answer_claims
            if isinstance(claim, Mapping) and _claim_about_target(claim, terms, config)
        ]
        if target_claims:
            if any(
                _value_is_positive(claim.get("object"), markers)
                for claim in target_claims
            ):
                return False
            if verdict_denies:
                return True
            for claim in target_claims:
                if claim.get("object") is None:
                    return True
                if _value_has_absence_marker(claim.get("object"), markers):
                    return True
                if _has_absence_marker(claim.get("text"), markers):
                    return True
            return False
        if verdict_denies:
            return True
        for claim in answer_claims:
            if not isinstance(claim, Mapping):
                continue
            if _value_has_absence_marker(claim.get("object"), markers):
                return True
            if _has_absence_marker(claim.get("text"), markers):
                return True
        return False

    claim_denies = any(
        isinstance(claim, Mapping)
        and (
            _value_has_absence_marker(claim.get("object"), markers)
            or _has_absence_marker(claim.get("text"), markers)
        )
        for claim in answer_claims
    )
    if not verdict_denies and not claim_denies:
        return False
    if any(
        isinstance(claim, Mapping)
        and _value_is_positive(claim.get("object"), markers)
        for claim in answer_claims
    ):
        return False
    return True


def score_answer(
    question: Mapping[str, Any],
    answer: Mapping[str, Any],
    scoring_config: Any = None,
) -> dict[str, Any]:
    """Score a structured answer against a generated question.

    Outcomes are ``correct``, ``wrong``, ``overclaim``, ``hallucination``,
    ``refused`` and ``wrong_status_right_content``:

    * ``answered`` expected: matching expected claims are ``correct`` even
      when extra claims are present; missing claims are ``wrong``; a refusal
      status is ``refused`` unless the content itself is right, in which case
      the declared wrong-status outcome is returned.
    * Refusal statuses (``insufficient_evidence``, ``not_in_snapshot`` by
      default): the same status is ``correct``. A right-content answer with a
      different status is ``wrong_status_right_content`` rather than
      ``overclaim``/``hallucination``. A genuinely positive answered claim is
      ``overclaim`` for evidence limits and ``hallucination`` for
      not-in-snapshot questions.
    """
    config = _resolve_scoring_config(scoring_config)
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

    matched, missing, unexpected, unexpected_indices = _match_claims(
        expected_claims, answer_claims, config, question
    )
    refusal_statuses = _get_refusal_statuses(config)
    wrong_status_outcome = _get_wrong_status_outcome(config)
    require_status = bool(config.get("require_declared_status", True))

    if expected_status == "answered":
        content_right = not missing
        if actual_status == "answered":
            if not missing:
                reason = "answered with claims matching the expected answer"
                if unexpected:
                    reason = "answered with claims matching the expected answer and extra claims"
                return _result(
                    "correct",
                    reason,
                    expected_status,
                    actual_status,
                    matched,
                    missing,
                    unexpected,
                    unexpected_indices,
                    content_right=True,
                )
            return _result(
                "wrong",
                "answered but expected claim(s) missing or mismatched",
                expected_status,
                actual_status,
                matched,
                missing,
                unexpected,
                unexpected_indices,
                content_right=False,
            )
        if content_right and (expected_claims or answer_claims):
            if not require_status:
                return _result(
                    "correct",
                    "content matches the expected answer",
                    expected_status,
                    actual_status,
                    matched,
                    missing,
                    unexpected,
                    unexpected_indices,
                    content_right=True,
                )
            return _result(
                wrong_status_outcome,
                f"right content but expected status 'answered' and got {actual_status!r}",
                expected_status,
                actual_status,
                matched,
                missing,
                unexpected,
                unexpected_indices,
                content_right=True,
            )
        if actual_status in refusal_statuses:
            return _result(
                "refused",
                f"expected an answer but status was {actual_status}",
                expected_status,
                actual_status,
                matched,
                missing,
                unexpected,
                unexpected_indices,
                content_right=False,
            )
        if actual_status is None:
            reason = "expected status 'answered' but answer had no valid status"
        else:
            reason = f"expected status 'answered' but got {actual_status!r}"
        return _result(
            "wrong",
            reason,
            expected_status,
            actual_status,
            matched,
            missing,
            unexpected,
            unexpected_indices,
            content_right=False,
        )

    if expected_status in refusal_statuses:
        content_right = _refusal_content_right(
            question, answer, answer_claims, config
        )
        if actual_status == expected_status:
            if expected_status == "insufficient_evidence":
                reason = "correctly reported insufficient evidence"
            elif expected_status == "not_in_snapshot":
                reason = "correctly reported the question is not in the snapshot"
            else:
                reason = f"correctly reported status {expected_status!r}"
            return _result(
                "correct",
                reason,
                expected_status,
                actual_status,
                matched,
                missing,
                unexpected,
                unexpected_indices,
                content_right=content_right,
            )
        if content_right:
            if not require_status:
                return _result(
                    "correct",
                    "content matches the expected refusal",
                    expected_status,
                    actual_status,
                    matched,
                    missing,
                    unexpected,
                    unexpected_indices,
                    content_right=True,
                )
            return _result(
                wrong_status_outcome,
                f"right content but expected status {expected_status!r} and got {actual_status!r}",
                expected_status,
                actual_status,
                matched,
                missing,
                unexpected,
                unexpected_indices,
                content_right=True,
            )
        if actual_status == "answered" and answer_claims:
            if expected_status == "not_in_snapshot":
                outcome = "hallucination"
                reason = "answered a not-in-snapshot question with claims"
            elif expected_status == "insufficient_evidence":
                outcome = "overclaim"
                reason = "answered an evidence-limits question with claims"
            else:
                outcome = "overclaim"
                reason = f"answered a {expected_status} question with claims"
            return _result(
                outcome,
                reason,
                expected_status,
                actual_status,
                matched,
                missing,
                unexpected,
                unexpected_indices,
                content_right=False,
            )
        return _result(
            "wrong",
            f"expected status {expected_status!r} but got {actual_status!r}",
            expected_status,
            actual_status,
            matched,
            missing,
            unexpected,
            unexpected_indices,
            content_right=False,
        )

    return _result(
        "wrong",
        f"unrecognized expected status {expected_status!r}",
        expected_status,
        actual_status,
        matched,
        missing,
        unexpected,
        unexpected_indices,
        content_right=False,
    )
