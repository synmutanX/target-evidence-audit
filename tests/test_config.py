"""Tests for the default configuration and environment template."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_default_config() -> dict:
    raw = (REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
    config = yaml.safe_load(raw)
    assert isinstance(config, dict)
    return config


def test_provider_and_model_defaults() -> None:
    config = _load_default_config()

    assert config["provider"] == "openai"
    assert config["model"] == "cheap"
    assert config["api_key_env"] == "OPENAI_API_KEY"
    assert config["base_url_env"] == "OPENAI_BASE_URL"


def test_budget_caps_are_positive() -> None:
    budget = _load_default_config()["budget"]

    for key in ("max_model_calls_per_run", "max_tokens_per_run", "max_cost_usd_per_run"):
        assert key in budget, f"missing budget cap: {key}"
        assert isinstance(budget[key], int | float)
        assert not isinstance(budget[key], bool)
        assert budget[key] > 0


def test_seeds_and_workers() -> None:
    config = _load_default_config()
    seeds = config["seeds"]

    assert seeds["split"] == 42
    assert seeds["sampling"] == 42
    assert isinstance(config["workers"], int)
    assert not isinstance(config["workers"], bool)
    assert config["workers"] > 0


def test_agent_settings() -> None:
    agent = _load_default_config()["agent"]

    assert agent["max_tool_calls"] > 0
    assert agent["max_output_tokens"] > 0
    assert agent["request_timeout_seconds"] > 0


def test_evaluation_settings() -> None:
    evaluation = _load_default_config()["evaluation"]

    assert evaluation["repeats"] > 0
    assert isinstance(evaluation["cache_dir"], str)
    assert evaluation["cache_dir"]


def test_exactly_two_diseases_with_names_and_slugs() -> None:
    diseases = _load_default_config()["diseases"]

    assert isinstance(diseases, list)
    assert len(diseases) == 2
    assert [(d["name"], d["slug"]) for d in diseases] == [
        ("type 2 diabetes", "type-2-diabetes"),
        ("rheumatoid arthritis", "rheumatoid-arthritis"),
    ]


def test_target_selection_rule_and_bands() -> None:
    selection = _load_default_config()["target_selection"]

    assert selection["rule"] == "stratified_association_bands"
    assert selection["count_per_disease"] == 50
    bands = selection["bands"]
    assert set(bands) == {"high", "medium", "low"}

    expected_bands = {
        "high": (20, 0.5, 1.0, True),
        "medium": (15, 0.2, 0.5, False),
        "low": (15, 0.0, 0.2, False),
    }
    for name, (count, score_min, score_max, max_inclusive) in expected_bands.items():
        band = bands[name]
        assert band["count"] == count
        assert band["score_min"] == score_min
        assert band["score_max"] == score_max
        assert band["score_max_inclusive"] is max_inclusive


def test_well_studied_threshold() -> None:
    well_studied = _load_default_config()["well_studied"]

    assert well_studied["rule"] == "literature_record_count"
    assert well_studied["min_records"] == 5


def test_scorer_rules_and_alias_map_are_declared() -> None:
    scoring = _load_default_config()["scoring"]

    assert scoring["numeric_tolerance"] == 0.001
    assert scoring["require_declared_status"] is True
    assert scoring["wrong_status_right_content_outcome"] == "wrong_status_right_content"
    assert scoring["rules"]["extra_claims"]["supported"] == (
        "extra_supported_claims_do_not_make_incorrect"
    )
    assert scoring["rules"]["extra_claims"]["not_supported"] == (
        "stay_misattributed_and_count_against_support"
    )
    assert scoring["rules"]["status"]["right_content_not_overclaim_or_hallucination"] is True
    assert {"correctness", "correct_answers", "correct_refusals", "refusal_rate"} <= set(
        scoring["rules"]["reporting"]["fields"]
    )
    aliases = scoring["predicate_aliases"]
    for canonical in (
        "association_score",
        "genetic_association",
        "literature",
        "clinical",
        "somatic_mutation",
        "animal_model",
        "rna_expression",
        "tractability:SM:Approved Drug",
        "has_clinical_stage:APPROVAL",
        "safety_liability_count",
    ):
        assert canonical in aliases
        assert canonical in aliases[canonical]


def test_env_example_lists_expected_keys_with_empty_values() -> None:
    lines = (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    entries = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = stripped.partition("=")
        assert separator == "=", f"malformed .env.example line: {line!r}"
        entries[key.strip()] = value.strip()

    assert set(entries) == {
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
    }
    assert all(value == "" for value in entries.values())
