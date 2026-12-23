"""Offline tests for rescoring stored evaluation results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.rescore_eval import main, rescore_file, rescore_result
from scripts.run_eval import build_analysis

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def _config() -> dict[str, Any]:
    loaded = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _question(question_id: str, category: str, status: str) -> dict[str, Any]:
    if status == "answered":
        expected = {
            "status": "answered",
            "claims": [
                {
                    "type": "association_score",
                    "subject": "TARGET_A",
                    "predicate": "genetic_association",
                    "object": 0.8,
                    "evidence_ids": ["rec-1"],
                }
            ],
        }
    else:
        expected = {"status": status, "claims": []}
    return {
        "id": question_id,
        "question": f"Question for {question_id}?",
        "category": category,
        "disease": "rheumatoid-arthritis",
        "well_studied": True,
        "expected_status": status,
        "expected_answer": expected,
        "metadata": {
            "missing_evidence_type": "animal_model",
            "requested_field": "animal_model_score",
        },
    }


def _answer_claim() -> dict[str, Any]:
    return {
        "text": "TARGET_A has a genetic association score of 0.8.",
        "type": "association_score",
        "subject": "TARGET_A",
        "predicate": "datatype_score.genetic_association",
        "object": 0.8,
        "evidence_ids": ["rec-1"],
    }


def _extra_claim() -> dict[str, Any]:
    return {
        "text": "TARGET_A has an overall association score of 0.5.",
        "type": "association_score",
        "subject": "TARGET_A",
        "predicate": "overall_association_score",
        "object": 0.5,
        "evidence_ids": ["rec-1"],
    }


def _trace_entry(record_ids: list[str]) -> dict[str, Any]:
    return {
        "tool": "get_association_evidence",
        "arguments": {"target": "TARGET_A"},
        "status": "ok",
        "record_ids": record_ids,
        "result_count": len(record_ids),
    }


def _write_trace(path: Path, entries: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(entry) for entry in entries) + "\n",
        encoding="utf-8",
    )
    return str(path)


def _synthetic_result(tmp_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    questions = {
        "q-answer": _question("q-answer", "lookup", "answered"),
        "q-refusal": _question("q-refusal", "evidence-limits", "insufficient_evidence"),
        "q-none": _question("q-none", "lookup", "answered"),
    }
    trace_answer = _write_trace(
        tmp_path / "traces" / "answer.jsonl",
        [_trace_entry(["rec-1"])],
    )
    trace_refusal = _write_trace(
        tmp_path / "traces" / "refusal.jsonl",
        [_trace_entry(["rec-1"])],
    )
    result = {
        "schema_version": 1,
        "mode": "baseline",
        "provenance": {
            "model": "stored-model",
            "configured_model": "cheap",
            "timestamp": "2026-01-01T00:00:00Z",
        },
        "settings": {"repeats": 1, "trace_dir": str(tmp_path / "traces")},
        "budget": {"stopped": False},
        "items": [
            {
                "config": "agent",
                "question_id": "q-answer",
                "category": "lookup",
                "disease": "rheumatoid-arthritis",
                "well_studied": True,
                "repeat": 1,
                "status": "completed",
                "answer": {
                    "verdict": "TARGET_A has a genetic association score of 0.8.",
                    "status": "answered",
                    "claims": [_answer_claim(), _extra_claim()],
                },
                "error": None,
                "schema_failure": None,
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "llm_calls": 2,
                "tool_calls": 1,
                "elapsed_seconds": 1.5,
                "trace_path": trace_answer,
                "outcome": "wrong",
                "correct": False,
                "success": False,
            },
            {
                "config": "agent",
                "question_id": "q-refusal",
                "category": "evidence-limits",
                "disease": "rheumatoid-arthritis",
                "well_studied": True,
                "repeat": 1,
                "status": "completed",
                "answer": {
                    "verdict": "No animal_model association score is recorded.",
                    "status": "answered",
                    "claims": [
                        {
                            "text": "animal_model datatype score is no_record; null.",
                            "type": "association_score",
                            "subject": "TARGET_A",
                            "predicate": "animal_model datatype_score",
                            "object": None,
                            "evidence_ids": ["rec-1"],
                        }
                    ],
                },
                "error": None,
                "schema_failure": None,
                "usage": {"input_tokens": 8, "output_tokens": 4, "total_tokens": 12},
                "input_tokens": 8,
                "output_tokens": 4,
                "total_tokens": 12,
                "llm_calls": 1,
                "tool_calls": 1,
                "elapsed_seconds": 0.5,
                "trace_path": trace_refusal,
                "outcome": "overclaim",
                "correct": False,
                "success": False,
            },
            {
                "config": "no_tools",
                "question_id": "q-none",
                "category": "lookup",
                "disease": "rheumatoid-arthritis",
                "well_studied": True,
                "repeat": 1,
                "status": "failed",
                "answer": None,
                "error": "RuntimeError: boom",
                "schema_failure": None,
                "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "llm_calls": 0,
                "tool_calls": 0,
                "elapsed_seconds": 0.1,
                "trace_path": str(tmp_path / "traces" / "missing.jsonl"),
                "outcome": "wrong",
                "correct": False,
                "success": False,
            },
        ],
    }
    return result, questions


def test_rescore_result_is_deterministic_and_makes_no_llm_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, questions = _synthetic_result(tmp_path)

    def fail_model_call(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("rescore must not call a model or tool")

    monkeypatch.setattr(
        "agent.client.create_llm_client",
        fail_model_call,
        raising=False,
    )
    monkeypatch.setattr(
        "agent.graph.TargetEvidenceAgent.run",
        fail_model_call,
        raising=False,
    )

    first = rescore_result(
        result,
        questions=questions,
        config=_config(),
        source_result=tmp_path / "result.json",
        record_indexes={
            "q-answer": {
                "rec-1": [
                    {
                        "type": "association_score",
                        "subject": "TARGET_A",
                        "predicate": "genetic_association",
                        "object": 0.8,
                    },
                    {
                        "type": "association_score",
                        "subject": "TARGET_A",
                        "predicate": "association_score",
                        "object": 0.5,
                    },
                ]
            },
            "q-refusal": {
                "rec-1": {
                    "type": "association_score",
                    "subject": "TARGET_A",
                    "predicate": "animal_model",
                    "object": 0.0,
                }
            },
        },
    )
    second = rescore_result(
        result,
        questions=questions,
        config=_config(),
        source_result=tmp_path / "result.json",
        record_indexes={
            "q-answer": {
                "rec-1": [
                    {
                        "type": "association_score",
                        "subject": "TARGET_A",
                        "predicate": "genetic_association",
                        "object": 0.8,
                    },
                    {
                        "type": "association_score",
                        "subject": "TARGET_A",
                        "predicate": "association_score",
                        "object": 0.5,
                    },
                ]
            },
            "q-refusal": {
                "rec-1": {
                    "type": "association_score",
                    "subject": "TARGET_A",
                    "predicate": "animal_model",
                    "object": 0.0,
                }
            },
        },
    )

    assert first == second
    assert first["mode"] == "rescored"
    assert first["provenance"] == result["provenance"]
    assert first["rescore"]["new_model_calls"] == 0
    assert first["rescore"]["source_result"] == str(tmp_path / "result.json")
    assert first["rescore"]["scoring_config_hash"]
    assert first["rescore"]["scoring_rules"] == _config()["scoring"]


def test_rescore_result_recomputes_outcomes_and_extra_supported_claims(
    tmp_path: Path,
) -> None:
    result, questions = _synthetic_result(tmp_path)
    record_indexes = {
        "q-answer": {
            "rec-1": [
                {
                    "type": "association_score",
                    "subject": "TARGET_A",
                    "predicate": "genetic_association",
                    "object": 0.8,
                },
                {
                    "type": "association_score",
                    "subject": "TARGET_A",
                    "predicate": "association_score",
                    "object": 0.5,
                },
            ]
        },
        "q-refusal": {
            "rec-1": {
                "type": "association_score",
                "subject": "TARGET_A",
                "predicate": "animal_model",
                "object": 0.0,
            }
        },
    }

    rescored = rescore_result(
        result,
        questions=questions,
        config=_config(),
        source_result=tmp_path / "result.json",
        record_indexes=record_indexes,
    )
    items = rescored["items"]

    answer_item = items[0]
    assert answer_item["outcome"] == "correct"
    assert answer_item["correct"] is True
    assert answer_item["success"] is True
    assert answer_item["scoring"]["matched_claim_indices"] == [0]
    assert answer_item["scoring"]["unexpected_claim_indices"] == [1]
    assert answer_item["extra_supported_claims"] == 1
    assert answer_item["extra_unsupported_claims"] == 0
    assert answer_item["extra_claim_indices"] == [1]
    assert answer_item["audit"]["supported_claims"] == 2
    assert answer_item["audit"]["misattributed_claims"] == 0
    assert answer_item["support_status"] == "supported"
    assert answer_item["total_claims"] == 2
    assert answer_item["claim_coverage"] == 1.0
    assert answer_item["evidence_support"] == 1.0
    # Non-scoring fields are preserved.
    assert answer_item["trace_path"] == result["items"][0]["trace_path"]
    assert answer_item["usage"] == result["items"][0]["usage"]
    assert answer_item["elapsed_seconds"] == result["items"][0]["elapsed_seconds"]
    assert answer_item["error"] is None
    assert answer_item["answer"] == result["items"][0]["answer"]

    refusal_item = items[1]
    assert refusal_item["outcome"] == "wrong_status_right_content"
    assert refusal_item["correct"] is False
    assert refusal_item["success"] is False
    assert refusal_item["scoring"]["content_right"] is True
    assert refusal_item["extra_supported_claims"] == 0
    assert refusal_item["extra_unsupported_claims"] == 1
    assert refusal_item["extra_claim_indices"] == [0]
    assert refusal_item["audit"]["total_claims"] == 1
    assert refusal_item["audit"]["misattributed_claims"] == 1
    assert refusal_item["support_status"] == "not_supported"
    # Extra unsupported/misattributed claims stay in audit totals/support.
    assert refusal_item["total_claims"] == 1
    assert refusal_item["evidence_support"] == 0.0

    failed_item = items[2]
    assert failed_item["status"] == "failed"
    assert failed_item["outcome"] == "wrong"
    assert failed_item["correct"] is False
    assert failed_item["success"] is False
    assert failed_item["audit"]["total_claims"] == 0
    assert failed_item["support_status"] == "no_checkable_claims"
    assert failed_item["extra_supported_claims"] == 0
    assert failed_item["extra_claim_indices"] == []
    assert failed_item["error"] == "RuntimeError: boom"

    analysis = rescored["analysis"]
    overall = analysis["overall"]
    assert overall["outcome_counts"]["correct"] == 1
    assert overall["outcome_counts"]["wrong_status_right_content"] == 1
    assert overall["correct_answers"] == 1
    assert overall["correct_refusals"] == 0
    assert overall["refusals"] == 0
    assert overall["refusal_rate"] == 0.0
    assert overall["wrong_status_right_content"] == 1
    assert overall["claim_audit"]["extra_supported_claims"] == 1
    assert overall["claim_audit"]["misattributed_claims"] == 1
    agent = analysis["by_configuration"]["agent"]
    assert agent["correct_answers"] == 1
    assert agent["wrong_status_right_content"] == 1
    assert agent["outcome_counts"]["wrong_status_right_content"] == 1
    assert agent["claim_audit"]["extra_supported_claims"] == 1


def test_rescore_result_uses_declared_refusal_statuses_from_config(
    tmp_path: Path,
) -> None:
    result, questions = _synthetic_result(tmp_path)
    config = _config()
    config["scoring"] = {
        **config["scoring"],
        "refusal_statuses": [*config["scoring"]["refusal_statuses"], "abstained"],
    }
    questions["q-refusal"]["expected_status"] = "abstained"
    questions["q-refusal"]["expected_answer"] = {
        "status": "abstained",
        "claims": [],
    }
    result["items"][1]["answer"] = {
        "verdict": "No animal_model association score is recorded.",
        "status": "abstained",
        "claims": [
            {
                "text": "animal_model datatype score is no_record; null.",
                "type": "association_score",
                "subject": "TARGET_A",
                "predicate": "animal_model datatype_score",
                "object": None,
                "evidence_ids": ["rec-1"],
            }
        ],
    }

    rescored = rescore_result(
        result,
        questions=questions,
        config=config,
        source_result=tmp_path / "result.json",
        record_indexes={
            "q-answer": {"rec-1": []},
            "q-refusal": {"rec-1": []},
        },
    )

    refusal_item = rescored["items"][1]
    assert refusal_item["outcome"] == "correct"
    assert refusal_item["correct"] is True
    overall = rescored["analysis"]["overall"]
    assert overall["refusals"] == 1
    assert overall["refusal_rate"] == pytest.approx(1 / 3)
    assert overall["correct_refusals"] == 1
    assert overall["correct_answers"] == 1


def test_rescore_file_cli_round_trip_and_read_only_input(tmp_path: Path) -> None:
    result, _ = _synthetic_result(tmp_path)
    questions_path = tmp_path / "questions.jsonl"
    questions = [
        _question("q-answer", "lookup", "answered"),
        _question("q-refusal", "evidence-limits", "insufficient_evidence"),
        _question("q-none", "lookup", "answered"),
    ]
    questions_path.write_text(
        "\n".join(json.dumps(question) for question in questions) + "\n",
        encoding="utf-8",
    )
    input_path = tmp_path / "stored.json"
    input_path.write_text(json.dumps(result), encoding="utf-8")
    original_bytes = input_path.read_bytes()
    output_path = tmp_path / "rescored.json"

    rescored = rescore_file(
        input_path,
        questions_path=questions_path,
        config_path=CONFIG_PATH,
        output_path=output_path,
    )

    assert input_path.read_bytes() == original_bytes
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved == rescored
    assert saved["mode"] == "rescored"
    assert saved["provenance"] == result["provenance"]
    assert saved["rescore"]["new_model_calls"] == 0
    assert len(saved["items"]) == 3

    second_output = tmp_path / "rescored_again.json"
    exit_code = main(
        [
            "--input",
            str(input_path),
            "--questions",
            str(questions_path),
            "--config",
            str(CONFIG_PATH),
            "--output",
            str(second_output),
        ]
    )
    assert exit_code == 0
    assert json.loads(second_output.read_text(encoding="utf-8")) == saved


def test_rescore_result_rebuilds_analysis_without_stored_analysis(
    tmp_path: Path,
) -> None:
    result, questions = _synthetic_result(tmp_path)
    result.pop("analysis", None)

    rescored = rescore_result(
        result,
        questions=questions,
        config=_config(),
        source_result=tmp_path / "result.json",
        record_indexes={"q-answer": {"rec-1": []}, "q-refusal": {"rec-1": []}},
    )

    assert rescored["analysis"] == build_analysis(
        rescored["items"],
        question_meta=questions,
        disease_slugs=["type-2-diabetes", "rheumatoid-arthritis"],
        budget_snapshot={"stopped": False},
        scoring_config=_config()["scoring"],
    )
