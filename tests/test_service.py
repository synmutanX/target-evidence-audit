"""Offline FastAPI service tests with a fake LLM and local snapshot data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from agent.client import LLMClientError
from agent.models import LLMResponse, ToolCall, ToolDefinition, Usage
from mcp_server.store import SnapshotStore
from service.app import app as module_app
from service.app import create_app
from service.runtime import build_service_settings, resolve_question_category

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshot"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
QUESTIONS_PATH = REPO_ROOT / "evals" / "questions_dev.jsonl"

CANARY = "sk-" + "service-canary-" + "0123456789abcdef"
ENV_CANARY = "plain-env-key-canary-0123456789"
DOTENV_CANARY = "plain-dotenv-key-canary-0123456789"


@pytest.fixture(scope="module")
def snapshot_store() -> SnapshotStore:
    return SnapshotStore(SNAPSHOT_DIR)


def _read_disease_payload(disease_slug: str, filename: str) -> dict[str, Any]:
    path = SNAPSHOT_DIR / disease_slug / filename
    return json.loads(path.read_text(encoding="utf-8"))


def _ra_target(symbol: str) -> dict[str, Any]:
    payload = _read_disease_payload("rheumatoid-arthritis", "targets.json")
    for target in payload["targets"]:
        if target.get("approvedSymbol") == symbol:
            return target
    raise AssertionError(f"target {symbol} missing from snapshot")


def _datatype_score(target: dict[str, Any], evidence_type: str) -> float:
    association = target.get("association") or {}
    for entry in association.get("datatypeScores") or []:
        if entry.get("id") == evidence_type:
            return float(entry["score"])
    raise AssertionError(f"datatype score {evidence_type} missing")


class ScriptedLLM:
    """Synchronous scripted client returning responses or raising scripted errors."""

    provider = "fake"

    def __init__(self, responses: list[Any]) -> None:
        self.model = "fake-model"
        self.api_key = CANARY
        self.headers = {"Authorization": f"Bearer {CANARY}"}
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {"messages": messages, "tools": tools, "max_tokens": max_tokens}
        )
        if not self._responses:
            raise AssertionError("unexpected extra LLM call")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeToolExecutor:
    """In-memory executor recording calls and returning canned tool results."""

    def __init__(self, responses: dict[str, dict[str, Any]] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name="get_association_evidence",
                description="Fake association tool for tests.",
                input_schema={"type": "object"},
            )
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        return self.responses.get(
            name,
            {"status": "no_record", "record_ids": [], "result_count": 0},
        )


class FakeToolContext:
    def __init__(self, executor: FakeToolExecutor) -> None:
        self.executor = executor

    async def __aenter__(self) -> FakeToolExecutor:
        return self.executor

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


def _tool_factory(executor: FakeToolExecutor) -> Any:
    def factory(snapshot_dir: Path, trace_path: Path) -> FakeToolContext:
        del snapshot_dir, trace_path
        return FakeToolContext(executor)

    return factory


def _unused_llm_factory(config: Any) -> Any:
    raise AssertionError(f"LLM factory should not be called: {config}")


def _unused_tool_factory(snapshot_dir: Path, trace_path: Path) -> Any:
    raise AssertionError(f"tool factory should not be called: {snapshot_dir} {trace_path}")


def _response(
    answer: dict[str, Any] | None = None,
    *,
    content: str | None = None,
    tool_calls: list[ToolCall] | None = None,
) -> LLMResponse:
    return LLMResponse(
        content=(
            content
            if content is not None
            else json.dumps(answer, ensure_ascii=False)
        ),
        tool_calls=tool_calls or [],
        model="fake-model",
        provider="fake",
        usage=Usage(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
        ),
    )


def _make_app(
    tmp_path: Path,
    snapshot_store: SnapshotStore,
    *,
    llm_factory: Any,
    tool_executor_factory: Any,
    config_path: str | Path | None = None,
    questions_path: str | Path | None = None,
    feedback_path: str | Path | None = None,
    static_page_path: str | Path | None = None,
    dotenv_path: str | Path | None = None,
) -> Any:
    static_path = (
        Path(static_page_path)
        if static_page_path is not None
        else tmp_path / "index.html"
    )
    if not static_path.exists():
        static_path.write_text(
            "<!DOCTYPE html><html><body>service test page</body></html>",
            encoding="utf-8",
        )
    return create_app(
        config_path=config_path or DEFAULT_CONFIG,
        snapshot_dir=SNAPSHOT_DIR,
        trace_dir=tmp_path / "traces",
        feedback_path=feedback_path or tmp_path / "feedback.jsonl",
        static_page_path=static_path,
        questions_path=questions_path or QUESTIONS_PATH,
        dotenv_path=dotenv_path or tmp_path / "missing.env",
        llm_factory=llm_factory,
        tool_executor_factory=tool_executor_factory,
        snapshot_store=snapshot_store,
    )


def _trace_text(tmp_path: Path, run_id: str) -> str:
    return (tmp_path / "traces" / f"{run_id}.jsonl").read_text(encoding="utf-8")


def test_health_works_without_config_key_or_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", ENV_CANARY)
    app = create_app(
        config_path=tmp_path / "missing.yaml",
        snapshot_dir=tmp_path / "missing-snapshot",
        trace_dir=tmp_path / "traces",
        feedback_path=tmp_path / "feedback.jsonl",
        static_page_path=tmp_path / "missing.html",
        questions_path=tmp_path / "missing.jsonl",
        dotenv_path=tmp_path / "missing.env",
    )
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert ENV_CANARY not in response.text
    assert not (tmp_path / "traces").exists()
    assert not (tmp_path / "feedback.jsonl").exists()

    module_response = TestClient(module_app).get("/health")
    assert module_response.status_code == 200
    assert module_response.json()["status"] == "ok"


def test_root_serves_static_html(tmp_path: Path, snapshot_store: SnapshotStore) -> None:
    page = tmp_path / "page.html"
    page.write_text(
        "<!DOCTYPE html><html><body><div id=\"app\">page marker</div></body></html>",
        encoding="utf-8",
    )
    app = _make_app(
        tmp_path,
        snapshot_store,
        llm_factory=_unused_llm_factory,
        tool_executor_factory=_unused_tool_factory,
        static_page_path=page,
    )
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "<html" in response.text.lower()


def test_question_category_resolution_precedence() -> None:
    settings = build_service_settings(questions_path=QUESTIONS_PATH)
    exact = "What is the clinical association score for HRH2 in rheumatoid arthritis?"
    category, match = resolve_question_category(
        exact,
        None,
        settings.questions_path,
    )
    assert category == "lookup"
    assert match is not None
    assert str(match.get("id", "")).endswith("HRH2")

    provided, _ = resolve_question_category(
        exact,
        "custom-category",
        settings.questions_path,
    )
    assert provided == "custom-category"

    unknown, no_match = resolve_question_category(
        "A question that is not in the dev set.",
        None,
        settings.questions_path,
    )
    assert unknown == "uncategorized"
    assert no_match is None


def test_ask_supported_claim_audits_against_trace(
    tmp_path: Path,
    snapshot_store: SnapshotStore,
) -> None:
    target = _ra_target("HRH2")
    target_id = target["id"]
    score = _datatype_score(target, "clinical")
    answer = {
        "verdict": f"HRH2 has clinical association score {score}. ({CANARY})",
        "claims": [
            {
                "text": (
                    "The clinical association score for HRH2 in rheumatoid arthritis "
                    f"is {score}."
                ),
                "type": "association_score",
                "subject": "HRH2",
                "predicate": "clinical",
                "object": score,
                "evidence_ids": [target_id],
            }
        ],
        "status": "answered",
    }
    llm = ScriptedLLM(
        [
            _response(
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="get_association_evidence",
                        arguments={
                            "target": "HRH2",
                            "disease": "rheumatoid-arthritis",
                            "evidence_type": "clinical",
                        },
                    )
                ]
            ),
            _response(answer),
        ]
    )
    executor = FakeToolExecutor(
        {
            "get_association_evidence": {
                "status": "ok",
                "record_ids": [target_id],
                "result_count": 1,
            }
        }
    )
    app = _make_app(
        tmp_path,
        snapshot_store,
        llm_factory=lambda config: llm,
        tool_executor_factory=_tool_factory(executor),
    )
    response = TestClient(app).post(
        "/ask",
        json={
            "question": (
                "What is the clinical association score for HRH2 in rheumatoid arthritis?"
            )
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["question_category"] == "lookup"
    assert body["answer"] is not None
    assert body["verdict"].startswith("HRH2 has clinical association score")
    assert body["error"] is None
    assert body["error_kind"] is None
    assert body["budget_stopped"] is False
    assert body["model"] == "fake-model"
    assert body["configured_model"] == "fake-model"
    assert body["provider"] == "fake"
    assert body["llm_calls"] == 2
    assert body["tool_calls"] == 1
    assert len(body["claims"]) == 1
    claim = body["claims"][0]
    assert claim["index"] == 0
    assert claim["type"] == "association_score"
    assert claim["evidence_ids"] == [target_id]
    assert claim["audit_status"] == "supported"
    assert claim["audit_reason"]
    assert claim["record_links"] == [
        {"record_id": target_id, "url": f"/records/{target_id}"}
    ]
    assert body["audit"]["total_claims"] == 1
    assert body["audit"]["supported_claims"] == 1
    assert body["audit"]["evidence_support"] == 1.0
    assert CANARY not in response.text
    assert len(executor.calls) == 1
    assert len(llm.calls) == 2

    trace_text = _trace_text(tmp_path, body["run_id"])
    assert CANARY not in trace_text
    entries = [
        json.loads(line) for line in trace_text.splitlines() if line.strip()
    ]
    tool_entries = [
        entry
        for entry in entries
        if entry.get("tool") == "get_association_evidence"
    ]
    assert len(tool_entries) == 1
    assert tool_entries[0]["record_ids"] == [target_id]
    assert tool_entries[0]["status"] == "ok"
    assert any(entry.get("event") == "run" for entry in entries)


def test_ask_unsupported_claim_cited_id_never_retrieved(
    tmp_path: Path,
    snapshot_store: SnapshotStore,
) -> None:
    target = _ra_target("HRH2")
    target_id = target["id"]
    score = _datatype_score(target, "clinical")
    answer = {
        "verdict": "HRH2 has a clinical association score.",
        "claims": [
            {
                "text": f"The clinical association score for HRH2 is {score}.",
                "type": "association_score",
                "subject": "HRH2",
                "predicate": "clinical",
                "object": score,
                "evidence_ids": [target_id],
            }
        ],
        "status": "answered",
    }
    llm = ScriptedLLM([_response(answer)])
    executor = FakeToolExecutor()
    app = _make_app(
        tmp_path,
        snapshot_store,
        llm_factory=lambda config: llm,
        tool_executor_factory=_tool_factory(executor),
    )
    response = TestClient(app).post(
        "/ask",
        json={"question": "Custom unlisted question about HRH2."},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["question_category"] == "uncategorized"
    assert body["error"] is None
    claim = body["claims"][0]
    assert claim["evidence_ids"] == [target_id]
    assert claim["record_links"][0]["url"] == f"/records/{target_id}"
    assert claim["audit_status"] == "unsupported"
    assert "not returned" in claim["audit_reason"]
    assert body["audit"]["unsupported_claims"] == 1
    assert body["audit"]["supported_claims"] == 0
    assert executor.calls == []
    assert len(llm.calls) == 1


def test_ask_error_path_redacts_env_dotenv_and_pattern_secrets(
    tmp_path: Path,
    snapshot_store: SnapshotStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", ENV_CANARY)
    dotenv = tmp_path / "test.env"
    dotenv.write_text(f"ANTHROPIC_API_KEY={DOTENV_CANARY}\n", encoding="utf-8")
    page = tmp_path / "index.html"
    page.write_text(
        "<!DOCTYPE html><html><body>safe page</body></html>",
        encoding="utf-8",
    )
    error = LLMClientError(
        f"upstream failed with {ENV_CANARY}, {DOTENV_CANARY} and {CANARY}"
    )
    llm = ScriptedLLM([error])
    executor = FakeToolExecutor()
    app = _make_app(
        tmp_path,
        snapshot_store,
        llm_factory=lambda config: llm,
        tool_executor_factory=_tool_factory(executor),
        static_page_path=page,
        dotenv_path=dotenv,
    )
    client = TestClient(app)
    response = client.post(
        "/ask",
        json={"question": f"Question leaking {CANARY}"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] != "answered"
    assert body["status"] == "error"
    assert body["error"]
    assert body["error_kind"] == "llm_error"
    assert body["answer"] is None
    assert body["verdict"] is None
    assert body["claims"] == []
    for secret in (ENV_CANARY, DOTENV_CANARY, CANARY):
        assert secret not in response.text
    assert "[redacted]" in body["error"]

    trace_text = _trace_text(tmp_path, body["run_id"])
    for secret in (ENV_CANARY, DOTENV_CANARY, CANARY):
        assert secret not in trace_text
    entries = [
        json.loads(line) for line in trace_text.splitlines() if line.strip()
    ]
    run_entries = [entry for entry in entries if entry.get("event") == "run"]
    assert len(run_entries) == 1
    assert run_entries[0]["status"] == "error"
    assert run_entries[0]["error"]

    feedback_path = tmp_path / "feedback.jsonl"
    feedback = client.post(
        "/feedback",
        json={
            "run_id": body["run_id"],
            "question": f"Feedback mentions {ENV_CANARY} and {CANARY}",
            "question_category": "lookup",
            "claim_index": 0,
            "claim_type": "association_score",
            "event": "claim_expanded",
            "rating": None,
        },
    )
    assert feedback.status_code == 200
    feedback_text = feedback_path.read_text(encoding="utf-8")
    for secret in (ENV_CANARY, DOTENV_CANARY, CANARY):
        assert secret not in feedback_text

    page_response = client.get("/")
    assert page_response.status_code == 200
    for secret in (ENV_CANARY, DOTENV_CANARY, CANARY):
        assert secret not in page_response.text

    record_response = client.get(f"/records/{CANARY}")
    assert record_response.status_code == 404
    assert CANARY not in record_response.text


def test_ask_schema_failure_returns_non_empty_error(
    tmp_path: Path,
    snapshot_store: SnapshotStore,
) -> None:
    raw = f"this is not valid json {CANARY}"
    llm = ScriptedLLM([_response(content=raw), _response(content=raw)])
    executor = FakeToolExecutor()
    app = _make_app(
        tmp_path,
        snapshot_store,
        llm_factory=lambda config: llm,
        tool_executor_factory=_tool_factory(executor),
    )
    response = TestClient(app).post(
        "/ask",
        json={"question": "Question that produces invalid schema."},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "error"
    assert body["error"]
    assert body["error_kind"] == "schema_failure"
    assert body["answer"] is None
    assert body["verdict"] is None
    assert body["claims"] == []
    assert body["schema_failure"] is not None
    assert CANARY not in response.text
    assert len(llm.calls) == 2
    trace_text = _trace_text(tmp_path, body["run_id"])
    assert CANARY not in trace_text


def test_ask_budget_stop_returns_budget_stopped(
    tmp_path: Path,
    snapshot_store: SnapshotStore,
) -> None:
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config["budget"] = {
        "max_model_calls_per_run": 0,
        "max_tokens_per_run": 1_000_000,
        "max_cost_usd_per_run": 5.0,
    }
    config_path = tmp_path / "budget-config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    llm = ScriptedLLM([])
    executor = FakeToolExecutor()
    app = _make_app(
        tmp_path,
        snapshot_store,
        llm_factory=lambda cfg: llm,
        tool_executor_factory=_tool_factory(executor),
        config_path=config_path,
    )
    response = TestClient(app).post(
        "/ask",
        json={"question": "Question that hits the budget immediately."},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "budget_stopped"
    assert body["budget_stopped"] is True
    assert body["budget_stop_reason"] == "max_model_calls_per_run"
    assert body["error_kind"] == "budget_stopped"
    assert body["error"]
    assert body["answer"] is None
    assert body["claims"] == []
    assert llm.calls == []

    trace_text = _trace_text(tmp_path, body["run_id"])
    entries = [
        json.loads(line) for line in trace_text.splitlines() if line.strip()
    ]
    run_entries = [entry for entry in entries if entry.get("event") == "run"]
    assert len(run_entries) == 1
    assert run_entries[0]["budget_stopped"] is True
    assert run_entries[0]["budget_stop_reason"] == "max_model_calls_per_run"


def test_ask_llm_config_error_returns_503(
    tmp_path: Path,
    snapshot_store: SnapshotStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    app = _make_app(
        tmp_path,
        snapshot_store,
        llm_factory=None,
        tool_executor_factory=_tool_factory(FakeToolExecutor()),
    )
    response = TestClient(app).post(
        "/ask",
        json={"question": "Question with missing API key."},
    )
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert body["error"]
    assert body["error_kind"] == "llm_config_error"
    assert body["answer"] is None
    assert body["claims"] == []
    assert ENV_CANARY not in response.text


def test_ask_llm_initialization_error_returns_503_redacted(
    tmp_path: Path,
    snapshot_store: SnapshotStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", ENV_CANARY)

    def failing_factory(config: Any) -> Any:
        raise RuntimeError(f"client init failed with {ENV_CANARY}")

    app = _make_app(
        tmp_path,
        snapshot_store,
        llm_factory=failing_factory,
        tool_executor_factory=_tool_factory(FakeToolExecutor()),
    )
    response = TestClient(app).post(
        "/ask",
        json={"question": "Question with failing client initialization."},
    )
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert body["error"]
    assert body["error_kind"] == "initialization_error"
    assert body["claims"] == []
    assert ENV_CANARY not in response.text
    assert "[redacted]" in body["error"]


def test_feedback_logging_validation_and_no_personal_fields(
    tmp_path: Path,
    snapshot_store: SnapshotStore,
) -> None:
    feedback_path = tmp_path / "feedback.jsonl"
    app = _make_app(
        tmp_path,
        snapshot_store,
        llm_factory=_unused_llm_factory,
        tool_executor_factory=_unused_tool_factory,
        feedback_path=feedback_path,
    )
    client = TestClient(app)
    base = {
        "run_id": "run-1",
        "question": f"What is the score? {CANARY}",
        "question_category": "lookup",
        "claim_index": 0,
        "claim_type": "association_score",
        "event": "claim_expanded",
        "rating": None,
    }
    expanded = client.post("/feedback", json=base)
    assert expanded.status_code == 200
    assert expanded.json() == {"status": "ok"}

    missing_rating = {**base, "event": "claim_rating", "rating": None}
    rejected = client.post("/feedback", json=missing_rating)
    assert rejected.status_code == 422
    assert CANARY not in rejected.text

    extra = {**base, "client_ip": "127.0.0.1", "user_agent": "pytest"}
    rejected_extra = client.post("/feedback", json=extra)
    assert rejected_extra.status_code == 422

    bad_rating = {**base, "event": "claim_rating", "rating": "amazing"}
    assert client.post("/feedback", json=bad_rating).status_code == 422

    rated = {**base, "event": "claim_rating", "rating": "useful"}
    assert client.post("/feedback", json=rated).status_code == 200

    text = feedback_path.read_text(encoding="utf-8")
    assert CANARY not in text
    assert "client_ip" not in text
    assert "user_agent" not in text
    lines = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert len(lines) == 2
    expected_keys = {
        "timestamp",
        "run_id",
        "question",
        "question_category",
        "claim_index",
        "claim_type",
        "event",
        "rating",
    }
    for line in lines:
        assert set(line) == expected_keys
        assert line["timestamp"].endswith("+00:00")
        assert line["run_id"] == "run-1"
        assert line["question_category"] == "lookup"
        assert line["claim_index"] == 0
        assert line["claim_type"] == "association_score"
    assert lines[0]["event"] == "claim_expanded"
    assert lines[0]["rating"] is None
    assert lines[1]["event"] == "claim_rating"
    assert lines[1]["rating"] == "useful"


def test_records_lookup_known_types_and_unknown_id(
    tmp_path: Path,
    snapshot_store: SnapshotStore,
) -> None:
    app = _make_app(
        tmp_path,
        snapshot_store,
        llm_factory=_unused_llm_factory,
        tool_executor_factory=_unused_tool_factory,
    )
    client = TestClient(app)

    target = _ra_target("HRH2")
    target_id = target["id"]
    response = client.get(f"/records/{target_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["record_id"] == target_id
    assert body["record_type"] == "target"
    assert body["target_id"] == target_id
    expected_slugs = []
    for slug in ("type-2-diabetes", "rheumatoid-arthritis"):
        payload = _read_disease_payload(slug, "targets.json")
        if any(item.get("id") == target_id for item in payload["targets"]):
            expected_slugs.append(slug)
    assert [match["disease"]["slug"] for match in body["matches"]] == expected_slugs
    assert body["matches"][0]["target"]["approvedSymbol"] == "HRH2"

    field_response = client.get("/records/field_definition%3Aclinical")
    assert field_response.status_code == 200
    field_body = field_response.json()
    assert field_body["record_id"] == "field_definition:clinical"
    assert field_body["record_type"] == "field_definition"
    assert field_body["field_name"] == "clinical"
    assert field_body["definition"]["name"] == "clinical"
    assert field_body["definition"]["description"]

    ra_targets = _read_disease_payload("rheumatoid-arthritis", "targets.json")["targets"]
    drug_row = next(
        row
        for candidate in ra_targets
        for row in (
            (candidate.get("drugAndClinicalCandidates") or {}).get("rows") or []
        )
    )
    drug_id = drug_row["id"]
    drug_response = client.get(f"/records/{drug_id}")
    assert drug_response.status_code == 200
    drug_body = drug_response.json()
    assert drug_body["record_type"] == "drug_row"
    assert any(match["row"]["id"] == drug_id for match in drug_body["matches"])

    clinical_payload = _read_disease_payload(
        "rheumatoid-arthritis",
        "clinical_candidates.json",
    )
    clinical_row = clinical_payload["rows"][0]
    clinical_id = clinical_row["id"]
    clinical_response = client.get(f"/records/{clinical_id}")
    assert clinical_response.status_code == 200
    clinical_body = clinical_response.json()
    assert clinical_body["record_type"] == "clinical_row"
    assert any(
        match["row"]["id"] == clinical_id for match in clinical_body["matches"]
    )

    passages_payload = _read_disease_payload(
        "rheumatoid-arthritis",
        "passages.json",
    )
    safety_passage = next(
        passage
        for passage in passages_payload["passages"]
        if passage.get("kind") == "safety_liability"
    )
    safety_id = safety_passage["record_id"]
    passage_response = client.get(f"/records/{safety_id}")
    assert passage_response.status_code == 200
    passage_body = passage_response.json()
    assert passage_body["record_type"] == "passage"
    assert passage_body["matches"][0]["kind"] == "safety_liability"
    assert passage_body["matches"][0]["passage"]["record_id"] == safety_id

    missing_response = client.get("/records/does-not-exist")
    assert missing_response.status_code == 404
    missing_body = missing_response.json()
    assert missing_body["status"] == "not_found"
    assert missing_body["record_id"] == "does-not-exist"
    assert missing_body["error"]
