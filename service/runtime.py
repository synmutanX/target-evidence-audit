"""Runtime helpers for the FastAPI service: settings, runs, traces and records."""

from __future__ import annotations

import fcntl
import inspect
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote
from uuid import uuid4

import yaml

from agent.budget import RunBudget
from agent.client import LLMClientError, LLMConfigError, create_llm_client, parse_dotenv
from agent.graph import TargetEvidenceAgent, load_system_prompt
from agent.mcp_client import MCPToolClient, load_tool_descriptions
from evals.audit import audit_answer
from evals.scoring import normalize_predicate, normalize_subject
from evals.snapshot_records import build_question_record_index
from mcp_server.store import DiseaseData, SnapshotStore
from mcp_server.tools import _FIELD_DEFINITION_LOOKUP, _FIELD_DEFINITIONS

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/default.yaml"
DEFAULT_SNAPSHOT_DIR = "data/snapshot"
DEFAULT_TRACE_DIR = "traces/service"
DEFAULT_FEEDBACK_PATH = "results/feedback.jsonl"
DEFAULT_STATIC_PATH = "service/static/index.html"
DEFAULT_QUESTIONS_PATH = "evals/questions_dev.jsonl"
DEFAULT_DOTENV_PATH = ".env"

_SECRET_PATTERNS = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}"),
    re.compile(r"sk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{16,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}"),
)
_SENSITIVE_ENV_MARKERS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "AUTH", "HEADER", "BASE_URL")


class ServiceInitError(RuntimeError):
    """Configuration or client setup failure that maps to HTTP 503."""

    def __init__(self, message: str, *, error_kind: str) -> None:
        super().__init__(message)
        self.error_kind = error_kind


@dataclass(frozen=True)
class ServiceSettings:
    """Resolved service paths and defaults."""

    repo_root: Path
    config_path: Path
    snapshot_dir: Path
    trace_dir: Path
    feedback_path: Path
    static_page_path: Path
    questions_path: Path
    dotenv_path: Path


@dataclass(frozen=True)
class AskOutcome:
    """HTTP status and JSON payload returned by ``POST /ask``."""

    status_code: int
    payload: dict[str, Any]


def _resolve_path(root: Path, value: str | Path | None, default: str) -> Path:
    if value is None:
        return (root / default).resolve()
    path = Path(value)
    if path.is_absolute():
        return path
    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (root / path).resolve()


def build_service_settings(
    repo_root: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
    snapshot_dir: str | Path | None = None,
    trace_dir: str | Path | None = None,
    feedback_path: str | Path | None = None,
    static_page_path: str | Path | None = None,
    questions_path: str | Path | None = None,
    dotenv_path: str | Path | None = None,
) -> ServiceSettings:
    """Build settings with repo defaults and optional per-path overrides."""

    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    return ServiceSettings(
        repo_root=root,
        config_path=_resolve_path(root, config_path, DEFAULT_CONFIG),
        snapshot_dir=_resolve_path(root, snapshot_dir, DEFAULT_SNAPSHOT_DIR),
        trace_dir=_resolve_path(root, trace_dir, DEFAULT_TRACE_DIR),
        feedback_path=_resolve_path(root, feedback_path, DEFAULT_FEEDBACK_PATH),
        static_page_path=_resolve_path(root, static_page_path, DEFAULT_STATIC_PATH),
        questions_path=_resolve_path(root, questions_path, DEFAULT_QUESTIONS_PATH),
        dotenv_path=_resolve_path(root, dotenv_path, DEFAULT_DOTENV_PATH),
    )


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from ``path`` or raise ``ServiceInitError``."""

    config_path = Path(path)
    try:
        raw = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ServiceInitError(
            f"Could not read config {config_path}: {exc}",
            error_kind="config_error",
        ) from exc
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ServiceInitError(
            f"Malformed YAML config {config_path}: {exc}",
            error_kind="config_error",
        ) from exc
    if not isinstance(data, Mapping):
        raise ServiceInitError(
            "Config must be a YAML mapping",
            error_kind="config_error",
        )
    return dict(data)


def _is_sensitive_env_key(key: str) -> bool:
    upper = key.upper()
    return any(marker in upper for marker in _SENSITIVE_ENV_MARKERS)


class Redactor:
    """Remove sensitive environment values and API-key patterns from text and data."""

    def __init__(self, secret_values: Iterable[str] = ()) -> None:
        cleaned = {
            value
            for value in secret_values
            if isinstance(value, str) and len(value) >= 8
        }
        self._values = tuple(sorted(cleaned, key=len, reverse=True))

    @classmethod
    def from_environment(cls, dotenv_path: str | Path | None = None) -> Redactor:
        """Collect sensitive values from runtime env and an optional .env file."""

        values: set[str] = set()
        for key, value in os.environ.items():
            if isinstance(value, str) and _is_sensitive_env_key(key):
                values.add(value)
        if dotenv_path is not None:
            try:
                dotenv_values = parse_dotenv(Path(dotenv_path))
            except (OSError, UnicodeError):
                dotenv_values = {}
            for key, value in dotenv_values.items():
                if isinstance(value, str) and _is_sensitive_env_key(key):
                    values.add(value)
        return cls(values)

    def redact_text(self, text: str) -> str:
        """Replace known secret values and API-key-shaped tokens with ``[redacted]``."""

        redacted = text
        for value in self._values:
            if value in redacted:
                redacted = redacted.replace(value, "[redacted]")
        for pattern in _SECRET_PATTERNS:
            redacted = pattern.sub("[redacted]", redacted)
        return redacted

    def redact_value(self, value: Any) -> Any:
        """Recursively redact strings in JSON-like values while preserving shape."""

        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, Mapping):
            return {
                key: self.redact_value(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple, set, frozenset)):
            return [self.redact_value(item) for item in value]
        return value


def _append_jsonl(path: Path, entry: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False, sort_keys=True, default=str) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(line)
            handle.flush()
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, str) and item]
    return []


def _summarize_tool_result(result: Any) -> tuple[list[str], str, int]:
    if not isinstance(result, Mapping):
        return [], "ok", 0
    raw_ids = result.get("record_ids")
    record_ids: list[str] = []
    seen: set[str] = set()
    for record_id in _string_list(raw_ids):
        if record_id not in seen:
            seen.add(record_id)
            record_ids.append(record_id)
    status = result.get("status")
    if not isinstance(status, str) or not status:
        status = "ok"
    result_count = result.get("result_count")
    if not isinstance(result_count, int) or isinstance(result_count, bool):
        result_count = len(record_ids)
    return record_ids, status, result_count


class TracingToolExecutor:
    """Wrap an MCP-style executor and write one redacted JSONL trace per tool call."""

    def __init__(self, executor: Any, trace_path: Path, redactor: Redactor) -> None:
        self._executor = executor
        self.trace_path = trace_path
        self.redactor = redactor
        self.entries: list[dict[str, Any]] = []

    async def list_tools(self) -> list[Any]:
        return await self._executor.list_tools()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        try:
            result = await self._executor.call_tool(name, arguments)
        except Exception as exc:
            entry = {
                "tool": name,
                "arguments": self.redactor.redact_value(arguments or {}),
                "status": "error",
                "record_ids": [],
                "result_count": 0,
                "error": self.redactor.redact_text(str(exc) or type(exc).__name__),
                "timestamp": datetime.now(UTC).isoformat(),
            }
            self._log(entry)
            raise
        record_ids, status, result_count = _summarize_tool_result(result)
        entry = {
            "tool": name,
            "arguments": self.redactor.redact_value(arguments or {}),
            "status": status,
            "record_ids": self.redactor.redact_value(record_ids),
            "result_count": result_count,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        self._log(entry)
        return result

    def _log(self, entry: dict[str, Any]) -> None:
        redacted = self.redactor.redact_value(entry)
        if isinstance(redacted, dict):
            self.entries.append(redacted)
            _append_jsonl(self.trace_path, redacted)


def default_tool_executor_factory(snapshot_dir: Path, trace_path: Path) -> Any:
    """Return the default MCP client; tracing is added by the service wrapper."""

    del trace_path
    return MCPToolClient(snapshot_dir)


def make_default_llm_factory(
    settings: ServiceSettings,
) -> Callable[[Mapping[str, Any]], Any]:
    """Return a factory that reads the provider key at request time."""

    def factory(config: Mapping[str, Any]) -> Any:
        return create_llm_client(config, dotenv_path=settings.dotenv_path)

    return factory


def _load_dev_questions(path: Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return []
    records: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            records.append(data)
    return records


def resolve_question_category(
    question: str,
    provided_category: str | None,
    questions_path: str | Path,
) -> tuple[str, dict[str, Any] | None]:
    """Resolve category and exact-match dev question metadata."""

    category = (
        provided_category.strip()
        if isinstance(provided_category, str) and provided_category.strip()
        else None
    )
    match: dict[str, Any] | None = None
    for record in _load_dev_questions(Path(questions_path)):
        if record.get("question") == question:
            match = record
            break
    if category is None:
        matched_category = match.get("category") if match is not None else None
        if isinstance(matched_category, str) and matched_category.strip():
            category = matched_category.strip()
        else:
            category = "uncategorized"
    return category, match


def _disease_meta(disease: DiseaseData) -> dict[str, Any]:
    return {
        "slug": disease.slug,
        "id": disease.id,
        "name": disease.name,
        "config_name": disease.config_name,
    }


def _target_summary(target: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "target_id": target.get("id"),
        "approvedSymbol": target.get("approvedSymbol"),
        "approvedName": target.get("approvedName"),
    }


def _disease_slugs_for_target(store: SnapshotStore, target_id: str) -> list[str]:
    return [
        slug
        for slug, disease in store.diseases.items()
        if target_id in disease.targets_by_id
    ]


def _iter_argument_targets(arguments: Mapping[str, Any]) -> Iterable[str]:
    for key in ("target", "target_id", "identifier"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            yield value.strip()
    targets = arguments.get("targets")
    if isinstance(targets, (list, tuple)):
        for value in targets:
            if isinstance(value, str) and value.strip():
                yield value.strip()


def _read_trace_entries(path: Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return []
    entries: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            entries.append(data)
    return entries


def build_record_index_for_run(
    store: SnapshotStore,
    claims: list[Mapping[str, Any]],
    trace_entries: list[Mapping[str, Any]],
    matched_question: Mapping[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build a snapshot record index merged across trace diseases and targets."""

    target_ids: list[str] = []
    seen_targets: set[str] = set()

    def add_target(value: Any) -> None:
        if isinstance(value, str) and value.strip():
            cleaned = value.strip()
            if cleaned not in seen_targets:
                seen_targets.add(cleaned)
                target_ids.append(cleaned)

    for claim in claims:
        if isinstance(claim, Mapping):
            for value in _string_list(claim.get("evidence_ids")):
                add_target(value)
    if isinstance(matched_question, Mapping):
        for value in _string_list(matched_question.get("target_ids")):
            add_target(value)

    disease_slugs: list[str] = []
    seen_slugs: set[str] = set()

    def add_slug(value: Any) -> None:
        if isinstance(value, str) and value in store.diseases and value not in seen_slugs:
            seen_slugs.add(value)
            disease_slugs.append(value)

    if isinstance(matched_question, Mapping):
        disease_value = matched_question.get("disease")
        if isinstance(disease_value, str):
            resolved = store.resolve_disease(disease_value)
            if resolved is not None:
                add_slug(resolved.slug)

    for entry in trace_entries:
        if not isinstance(entry, Mapping):
            continue
        arguments = entry.get("arguments")
        if isinstance(arguments, Mapping):
            for key in ("disease", "disease_id", "disease_slug", "disease_name"):
                raw_disease = arguments.get(key)
                if isinstance(raw_disease, str):
                    resolved = store.resolve_disease(raw_disease)
                    if resolved is not None:
                        add_slug(resolved.slug)
            for raw_target in _iter_argument_targets(arguments):
                match = store.resolve_target(raw_target)
                if match is not None:
                    target = match.get("target")
                    if isinstance(target, Mapping):
                        add_target(target.get("id"))
                    add_slug(match.get("disease_slug"))
        for record_id in _string_list(entry.get("record_ids")):
            slugs = _disease_slugs_for_target(store, record_id)
            if slugs:
                add_target(record_id)
                for slug in slugs:
                    add_slug(slug)

    filtered_targets: list[str] = []
    for target_id in target_ids:
        slugs = _disease_slugs_for_target(store, target_id)
        if not slugs:
            continue
        filtered_targets.append(target_id)
        for slug in slugs:
            add_slug(slug)

    synthetic_claims = [
        dict(claim) for claim in claims if isinstance(claim, Mapping)
    ]
    build_slugs: list[str | None] = list(disease_slugs) if disease_slugs else [None]
    merged: dict[str, list[dict[str, Any]]] = {}
    for slug in build_slugs:
        question = {
            "disease": slug,
            "target_ids": filtered_targets,
            "expected_answer": {"claims": synthetic_claims},
        }
        partial = build_question_record_index(question, store)
        for record_id, records in partial.items():
            if not isinstance(records, list):
                continue
            bucket = merged.setdefault(record_id, [])
            existing = {
                json.dumps(record, sort_keys=True, default=str)
                for record in bucket
            }
            for record in records:
                key = json.dumps(record, sort_keys=True, default=str)
                if key not in existing:
                    existing.add(key)
                    bucket.append(record)
    return merged


def _row_matches(row: Mapping[str, Any], record_id: str) -> bool:
    return record_id in {row.get("id"), row.get("record_id")}


def lookup_record(store: SnapshotStore, record_id: str) -> dict[str, Any] | None:
    """Find a snapshot record by id across targets, rows, passages and definitions."""

    if not isinstance(record_id, str) or not record_id:
        return None

    if record_id.startswith("field_definition:"):
        field_name = record_id.split(":", 1)[1]
        canonical = _FIELD_DEFINITION_LOOKUP.get(field_name.strip().casefold())
        if canonical is None and field_name in _FIELD_DEFINITIONS:
            canonical = field_name
        if canonical is None or canonical not in _FIELD_DEFINITIONS:
            return None
        definition = {"name": canonical, **_FIELD_DEFINITIONS[canonical]}
        return {
            "record_id": record_id,
            "record_type": "field_definition",
            "field_name": canonical,
            "definition": definition,
        }

    target_matches: list[dict[str, Any]] = []
    for disease in store.diseases.values():
        target = disease.targets_by_id.get(record_id)
        if isinstance(target, Mapping):
            target_matches.append(
                {"disease": _disease_meta(disease), "target": target}
            )
    if target_matches:
        return {
            "record_id": record_id,
            "record_type": "target",
            "target_id": record_id,
            "matches": target_matches,
        }

    drug_matches: list[dict[str, Any]] = []
    clinical_matches: list[dict[str, Any]] = []
    passage_matches: list[dict[str, Any]] = []
    for disease in store.diseases.values():
        disease_meta = _disease_meta(disease)
        for target in disease.targets:
            candidates = target.get("drugAndClinicalCandidates")
            raw_rows = (
                candidates.get("rows")
                if isinstance(candidates, Mapping)
                else candidates
            )
            if not isinstance(raw_rows, (list, tuple)):
                continue
            for row in raw_rows:
                if isinstance(row, Mapping) and _row_matches(row, record_id):
                    drug_matches.append(
                        {
                            "disease": disease_meta,
                            "target": _target_summary(target),
                            "row": row,
                        }
                    )
        for row in disease.clinical_rows:
            if isinstance(row, Mapping) and _row_matches(row, record_id):
                clinical_matches.append({"disease": disease_meta, "row": row})
        for passage in disease.passages:
            if isinstance(passage, Mapping) and passage.get("record_id") == record_id:
                passage_matches.append(
                    {
                        "disease": disease_meta,
                        "kind": passage.get("kind"),
                        "passage": passage,
                    }
                )

    if drug_matches:
        return {
            "record_id": record_id,
            "record_type": "drug_row",
            "matches": drug_matches,
        }
    if clinical_matches:
        return {
            "record_id": record_id,
            "record_type": "clinical_row",
            "matches": clinical_matches,
        }
    if passage_matches:
        return {
            "record_id": record_id,
            "record_type": "passage",
            "matches": passage_matches,
        }
    return None


def _empty_usage() -> dict[str, Any]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": None,
    }


def _empty_audit() -> dict[str, Any]:
    return {
        "total_claims": 0,
        "checkable_claims": 0,
        "uncheckable_claims": 0,
        "claim_coverage": 0.0,
        "supported_claims": 0,
        "unsupported_claims": 0,
        "misattributed_claims": 0,
        "evidence_support": 0.0,
        "details": [],
    }


def _base_payload(
    run_id: str,
    question: str,
    question_category: str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "question": question,
        "question_category": question_category,
        "status": "error",
        "answer": None,
        "verdict": None,
        "claims": [],
        "audit": {},
        "error": None,
        "error_kind": None,
        "schema_failure": None,
        "budget_stopped": False,
        "budget_stop_reason": None,
        "model": None,
        "configured_model": None,
        "resolved_model": None,
        "provider": None,
        "usage": _empty_usage(),
        "llm_calls": 0,
        "tool_calls": 0,
    }


def _init_error_outcome(
    base: Mapping[str, Any],
    redactor: Redactor,
    message: str,
    error_kind: str,
) -> AskOutcome:
    payload = dict(base)
    payload["status"] = "error"
    payload["answer"] = None
    payload["claims"] = []
    payload["audit"] = {}
    payload["error"] = redactor.redact_text(message) if message else "Service setup failed"
    payload["error_kind"] = error_kind
    redacted_payload = redactor.redact_value(payload)
    if not isinstance(redacted_payload, dict):
        redacted_payload = dict(payload)
    return AskOutcome(status_code=503, payload=redacted_payload)


def _schema_failure_message(schema_failure: Any) -> str:
    if isinstance(schema_failure, Mapping):
        detail = schema_failure.get("error")
        if isinstance(detail, str) and detail.strip():
            return f"Schema failure: {detail.strip()}"
    return "Schema failure: invalid structured answer"


def _build_normalizers(
    config: Mapping[str, Any],
    matched_question: Mapping[str, Any] | None,
    question_text: str,
) -> tuple[Callable[[Any], Any], Callable[[Any], Any]]:
    scoring_config: Any = (
        config if isinstance(config.get("scoring"), Mapping) else None
    )
    subject_question: Mapping[str, Any] = (
        matched_question if matched_question is not None else {"question": question_text}
    )

    def predicate_normalizer(value: Any) -> Any:
        return normalize_predicate(value, scoring_config)

    def subject_normalizer(value: Any) -> Any:
        return normalize_subject(
            value,
            scoring_config,
            question=subject_question,
        )

    return predicate_normalizer, subject_normalizer


def _map_claims(
    raw_claims: list[Any],
    audit: Mapping[str, Any],
    redactor: Redactor,
) -> list[dict[str, Any]]:
    detail_by_index: dict[int, Mapping[str, Any]] = {}
    details = audit.get("details")
    if isinstance(details, list):
        for detail in details:
            if not isinstance(detail, Mapping):
                continue
            index = detail.get("index")
            if isinstance(index, int) and not isinstance(index, bool):
                detail_by_index[index] = detail

    claims_out: list[dict[str, Any]] = []
    for index, raw_claim in enumerate(raw_claims):
        raw_mapping = raw_claim if isinstance(raw_claim, Mapping) else {}
        detail = detail_by_index.get(index, {})
        audit_status = detail.get("status")
        if not isinstance(audit_status, str) or not audit_status:
            audit_status = "uncheckable"
        audit_reason = detail.get("reason")
        if not isinstance(audit_reason, str):
            audit_reason = ""
        cleaned = redactor.redact_value(dict(raw_mapping))
        if not isinstance(cleaned, dict):
            cleaned = {}
        evidence_ids = _string_list(cleaned.get("evidence_ids"))
        record_links = [
            {
                "record_id": evidence_id,
                "url": f"/records/{quote(evidence_id, safe='')}",
            }
            for evidence_id in evidence_ids
        ]
        claims_out.append(
            {
                "index": index,
                "text": cleaned.get("text"),
                "type": cleaned.get("type"),
                "subject": cleaned.get("subject"),
                "predicate": cleaned.get("predicate"),
                "object": cleaned.get("object"),
                "evidence_ids": evidence_ids,
                "audit_status": audit_status,
                "audit_reason": redactor.redact_text(audit_reason),
                "record_links": record_links,
            }
        )
    return claims_out


def _claims_from_answer(answer: Mapping[str, Any]) -> list[Any]:
    raw_claims = answer.get("claims")
    if isinstance(raw_claims, (list, tuple)):
        return list(raw_claims)
    return []


async def answer_question(
    *,
    question: str,
    category: str | None,
    settings: ServiceSettings,
    llm_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    tool_executor_factory: Callable[[Path, Path], Any] | None = None,
    store: SnapshotStore | None = None,
    store_factory: Callable[[], SnapshotStore] | None = None,
) -> AskOutcome:
    """Run the agent for one question, audit claims and build the response payload."""

    run_id = uuid4().hex
    redactor = Redactor.from_environment(settings.dotenv_path)
    resolved_category, matched_question = resolve_question_category(
        question,
        category,
        settings.questions_path,
    )
    base = _base_payload(run_id, redactor.redact_text(question), resolved_category)

    try:
        config = load_config(settings.config_path)
    except ServiceInitError as exc:
        return _init_error_outcome(base, redactor, str(exc), exc.error_kind)

    llm_builder = (
        llm_factory if llm_factory is not None else make_default_llm_factory(settings)
    )
    try:
        llm = llm_builder(config)
    except LLMConfigError as exc:
        message = str(exc) or "LLM configuration error"
        return _init_error_outcome(base, redactor, message, "llm_config_error")
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        return _init_error_outcome(
            base,
            redactor,
            f"LLM initialization failed: {message}",
            "initialization_error",
        )

    try:
        agent_config = config.get("agent") or {}
        if not isinstance(agent_config, Mapping):
            raise ValueError("agent config must be a mapping")
        max_tool_calls = int(agent_config.get("max_tool_calls", 8))
        max_output_tokens = int(agent_config.get("max_output_tokens", 1024))
        budget_config = config.get("budget") or {}
        if not isinstance(budget_config, Mapping):
            raise ValueError("budget config must be a mapping")
        budget = RunBudget.from_config(budget_config)
        system_prompt = load_system_prompt()
        tool_descriptions = load_tool_descriptions()
    except (OSError, TypeError, ValueError) as exc:
        message = str(exc) or type(exc).__name__
        return _init_error_outcome(base, redactor, message, "initialization_error")

    trace_path = settings.trace_dir / f"{run_id}.jsonl"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.touch(exist_ok=True)

    tool_builder = (
        tool_executor_factory
        if tool_executor_factory is not None
        else default_tool_executor_factory
    )
    answer: Any = None
    schema_failure: Any = None
    agent_error: str | None = None
    agent_error_kind: str | None = None
    result: Mapping[str, Any] = {}
    trace_executor: TracingToolExecutor | None = None

    try:
        context = tool_builder(settings.snapshot_dir, trace_path)
        if inspect.isawaitable(context):
            context = await context
        async with context as raw_executor:
            trace_executor = TracingToolExecutor(raw_executor, trace_path, redactor)
            agent = TargetEvidenceAgent(
                llm,
                trace_executor,
                system_prompt=system_prompt,
                tool_descriptions=tool_descriptions,
                max_tool_calls=max_tool_calls,
                max_output_tokens=max_output_tokens,
                budget=budget,
            )
            result = await agent.run(question)
    except Exception as exc:
        agent_error = str(exc) or type(exc).__name__
        agent_error_kind = (
            "llm_error" if isinstance(exc, LLMClientError) else "runtime_error"
        )
        result = {}

    if result:
        answer = result.get("answer")
        schema_failure = result.get("schema_failure")
        if result.get("error"):
            agent_error = str(result["error"])
            agent_error_kind = "agent_error"
        model = result.get("model") or ""
        configured_model = result.get("configured_model") or ""
        resolved_model = result.get("resolved_model")
        resolved_models = result.get("resolved_models") or []
        provider = result.get("provider") or ""
        raw_usage = result.get("usage")
        usage = raw_usage if isinstance(raw_usage, Mapping) else _empty_usage()
        llm_calls = int(result.get("llm_calls") or 0)
        tool_calls = int(result.get("tool_calls") or 0)
        budget_stopped = bool(result.get("budget_stopped"))
        budget_stop_reason = result.get("budget_stop_reason")
    else:
        model = getattr(llm, "model", "") or ""
        configured_model = model
        resolved_model = None
        resolved_models = []
        provider = getattr(llm, "provider", "") or ""
        usage = _empty_usage()
        llm_calls = 0
        tool_calls = len(trace_executor.entries) if trace_executor is not None else 0
        budget_stopped = bool(budget.stopped)
        budget_stop_reason = budget.stop_reason

    budget_snapshot = budget.snapshot()
    has_answer = isinstance(answer, Mapping)
    agent_error_present = bool(agent_error)
    valid_answer = has_answer and not schema_failure and not agent_error_present

    if budget_stopped:
        status = "budget_stopped"
        error_kind: str | None = "budget_stopped"
        reason_text = str(budget_stop_reason) if budget_stop_reason else "budget limit reached"
        error_message: str | None = f"Run stopped by budget: {reason_text}"
        if agent_error_present:
            error_message = f"{error_message}; agent error: {agent_error}"
        elif schema_failure:
            error_message = (
                f"{error_message}; {_schema_failure_message(schema_failure)}"
            )
    elif schema_failure:
        status = "error"
        error_kind = "schema_failure"
        error_message = _schema_failure_message(schema_failure)
    elif agent_error_present:
        status = "error"
        error_kind = agent_error_kind or "agent_error"
        error_message = agent_error
    elif not has_answer:
        status = "error"
        error_kind = "empty_answer"
        error_message = "Agent returned no structured answer"
    else:
        raw_status = answer.get("status") if isinstance(answer, Mapping) else None
        status = (
            raw_status
            if isinstance(raw_status, str) and raw_status
            else "answered"
        )
        error_kind = None
        error_message = None

    claims_out: list[dict[str, Any]] = []
    audit: dict[str, Any] = _empty_audit()
    if valid_answer:
        raw_claims = _claims_from_answer(answer)
        try:
            snapshot_store = store
            if snapshot_store is None:
                if store_factory is not None:
                    snapshot_store = store_factory()
                else:
                    snapshot_store = SnapshotStore(settings.snapshot_dir)
            trace_entries = _read_trace_entries(trace_path)
            record_index = build_record_index_for_run(
                snapshot_store,
                raw_claims,
                trace_entries,
                matched_question,
            )
            predicate_normalizer, subject_normalizer = _build_normalizers(
                config,
                matched_question,
                question,
            )
            audit_raw = audit_answer(
                answer,
                trace_entries,
                record_index,
                predicate_normalizer=predicate_normalizer,
                subject_normalizer=subject_normalizer,
            )
            audit = audit_raw if isinstance(audit_raw, dict) else _empty_audit()
            claims_out = _map_claims(raw_claims, audit, redactor)
        except Exception as exc:
            status = "error"
            error_kind = "audit_error"
            error_message = f"Audit failed: {str(exc) or type(exc).__name__}"
            valid_answer = False
            claims_out = []
            audit = _empty_audit()

    answer_out = redactor.redact_value(answer) if valid_answer and has_answer else None
    verdict = (
        answer_out.get("verdict")
        if isinstance(answer_out, Mapping)
        else None
    )
    payload: dict[str, Any] = {
        **base,
        "status": status,
        "answer": answer_out,
        "verdict": verdict,
        "claims": claims_out,
        "audit": audit,
        "error": redactor.redact_text(error_message) if error_message else None,
        "error_kind": error_kind,
        "schema_failure": (
            redactor.redact_value(schema_failure) if schema_failure else None
        ),
        "budget_stopped": budget_stopped,
        "budget_stop_reason": (
            redactor.redact_text(str(budget_stop_reason))
            if budget_stop_reason
            else None
        ),
        "model": redactor.redact_text(model) if model else None,
        "configured_model": (
            redactor.redact_text(configured_model) if configured_model else None
        ),
        "resolved_model": (
            redactor.redact_text(resolved_model)
            if isinstance(resolved_model, str) and resolved_model
            else None
        ),
        "provider": redactor.redact_text(provider) if provider else None,
        "usage": usage,
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
    }
    redacted_payload = redactor.redact_value(payload)
    if not isinstance(redacted_payload, dict):
        redacted_payload = dict(payload)

    run_event = {
        "event": "run",
        "run_id": run_id,
        "question": redacted_payload.get("question"),
        "question_category": resolved_category,
        "answer": redacted_payload.get("answer"),
        "schema_failure": redacted_payload.get("schema_failure"),
        "error": redacted_payload.get("error"),
        "error_kind": redacted_payload.get("error_kind"),
        "status": redacted_payload.get("status"),
        "model": redacted_payload.get("model"),
        "configured_model": redacted_payload.get("configured_model"),
        "resolved_model": redacted_payload.get("resolved_model"),
        "resolved_models": redactor.redact_value(resolved_models),
        "provider": redacted_payload.get("provider"),
        "usage": redacted_payload.get("usage"),
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "budget_stopped": budget_stopped,
        "budget_stop_reason": redacted_payload.get("budget_stop_reason"),
        "budget": budget_snapshot,
        "audit": redacted_payload.get("audit"),
    }
    _append_jsonl(trace_path, redactor.redact_value(run_event))
    return AskOutcome(status_code=200, payload=redacted_payload)
