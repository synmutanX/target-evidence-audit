"""FastAPI service for target-evidence-audit."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, field_validator

from mcp_server.store import SnapshotStore
from service import runtime
from service.feedback import FeedbackEvent, append_feedback


class AskRequest(BaseModel):
    """Request body for ``POST /ask``."""

    question: str
    category: str | None = None

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be empty")
        return stripped

    @field_validator("category")
    @classmethod
    def _normalize_category(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


def _static_missing_page() -> str:
    return (
        "<!DOCTYPE html><html><head><title>Service page unavailable</title></head>"
        "<body><h1>Static page not found</h1>"
        "<p>The service static page is not present in this checkout.</p></body></html>"
    )


def create_app(
    *,
    settings: runtime.ServiceSettings | None = None,
    repo_root: str | Path | None = None,
    config_path: str | Path | None = None,
    snapshot_dir: str | Path | None = None,
    trace_dir: str | Path | None = None,
    feedback_path: str | Path | None = None,
    static_page_path: str | Path | None = None,
    questions_path: str | Path | None = None,
    dotenv_path: str | Path | None = None,
    llm_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    tool_executor_factory: Callable[[Path, Path], Any] | None = None,
    snapshot_store: SnapshotStore | None = None,
) -> FastAPI:
    """Build the FastAPI app with lazy config/key loading and test hooks."""

    app_settings = (
        settings
        if settings is not None
        else runtime.build_service_settings(
            repo_root,
            config_path=config_path,
            snapshot_dir=snapshot_dir,
            trace_dir=trace_dir,
            feedback_path=feedback_path,
            static_page_path=static_page_path,
            questions_path=questions_path,
            dotenv_path=dotenv_path,
        )
    )

    app = FastAPI(title="Target Evidence Audit", version="0.1.0")
    app.state.settings = app_settings
    app.state.llm_factory = llm_factory
    app.state.tool_executor_factory = tool_executor_factory

    store_cache: dict[Path, SnapshotStore] = {}
    store_lock = threading.Lock()

    def get_store() -> SnapshotStore:
        if snapshot_store is not None:
            return snapshot_store
        key = app_settings.snapshot_dir
        with store_lock:
            cached = store_cache.get(key)
            if cached is None:
                cached = SnapshotStore(key)
                store_cache[key] = cached
            return cached

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        redactor = runtime.Redactor.from_environment(app_settings.dotenv_path)
        details: list[dict[str, Any]] = []
        for error in exc.errors():
            location = ".".join(str(part) for part in error.get("loc", ()))
            message = redactor.redact_text(str(error.get("msg", "invalid value")))
            details.append(
                {
                    "loc": location,
                    "msg": message,
                    "type": error.get("type"),
                }
            )
        return JSONResponse(
            status_code=422,
            content={
                "status": "error",
                "error": "Invalid request",
                "error_kind": "validation_error",
                "detail": details,
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        del exc
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "error": "Internal service error",
                "error_kind": "internal_error",
            },
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "target-evidence-audit"}

    @app.get("/")
    def index() -> Response:
        page = app_settings.static_page_path
        if not page.is_file():
            return HTMLResponse(status_code=404, content=_static_missing_page())
        return FileResponse(page, media_type="text/html")

    @app.post("/ask")
    async def ask(payload: AskRequest) -> JSONResponse:
        try:
            outcome = await runtime.answer_question(
                question=payload.question,
                category=payload.category,
                settings=app_settings,
                llm_factory=llm_factory,
                tool_executor_factory=tool_executor_factory,
                store_factory=get_store,
            )
        except Exception as exc:
            redactor = runtime.Redactor.from_environment(app_settings.dotenv_path)
            message = str(exc) or type(exc).__name__
            return JSONResponse(
                status_code=500,
                content={
                    "status": "error",
                    "error": redactor.redact_text(f"Service error: {message}"),
                    "error_kind": "internal_error",
                },
            )
        return JSONResponse(status_code=outcome.status_code, content=outcome.payload)

    @app.get("/records/{record_id:path}")
    def get_record(record_id: str) -> JSONResponse:
        decoded = unquote(record_id)
        redactor = runtime.Redactor.from_environment(app_settings.dotenv_path)
        try:
            record = runtime.lookup_record(get_store(), decoded)
        except Exception:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "error",
                    "error": "Snapshot record store unavailable",
                    "error_kind": "snapshot_error",
                    "record_id": redactor.redact_text(decoded),
                },
            )
        if record is None:
            return JSONResponse(
                status_code=404,
                content={
                    "status": "not_found",
                    "error": "Record not found",
                    "error_kind": "not_found",
                    "record_id": redactor.redact_text(decoded),
                },
            )
        return JSONResponse(content=record)

    @app.post("/feedback")
    def feedback(payload: FeedbackEvent) -> JSONResponse:
        redactor = runtime.Redactor.from_environment(app_settings.dotenv_path)
        try:
            append_feedback(
                payload,
                app_settings.feedback_path,
                redactor=redactor,
            )
        except OSError:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "error",
                    "error": "Feedback log unavailable",
                    "error_kind": "feedback_error",
                },
            )
        return JSONResponse(status_code=200, content={"status": "ok"})

    return app


app = create_app()
