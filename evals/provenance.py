"""Provenance hashing and metadata helpers.

This module is stdlib-only so result writers can record provenance without any
of the project's runtime dependencies installed.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import UTC, datetime
from os import PathLike
from pathlib import Path

REQUIRED_PROVENANCE_KEYS = (
    "model",
    "configured_model",
    "resolved_models",
    "model_changed",
    "model_version",
    "provider",
    "system_prompt_hash",
    "tool_description_hash",
    "question_set_hash",
    "snapshot_hash",
    "config_hash",
    "git_commit",
    "timestamp",
)

_GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def sha256_text(text: str) -> str:
    """Return the SHA256 hex digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | PathLike[str]) -> str:
    """Return the SHA256 hex digest of a file's raw bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    """Return the SHA256 hex digest of canonical JSON (sorted keys, compact)."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return sha256_text(payload)


def utc_timestamp() -> str:
    """Return the current UTC time as an ISO 8601 string ending in Z."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def git_commit(root: str | PathLike[str] | None = None) -> str | None:
    """Return the full 40-character HEAD commit, or None if unavailable."""
    repo_root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    commit = completed.stdout.strip()
    if not _GIT_COMMIT_RE.fullmatch(commit):
        return None
    return commit


def _hash_text_or_file(value: str | PathLike[str] | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return sha256_text(value)
    return sha256_file(value)


def _hash_optional_file(value: str | PathLike[str] | None) -> str | None:
    if value is None:
        return None
    return sha256_file(value)


def build_provenance(
    *,
    model: str,
    model_version: str,
    provider: str,
    configured_model: str | None = None,
    resolved_models: list[str] | None = None,
    model_changed: bool | None = None,
    system_prompt: str | PathLike[str] | None = None,
    tool_descriptions: str | PathLike[str] | None = None,
    question_set: str | PathLike[str] | None = None,
    snapshot: str | PathLike[str] | None = None,
    config: str | PathLike[str] | None = None,
    repo_root: str | PathLike[str] | None = None,
    timestamp: str | None = None,
) -> dict[str, object]:
    """Build the provenance record attached to every evaluation result.

    Prompt and tool-description strings are hashed as UTF-8 text; path-like
    arguments are hashed from file bytes. Missing optional inputs become None.
    """
    effective_configured_model = configured_model if configured_model is not None else model
    effective_resolved_models = (
        list(resolved_models) if resolved_models is not None else [model]
    )
    effective_model_changed = (
        bool(model_changed)
        if model_changed is not None
        else len(set(effective_resolved_models)) > 1
    )
    return {
        "model": model,
        "configured_model": effective_configured_model,
        "resolved_models": effective_resolved_models,
        "model_changed": effective_model_changed,
        "model_version": model_version,
        "provider": provider,
        "system_prompt_hash": _hash_text_or_file(system_prompt),
        "tool_description_hash": _hash_text_or_file(tool_descriptions),
        "question_set_hash": _hash_optional_file(question_set),
        "snapshot_hash": _hash_optional_file(snapshot),
        "config_hash": _hash_optional_file(config),
        "git_commit": git_commit(root=repo_root),
        "timestamp": timestamp if timestamp is not None else utc_timestamp(),
    }
