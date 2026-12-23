"""Tests for provenance helpers. Offline and deterministic."""

import hashlib
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from evals.provenance import (
    REQUIRED_PROVENANCE_KEYS,
    build_provenance,
    git_commit,
    sha256_file,
    sha256_json,
    sha256_text,
    utc_timestamp,
)

HEX_SHA1_RE = re.compile(r"^[0-9a-f]{40}$")


def _init_git_repo(path: Path) -> str:
    """Create a temporary git repository with one commit and return its HEAD."""
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-q"], cwd=path, check=True, capture_output=True, text=True
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Provenance Test",
            "-c",
            "user.email=provenance@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--allow-empty",
            "-m",
            "initial commit",
        ],
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    )
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def test_sha256_text_matches_hashlib_for_utf8() -> None:
    text = "target evidence audit — café"
    assert sha256_text(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert sha256_text("") == hashlib.sha256(b"").hexdigest()


def test_sha256_file_matches_hashlib_and_is_deterministic(tmp_path: Path) -> None:
    payload = b"line one\nline two\n\x00\xff"
    target = tmp_path / "bytes.bin"
    target.write_bytes(payload)

    expected = hashlib.sha256(payload).hexdigest()
    first = sha256_file(target)
    second = sha256_file(str(target))

    assert first == expected
    assert second == expected


def test_sha256_json_is_sorted_and_compact() -> None:
    value = {"b": 2, "a": [1, {"z": True, "y": None}]}
    canonical = '{"a":[1,{"y":null,"z":true}],"b":2}'

    assert sha256_json(value) == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert sha256_json(value) == sha256_text(canonical)
    assert sha256_json({"b": 2, "a": 1}) == hashlib.sha256(b'{"a":1,"b":2}').hexdigest()


def test_utc_timestamp_is_utc_iso_ending_in_z() -> None:
    stamp = utc_timestamp()

    assert stamp.endswith("Z")
    parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    assert parsed.tzinfo == UTC


def test_git_commit_returns_full_sha_for_temp_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    expected = _init_git_repo(repo)

    assert HEX_SHA1_RE.fullmatch(expected)
    assert git_commit(repo) == expected
    assert git_commit(str(repo)) == expected


def test_git_commit_returns_none_outside_repo(tmp_path: Path) -> None:
    outside = tmp_path / "not-a-repo"
    outside.mkdir()

    assert git_commit(outside) is None


def test_build_provenance_hashes_inputs_and_includes_required_keys(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    expected_commit = _init_git_repo(repo)

    prompt_text = "You are an evidence audit agent."
    tool_text = "Search targets by disease."
    tool_file = tmp_path / "tool.txt"
    tool_file.write_text(tool_text, encoding="utf-8")
    question_set = tmp_path / "questions.jsonl"
    question_set.write_text('{"question":"q1"}\n', encoding="utf-8")
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text('{"release":"test"}\n', encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("provider: google\n", encoding="utf-8")

    stamp = "2026-01-02T03:04:05Z"
    provenance = build_provenance(
        model="gemini-2.5-flash",
        model_version="2026-01-01",
        provider="google",
        system_prompt=prompt_text,
        tool_descriptions=tool_file,
        question_set=question_set,
        snapshot=snapshot,
        config=config,
        repo_root=repo,
        timestamp=stamp,
    )

    assert set(REQUIRED_PROVENANCE_KEYS).issubset(provenance)
    assert provenance["model"] == "gemini-2.5-flash"
    assert provenance["model_version"] == "2026-01-01"
    assert provenance["provider"] == "google"
    assert provenance["system_prompt_hash"] == hashlib.sha256(
        prompt_text.encode("utf-8")
    ).hexdigest()
    assert provenance["tool_description_hash"] == hashlib.sha256(
        tool_file.read_bytes()
    ).hexdigest()
    assert provenance["question_set_hash"] == hashlib.sha256(
        question_set.read_bytes()
    ).hexdigest()
    assert provenance["snapshot_hash"] == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert provenance["config_hash"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert provenance["git_commit"] == expected_commit
    assert HEX_SHA1_RE.fullmatch(str(provenance["git_commit"]))
    assert provenance["timestamp"] == stamp

    repeat = build_provenance(
        model="gemini-2.5-flash",
        model_version="2026-01-01",
        provider="google",
        system_prompt=prompt_text,
        tool_descriptions=tool_file,
        question_set=question_set,
        snapshot=snapshot,
        config=config,
        repo_root=repo,
        timestamp=stamp,
    )
    assert repeat == provenance


def test_build_provenance_hashes_path_prompt_and_text_tool_descriptions(tmp_path: Path) -> None:
    prompt_file = tmp_path / "system_prompt.txt"
    prompt_file.write_text("System prompt from file.", encoding="utf-8")
    tool_text = "Tool description as text."
    stamp = "2026-02-03T04:05:06Z"

    provenance = build_provenance(
        model="gemini-2.5-flash",
        model_version="2026-01-01",
        provider="google",
        system_prompt=prompt_file,
        tool_descriptions=tool_text,
        timestamp=stamp,
    )

    assert provenance["system_prompt_hash"] == sha256_file(prompt_file)
    assert provenance["tool_description_hash"] == sha256_text(tool_text)
    assert provenance["question_set_hash"] is None
    assert provenance["snapshot_hash"] is None
    assert provenance["config_hash"] is None
    assert provenance["timestamp"] == stamp


def test_build_provenance_missing_optionals_become_none(tmp_path: Path) -> None:
    outside = tmp_path / "not-a-repo"
    outside.mkdir()
    stamp = "2026-03-04T05:06:07Z"

    provenance = build_provenance(
        model="gemini-2.5-flash",
        model_version="2026-01-01",
        provider="google",
        repo_root=outside,
        timestamp=stamp,
    )

    assert provenance["system_prompt_hash"] is None
    assert provenance["tool_description_hash"] is None
    assert provenance["question_set_hash"] is None
    assert provenance["snapshot_hash"] is None
    assert provenance["config_hash"] is None
    assert provenance["git_commit"] is None
    assert provenance["timestamp"] == stamp


def test_build_provenance_defaults_timestamp(tmp_path: Path) -> None:
    outside = tmp_path / "not-a-repo"
    outside.mkdir()

    provenance = build_provenance(
        model="gemini-2.5-flash",
        model_version="2026-01-01",
        provider="google",
        repo_root=outside,
    )

    stamp = provenance["timestamp"]
    assert isinstance(stamp, str)
    assert stamp.endswith("Z")
    parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    assert parsed.tzinfo == UTC


def test_build_provenance_defaults_model_tracking_fields(tmp_path: Path) -> None:
    outside = tmp_path / "not-a-repo"
    outside.mkdir()
    stamp = "2026-04-05T06:07:08Z"

    provenance = build_provenance(
        model="gemini-2.5-flash",
        model_version="2026-01-01",
        provider="google",
        repo_root=outside,
        timestamp=stamp,
    )

    assert {"configured_model", "resolved_models", "model_changed"}.issubset(
        REQUIRED_PROVENANCE_KEYS
    )
    assert provenance["configured_model"] == "gemini-2.5-flash"
    assert provenance["resolved_models"] == ["gemini-2.5-flash"]
    assert provenance["model_changed"] is False


def test_build_provenance_records_resolved_model_changes(tmp_path: Path) -> None:
    outside = tmp_path / "not-a-repo"
    outside.mkdir()
    stamp = "2026-04-05T06:07:08Z"

    provenance = build_provenance(
        model="cheap-alias",
        configured_model="cheap-alias",
        resolved_models=["resolved-one", "resolved-two"],
        model_changed=True,
        model_version="2026-01-01",
        provider="router",
        repo_root=outside,
        timestamp=stamp,
    )

    assert provenance["configured_model"] == "cheap-alias"
    assert provenance["resolved_models"] == ["resolved-one", "resolved-two"]
    assert provenance["model_changed"] is True

    computed = build_provenance(
        model="cheap-alias",
        configured_model="cheap-alias",
        resolved_models=["resolved-one", "resolved-two"],
        model_version="2026-01-01",
        provider="router",
        repo_root=outside,
        timestamp=stamp,
    )
    assert computed["model_changed"] is True
