"""Tests for the repository secret scanner. Offline and deterministic."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts import check_secrets

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fake_anthropic_key() -> str:
    return "sk-" + "ant-" + "A" * 24


def _run_git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def test_clean_repository_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert check_secrets.scan_repository(REPO_ROOT) == []
    assert check_secrets.main([]) == 0
    assert "No secrets detected." in capsys.readouterr().out


def test_planted_fake_key_fails_without_echo(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_key = _fake_anthropic_key()
    fixture = tmp_path / "fixture.env"
    fixture.write_text(f"ANTHROPIC_API_KEY={fake_key}\n", encoding="utf-8")

    findings = check_secrets.scan_repository(tmp_path)
    assert findings
    assert findings[0].path == "fixture.env"

    assert check_secrets.main(["--root", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert "fixture.env" in captured.out
    assert fake_key not in captured.out
    assert fake_key not in captured.err


def test_local_dotenv_is_skipped(tmp_path: Path) -> None:
    fake_key = _fake_anthropic_key()
    (tmp_path / ".env").write_text(f"ANTHROPIC_API_KEY={fake_key}\n", encoding="utf-8")

    assert check_secrets.scan_repository(tmp_path) == []


def test_git_history_scan_finds_planted_key(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _run_git(repo, "init", "-q")
    _run_git(repo, "config", "user.name", "Test")
    _run_git(repo, "config", "user.email", "test@example.invalid")
    fake_key = _fake_anthropic_key()
    (repo / "fixture.env").write_text(f"ANTHROPIC_API_KEY={fake_key}\n", encoding="utf-8")
    _run_git(repo, "add", "fixture.env")
    _run_git(repo, "commit", "-q", "-m", "fixture")

    findings = check_secrets.scan_git_history(repo)
    assert findings

    assert check_secrets.main(["--root", str(repo), "--history"]) == 1
    captured = capsys.readouterr()
    assert "git-history:" in captured.out
    assert fake_key not in captured.out
    assert fake_key not in captured.err


def test_git_history_scan_ignores_non_repo(tmp_path: Path) -> None:
    assert check_secrets.scan_git_history(tmp_path) == []
