"""Checks for generated summary and README reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import build_summary, render_readme

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_committed_summary_matches_fresh_build() -> None:
    fresh = build_summary.serialize_summary(build_summary.build_summary())
    committed = (REPO_ROOT / "results" / "summary.json").read_text(encoding="utf-8")
    assert committed == fresh


def test_committed_readme_matches_fresh_render() -> None:
    rendered = render_readme.render_from_files(
        REPO_ROOT / "docs" / "README.template.md",
        REPO_ROOT / "results" / "summary.json",
    )
    committed = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert rendered == committed
    assert "{{" not in rendered


def test_render_check_fails_when_readme_drifts(tmp_path: Path) -> None:
    template = tmp_path / "template.md"
    summary = tmp_path / "summary.json"
    output = tmp_path / "README.md"
    template.write_text("value={{demo.value}}\n", encoding="utf-8")
    summary.write_text(json.dumps({"demo": {"value": 7}}), encoding="utf-8")
    output.write_text("value=8\n", encoding="utf-8")

    args = [
        "--template",
        str(template),
        "--summary",
        str(summary),
        "--output",
        str(output),
        "--check",
    ]
    assert render_readme.main(args) == 1

    output.write_text("value=7\n", encoding="utf-8")
    assert render_readme.main(args) == 0


def test_render_rejects_unknown_placeholder(tmp_path: Path) -> None:
    template = tmp_path / "template.md"
    summary = tmp_path / "summary.json"
    template.write_text("{{missing.value}}\n", encoding="utf-8")
    summary.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown placeholder"):
        render_readme.render_from_files(template, summary)
