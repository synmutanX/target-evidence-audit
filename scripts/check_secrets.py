#!/usr/bin/env python3
"""Fail if a likely credential appears in the repository or its history.

Findings include only the path, line number, and detector name. Matched values
are never printed or stored in a finding.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {
    ".cache",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "node_modules",
    "dist",
    "build",
}
SKIP_DIR_SUFFIXES = (".egg-info",)
SKIP_FILES = {".env"}
PLACEHOLDER_VALUES = {
    "changeme",
    "change_me",
    "example",
    "placeholder",
    "todo",
    "none",
    "null",
}


@dataclass(frozen=True)
class SecretPattern:
    name: str
    regex: re.Pattern[str]


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    kind: str


SECRET_PATTERNS = (
    SecretPattern("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}")),
    SecretPattern(
        "openai_key",
        re.compile(r"sk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{20,}"),
    ),
    SecretPattern("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
    SecretPattern(
        "github_token",
        re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{20,})"),
    ),
    SecretPattern("aws_access_key_id", re.compile(r"AKIA[0-9A-Z]{16}")),
    SecretPattern(
        "private_key",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    ),
)
GENERIC_ASSIGNMENT = re.compile(
    r"(?i)\b(?:api[_-]?key|secret|token|password|passwd|pwd)\b"
    r"\s*[:=]\s*['\"]?([A-Za-z0-9_\-./+=]{20,})['\"]?"
)


def _line_number(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def _looks_like_placeholder(value: str) -> bool:
    normalized = value.strip().strip("'\"").lower()
    if not normalized or normalized in PLACEHOLDER_VALUES:
        return True
    if normalized.startswith(("your_", "example", "replace_", "<", "${", "{{", "$")):
        return True
    return len(set(normalized)) == 1


def scan_text(text: str, *, path: str) -> list[Finding]:
    """Scan text for likely credentials without retaining matched values."""
    findings: list[Finding] = []
    seen: set[tuple[int, str]] = set()

    for pattern in SECRET_PATTERNS:
        for match in pattern.regex.finditer(text):
            line = _line_number(text, match.start())
            key = (line, pattern.name)
            if key not in seen:
                findings.append(Finding(path=path, line=line, kind=pattern.name))
                seen.add(key)

    for match in GENERIC_ASSIGNMENT.finditer(text):
        if _looks_like_placeholder(match.group(1)):
            continue
        line = _line_number(text, match.start())
        key = (line, "secret_assignment")
        if key not in seen:
            findings.append(Finding(path=path, line=line, kind="secret_assignment"))
            seen.add(key)

    return sorted(findings, key=lambda finding: (finding.line, finding.kind))


def _iter_text_files(root: Path) -> Iterator[tuple[str, str]]:
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in SKIP_DIRS
            and not name.endswith(SKIP_DIR_SUFFIXES)
            and not (current / name).is_symlink()
        )
        for filename in sorted(filenames):
            if filename in SKIP_FILES:
                continue
            path = current / filename
            if path.is_symlink() or not path.is_file():
                continue
            data = path.read_bytes()
            if b"\x00" in data:
                continue
            yield path.relative_to(root).as_posix(), data.decode("utf-8", errors="replace")


def scan_repository(root: Path) -> list[Finding]:
    """Scan files under root, skipping local .env and generated/binary paths."""
    root = Path(root)
    findings: list[Finding] = []
    for relative, text in _iter_text_files(root):
        findings.extend(scan_text(text, path=relative))
    return findings


def scan_git_history(root: Path) -> list[Finding]:
    """Scan every committed patch in a git repository without printing values."""
    root = Path(root)
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "log", "--all", "-p", "--no-color"],
            check=True,
            capture_output=True,
            text=True,
            errors="replace",
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []

    findings: list[Finding] = []
    commit = "unknown"
    for output_line, text in enumerate(completed.stdout.splitlines(), start=1):
        parts = text.split()
        if text.startswith("commit ") and len(parts) == 2:
            commit = parts[1][:12]
        for finding in scan_text(text, path=f"git-history:{commit}"):
            findings.append(Finding(path=finding.path, line=output_line, kind=finding.kind))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="repository directory to scan (default: this repository)",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="also scan all committed revisions with git log",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"not a directory: {root}")

    findings = scan_repository(root)
    if args.history:
        findings.extend(scan_git_history(root))

    if findings:
        for finding in findings:
            print(f"Possible secret ({finding.kind}) at {finding.path}:{finding.line}")
        print(f"Found {len(findings)} possible secret(s); values are not printed.")
        return 1

    print("No secrets detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
