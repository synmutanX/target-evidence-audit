#!/usr/bin/env python3
"""Render README.md from docs/README.template.md and results/summary.json.

No analysis number may be typed into the template or README by hand. Template
placeholders resolve only against results/summary.json; ``--check`` fails when
the committed README differs from a fresh render.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = "docs/README.template.md"
DEFAULT_SUMMARY = "results/summary.json"
DEFAULT_OUTPUT = "README.md"

PLACEHOLDER_RE = re.compile(
    r"\{\{\s*([A-Za-z0-9_.-]+)\s*(?:\|\s*([A-Za-z0-9_]+)\s*)?\}\}"
)


def _resolve(summary: Mapping[str, Any], path: str) -> Any:
    current: Any = summary
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise KeyError(path)
        current = current[part]
    return current


def _format_value(value: Any, spec: str | None) -> str:
    if spec is None:
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)
    if spec == "pct":
        return f"{float(value) * 100:.2f}%"
    if spec == "pct1":
        return f"{float(value) * 100:.1f}%"
    if spec == "pp":
        return f"{float(value) * 100:.2f}"
    if spec == "pp1":
        return f"{float(value) * 100:.1f}"
    if spec == "int":
        return f"{int(round(float(value))):,}"
    if spec == "float1":
        return f"{float(value):,.1f}"
    if spec == "float2":
        return f"{float(value):,.2f}"
    raise ValueError(f"unknown placeholder format: {spec}")


def render_template(template_text: str, summary: Mapping[str, Any]) -> str:
    """Replace all ``{{path|format}}`` placeholders with summary values."""
    missing: list[str] = []
    unknown_formats: list[str] = []

    def replace(match: re.Match[str]) -> str:
        path = match.group(1)
        spec = match.group(2)
        try:
            value = _resolve(summary, path)
        except KeyError:
            missing.append(path)
            return match.group(0)
        try:
            return _format_value(value, spec)
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and str(exc).startswith("unknown placeholder"):
                unknown_formats.append(match.group(0))
                return match.group(0)
            raise

    rendered = PLACEHOLDER_RE.sub(replace, template_text)
    if missing:
        raise ValueError(
            "unknown placeholder path(s): "
            + ", ".join(sorted(set(missing)))
        )
    if unknown_formats:
        raise ValueError(
            "unknown placeholder format(s): "
            + ", ".join(sorted(set(unknown_formats)))
        )
    leftover = PLACEHOLDER_RE.findall(rendered)
    if leftover:
        raise ValueError(f"unresolved template placeholder(s): {leftover}")
    return rendered


def render_from_files(
    template_path: str | Path,
    summary_path: str | Path,
) -> str:
    template = Path(template_path).read_text(encoding="utf-8")
    summary_raw = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if not isinstance(summary_raw, Mapping):
        raise ValueError("summary JSON must be an object")
    rendered = render_template(template, summary_raw)
    if not rendered.endswith("\n"):
        rendered += "\n"
    return rendered


def _resolve_cli_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--template",
        default=DEFAULT_TEMPLATE,
        help=f"Markdown template path (default: {DEFAULT_TEMPLATE}).",
    )
    parser.add_argument(
        "--summary",
        default=DEFAULT_SUMMARY,
        help=f"Summary JSON path (default: {DEFAULT_SUMMARY}).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Rendered README path (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if the committed README differs from a fresh render.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    template_path = _resolve_cli_path(args.template)
    summary_path = _resolve_cli_path(args.summary)
    output_path = _resolve_cli_path(args.output)
    try:
        rendered = render_from_files(template_path, summary_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.check:
        try:
            committed = output_path.read_text(encoding="utf-8")
        except OSError:
            committed = ""
        if committed != rendered:
            print(
                f"README is out of date: {output_path}; run scripts/render_readme.py",
                file=sys.stderr,
            )
            return 1
        print(f"README matches {template_path} + {summary_path}")
        return 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
