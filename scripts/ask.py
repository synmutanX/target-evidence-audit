#!/usr/bin/env python3
"""Answer one target-evidence question and record the run and tool traces."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from agent.budget import RunBudget
from agent.client import LLMClientError, LLMConfigError, create_llm_client
from agent.graph import TargetEvidenceAgent, load_system_prompt
from agent.mcp_client import MCPToolClient, load_tool_descriptions

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/default.yaml"
DEFAULT_SNAPSHOT_DIR = "data/snapshot"
DEFAULT_TRACE = "traces/ask.jsonl"

_SECRET_PATTERNS = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}"),
    re.compile(r"sk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
)
_SENSITIVE_ENV_MARKERS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "AUTH", "HEADER", "BASE_URL")


def _resolve_input_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (REPO_ROOT / path).resolve()


def _redact(text: str) -> str:
    redacted = text
    for key, value in os.environ.items():
        if not value or len(value) < 8:
            continue
        if any(marker in key.upper() for marker in _SENSITIVE_ENV_MARKERS):
            redacted = redacted.replace(value, "[redacted]")
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[redacted]", redacted)
    return redacted


async def _run_question(
    *,
    question: str,
    llm: Any,
    snapshot_dir: Path,
    trace_path: Path,
    system_prompt: str,
    tool_descriptions: dict[str, str],
    max_tool_calls: int,
    max_output_tokens: int,
    budget: RunBudget | None = None,
) -> dict[str, Any]:
    active_budget = budget if budget is not None else RunBudget()
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    async with MCPToolClient(snapshot_dir, trace_path=trace_path) as tool_client:
        agent = TargetEvidenceAgent(
            llm,
            tool_client,
            system_prompt=system_prompt,
            tool_descriptions=tool_descriptions,
            max_tool_calls=max_tool_calls,
            max_output_tokens=max_output_tokens,
            budget=active_budget,
        )
        result = await agent.run(question)

    event = {
        "event": "run",
        "question": question,
        "answer": result["answer"],
        "schema_failure": result["schema_failure"],
        "error": result["error"],
        "model": result["model"],
        "configured_model": result["configured_model"],
        "resolved_model": result["resolved_model"],
        "resolved_models": result["resolved_models"],
        "model_changed": result["model_changed"],
        "provider": result["provider"],
        "usage": result["usage"],
        "llm_calls": result["llm_calls"],
        "tool_calls": result["tool_calls"],
        "budget_stopped": result["budget_stopped"],
        "budget_stop_reason": result["budget_stop_reason"],
        "budget": active_budget.snapshot(),
    }
    with trace_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Answer one question with the agent.")
    parser.add_argument("--question", required=True, help="Question to answer.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to the YAML config.")
    parser.add_argument(
        "--snapshot-dir",
        default=DEFAULT_SNAPSHOT_DIR,
        help="Path to the pinned snapshot directory.",
    )
    parser.add_argument(
        "--trace",
        default=DEFAULT_TRACE,
        help="Path to the JSONL trace file.",
    )
    args = parser.parse_args(argv)

    config_path = _resolve_input_path(args.config)
    snapshot_dir = _resolve_input_path(args.snapshot_dir)
    trace_path = Path(args.trace).resolve()

    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise LLMConfigError("config must be a YAML mapping")
        llm = create_llm_client(config, dotenv_path=REPO_ROOT / ".env")
        agent_config = config.get("agent") or {}
        max_tool_calls = int(agent_config.get("max_tool_calls", 8))
        max_output_tokens = int(agent_config.get("max_output_tokens", 1024))
        budget = RunBudget.from_config(config.get("budget") or {})
        result = asyncio.run(
            _run_question(
                question=args.question,
                llm=llm,
                snapshot_dir=snapshot_dir,
                trace_path=trace_path,
                system_prompt=load_system_prompt(),
                tool_descriptions=load_tool_descriptions(),
                max_tool_calls=max_tool_calls,
                max_output_tokens=max_output_tokens,
                budget=budget,
            )
        )
    except (LLMConfigError, LLMClientError) as exc:
        print(f"error: {_redact(str(exc))}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("answer") is not None else 1


if __name__ == "__main__":
    sys.exit(main())
