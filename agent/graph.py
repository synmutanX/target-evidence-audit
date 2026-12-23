"""LangGraph agent that answers target-evidence questions with MCP tools."""

from __future__ import annotations

import asyncio
import json
import operator
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agent.budget import RunBudget
from agent.mcp_client import ToolExecutor, load_tool_descriptions
from agent.models import LLMResponse, StructuredAnswer, ToolCall, ToolDefinition

DEFAULT_SYSTEM_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "system.txt"
MAX_TOOL_CALLS_ERROR = "max_tool_calls_exceeded"


def load_system_prompt(path: str | Path | None = None) -> str:
    """Load the system prompt, stripping trailing newline characters only."""

    prompt_path = Path(path) if path is not None else DEFAULT_SYSTEM_PROMPT_PATH
    return prompt_path.read_text(encoding="utf-8").rstrip("\r\n")


class AgentState(TypedDict, total=False):
    """State passed between LangGraph nodes."""

    messages: Annotated[list[dict[str, Any]], operator.add]
    tools: list[ToolDefinition]
    answer: dict[str, Any] | None
    schema_failure: dict[str, Any] | None
    error: str | None
    configured_model: str
    model: str
    resolved_models: Annotated[list[str], operator.add]
    usage: dict[str, Any]
    provider: str
    llm_calls: int
    tool_calls: int
    invalid_attempts: int
    pending_tool_calls: list[dict[str, Any]]
    next_step: str


def _normalize_tool_call(tool_call: ToolCall | dict[str, Any]) -> dict[str, Any]:
    if isinstance(tool_call, ToolCall):
        call_id = tool_call.id
        name = tool_call.name
        arguments = tool_call.arguments
    elif isinstance(tool_call, dict):
        call_id = str(tool_call.get("id", ""))
        name = str(tool_call.get("name", ""))
        arguments = tool_call.get("arguments")
    else:
        call_id = str(getattr(tool_call, "id", ""))
        name = str(getattr(tool_call, "name", ""))
        arguments = getattr(tool_call, "arguments", None)
    if not isinstance(arguments, dict):
        arguments = {}
    return {"id": call_id, "name": name, "arguments": dict(arguments)}


def _build_advertised_tools(
    raw_tools: list[Any],
    tool_descriptions: dict[str, str],
) -> list[ToolDefinition]:
    advertised: list[ToolDefinition] = []
    for raw in raw_tools:
        if isinstance(raw, ToolDefinition):
            name = raw.name
            raw_description = raw.description
            schema = raw.input_schema
        elif isinstance(raw, dict):
            name = str(raw.get("name", ""))
            raw_description = raw.get("description", "")
            schema = raw.get("input_schema", raw.get("inputSchema", {}))
        else:
            name = str(getattr(raw, "name", ""))
            raw_description = getattr(raw, "description", "") or ""
            schema = getattr(raw, "input_schema", None)
            if schema is None:
                schema = getattr(raw, "inputSchema", {}) or {}

        description = tool_descriptions[name] if name in tool_descriptions else raw_description
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"tool {name!r} has no description")
        advertised.append(
            ToolDefinition(
                name=name,
                description=description,
                input_schema=schema if isinstance(schema, dict) else {},
            )
        )
    return advertised


def _add_usage(current: dict[str, Any], usage: Any) -> dict[str, Any]:
    input_tokens = current["input_tokens"] + int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = current["output_tokens"] + int(getattr(usage, "output_tokens", 0) or 0)
    total_tokens = current["total_tokens"] + int(getattr(usage, "total_tokens", 0) or 0)
    previous_cost = current.get("cost_usd")
    call_cost = getattr(usage, "cost_usd", None)
    if previous_cost is None or call_cost is None:
        cost_usd = None
    else:
        cost_usd = float(previous_cost) + float(call_cost)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
    }


def _parse_answer(raw_text: str) -> tuple[StructuredAnswer | None, str | None]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc}"
    try:
        validated = StructuredAnswer.model_validate(parsed)
    except ValidationError as exc:
        return None, f"Invalid StructuredAnswer: {exc}"
    return validated, None


def _correction_message(error: str) -> str:
    schema = json.dumps(
        StructuredAnswer.model_json_schema(),
        ensure_ascii=False,
        sort_keys=True,
    )
    return (
        "Your previous response was not a valid StructuredAnswer. "
        f"Validation error: {error}\n"
        "Return only one JSON object, with no markdown fences or extra text, "
        "matching this JSON Schema:\n"
        f"{schema}"
    )


def _tool_result_content(result: Any) -> str:
    if isinstance(result, str):
        try:
            json.loads(result)
        except json.JSONDecodeError:
            return json.dumps(result, ensure_ascii=False)
        return result
    if not isinstance(result, dict | list) and hasattr(result, "structured_content"):
        structured = result.structured_content
        if structured is not None:
            return json.dumps(structured, ensure_ascii=False, sort_keys=True)
    return json.dumps(result, ensure_ascii=False, sort_keys=True, default=str)


def _route_after_llm(state: AgentState) -> str:
    return state.get("next_step", "end")


def _route_after_tools(state: AgentState) -> str:
    return state.get("next_step", "end")


class TargetEvidenceAgent:
    """Tool-calling agent over an MCP-style tool executor and sync LLM client."""

    def __init__(
        self,
        llm: Any,
        tool_executor: ToolExecutor,
        *,
        system_prompt: str,
        tool_descriptions: dict[str, str] | None = None,
        max_tool_calls: int = 8,
        max_output_tokens: int = 1024,
        budget: RunBudget | None = None,
    ) -> None:
        self.llm = llm
        self.tool_executor = tool_executor
        self.system_prompt = system_prompt
        self.tool_descriptions = (
            tool_descriptions if tool_descriptions is not None else load_tool_descriptions()
        )
        self.max_tool_calls = max_tool_calls
        self.max_output_tokens = max_output_tokens
        self.budget = budget
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(AgentState)
        builder.add_node("call_llm", self._call_llm)
        builder.add_node("execute_tools", self._execute_tools)
        builder.add_edge(START, "call_llm")
        builder.add_conditional_edges(
            "call_llm",
            _route_after_llm,
            {"call_llm": "call_llm", "execute_tools": "execute_tools", "end": END},
        )
        builder.add_conditional_edges(
            "execute_tools",
            _route_after_tools,
            {"call_llm": "call_llm", "end": END},
        )
        return builder.compile()

    async def _call_llm(self, state: AgentState) -> dict[str, Any]:
        budget = self.budget
        if budget is not None:
            stop_reason = budget.try_begin_call()
            if stop_reason is not None:
                return {
                    "answer": None,
                    "pending_tool_calls": [],
                    "next_step": "end",
                }
        messages = state["messages"]
        response: LLMResponse = await asyncio.to_thread(
            self.llm.complete,
            messages,
            tools=state["tools"],
            max_tokens=self.max_output_tokens,
        )
        normalized_calls = [
            _normalize_tool_call(tool_call) for tool_call in (response.tool_calls or [])
        ]
        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": response.content or "",
            "tool_calls": normalized_calls,
        }
        if response.reasoning_content is not None:
            assistant_message["reasoning_content"] = response.reasoning_content

        usage = _add_usage(state["usage"], response.usage)
        configured_model = state.get("configured_model") or getattr(self.llm, "model", "") or ""
        resolved_model = response.model or configured_model
        provider = (
            response.provider or getattr(self.llm, "provider", "") or state.get("provider", "")
        )
        base_update: dict[str, Any] = {
            "messages": [assistant_message],
            "usage": usage,
            "llm_calls": state["llm_calls"] + 1,
            "configured_model": configured_model,
            "resolved_models": [resolved_model],
            "model": resolved_model,
            "provider": provider,
        }
        budget_stop_reason = budget.record_usage(response.usage) if budget is not None else None

        if normalized_calls:
            if budget_stop_reason is not None:
                return {
                    **base_update,
                    "answer": None,
                    "pending_tool_calls": [],
                    "next_step": "end",
                }
            return {
                **base_update,
                "pending_tool_calls": normalized_calls,
                "next_step": "execute_tools",
            }

        raw_text = assistant_message["content"]
        parsed, error = _parse_answer(raw_text)
        if parsed is not None:
            return {
                **base_update,
                "answer": parsed.model_dump(),
                "pending_tool_calls": [],
                "next_step": "end",
            }

        if budget_stop_reason is not None:
            return {
                **base_update,
                "answer": None,
                "pending_tool_calls": [],
                "next_step": "end",
            }

        attempts = state["invalid_attempts"] + 1
        error_text = error or "invalid response"
        if attempts >= 2:
            return {
                **base_update,
                "invalid_attempts": attempts,
                "schema_failure": {
                    "error": error_text,
                    "raw_text": raw_text,
                    "attempts": 2,
                },
                "pending_tool_calls": [],
                "next_step": "end",
            }
        return {
            **base_update,
            "messages": [
                assistant_message,
                {"role": "user", "content": _correction_message(error_text)},
            ],
            "invalid_attempts": attempts,
            "pending_tool_calls": [],
            "next_step": "call_llm",
        }

    async def _execute_tools(self, state: AgentState) -> dict[str, Any]:
        if self.budget is not None and self.budget.stopped:
            return {
                "answer": None,
                "pending_tool_calls": [],
                "next_step": "end",
            }
        pending = state.get("pending_tool_calls", [])
        executed = state["tool_calls"]
        new_messages: list[dict[str, Any]] = []
        error: str | None = None

        for call in pending:
            if executed >= self.max_tool_calls:
                error = MAX_TOOL_CALLS_ERROR
                break
            result = await self.tool_executor.call_tool(call["name"], call["arguments"])
            new_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": call["name"],
                    "content": _tool_result_content(result),
                }
            )
            executed += 1

        update: dict[str, Any] = {
            "messages": new_messages,
            "tool_calls": executed,
            "pending_tool_calls": [],
            "next_step": "end" if error is not None else "call_llm",
        }
        if error is not None:
            update["error"] = error
            update["answer"] = None
        return update

    async def run(self, question: str) -> dict[str, Any]:
        raw_tools = await self.tool_executor.list_tools()
        advertised_tools = _build_advertised_tools(raw_tools, self.tool_descriptions)
        configured_model = getattr(self.llm, "model", "") or ""
        initial_state: AgentState = {
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": question},
            ],
            "tools": advertised_tools,
            "answer": None,
            "schema_failure": None,
            "error": None,
            "configured_model": configured_model,
            "model": configured_model,
            "resolved_models": [],
            "provider": getattr(self.llm, "provider", "") or "",
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            },
            "llm_calls": 0,
            "tool_calls": 0,
            "invalid_attempts": 0,
            "pending_tool_calls": [],
            "next_step": "end",
        }
        final_state = await self._graph.ainvoke(
            initial_state,
            config={"recursion_limit": max(10, 2 * self.max_tool_calls + 10)},
        )
        usage = final_state["usage"]
        resolved_models = list(final_state.get("resolved_models", []))
        configured_model = (
            final_state.get("configured_model") or getattr(self.llm, "model", "") or ""
        )
        unique_models = set(resolved_models)
        model_changed = len(unique_models) > 1
        resolved_model = next(iter(unique_models)) if len(unique_models) == 1 else None
        if resolved_model is not None:
            model = resolved_model
        elif resolved_models:
            model = resolved_models[-1]
        else:
            model = configured_model
        budget_snapshot = self.budget.snapshot() if self.budget is not None else None
        budget_stopped = (
            bool(budget_snapshot["stopped"]) if budget_snapshot is not None else False
        )
        budget_stop_reason = (
            budget_snapshot["stop_reason"] if budget_snapshot is not None else None
        )
        return {
            "answer": final_state.get("answer"),
            "schema_failure": final_state.get("schema_failure"),
            "error": final_state.get("error"),
            "model": model,
            "configured_model": configured_model,
            "resolved_model": resolved_model,
            "resolved_models": resolved_models,
            "model_changed": model_changed,
            "provider": final_state.get("provider") or getattr(self.llm, "provider", "") or "",
            "usage": {
                "input_tokens": usage["input_tokens"],
                "output_tokens": usage["output_tokens"],
                "total_tokens": usage["total_tokens"],
                "cost_usd": usage["cost_usd"],
            },
            "llm_calls": final_state["llm_calls"],
            "tool_calls": final_state["tool_calls"],
            "budget_stopped": budget_stopped,
            "budget_stop_reason": budget_stop_reason,
        }
