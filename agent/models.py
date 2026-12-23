"""Shared request/response and structured-answer models for the agent layer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolDefinition(BaseModel):
    """A tool exposed to the LLM, with a JSON-schema input definition."""

    name: str
    description: str
    input_schema: dict[str, Any]


class ToolCall(BaseModel):
    """A tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Usage(BaseModel):
    """Token and cost accounting for a single model call."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    """Provider-neutral response from a chat completion call."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    reasoning_content: str | None = None
    model: str = ""
    provider: str = ""
    usage: Usage = Field(default_factory=Usage)
    finish_reason: str | None = None


class Claim(BaseModel):
    """One discrete, checkable statement in a structured answer."""

    model_config = {"extra": "forbid"}

    text: str
    type: str
    subject: str
    predicate: str
    object: Any
    evidence_ids: list[str]


class StructuredAnswer(BaseModel):
    """The agent's final answer shape."""

    model_config = {"extra": "forbid"}

    verdict: str
    claims: list[Claim]
    status: Literal["answered", "insufficient_evidence", "not_in_snapshot"]
