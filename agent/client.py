"""Provider-agnostic LLM client layer.

OpenAI uses the official OpenAI Python SDK (with its standard headers) so
custom routers behind Cloudflare accept the client signature. Anthropic and
Gemini use the module-level ``_post_json`` helper. API keys are read from the
environment (or an optional .env file) and are never logged or placed in
request payloads.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from openai import OpenAI

from agent.models import LLMResponse, ToolCall, ToolDefinition, Usage

DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
ANTHROPIC_VERSION = "2023-06-01"
_EXPORT_PREFIX = re.compile(r"^export\s+")
_COST_KEYS = ("cost_usd", "cost", "total_cost_usd", "total_cost")
_COST_HEADER_KEYS = (
    "x-litellm-response-cost",
    "x-litellm-response-cost-usd",
    "x-cost-usd",
    "x-response-cost",
)


class LLMConfigError(ValueError):
    """Invalid or incomplete LLM configuration."""


class LLMClientError(RuntimeError):
    """A model request or response could not be completed."""


def parse_dotenv(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a .env file.

    Blank lines, full-line comments, and lines without ``=`` are skipped.
    A defensive ``export `` prefix is accepted and matching surrounding
    quotes are stripped from values. Values are never printed or logged.
    """

    path = Path(path)
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        line = _EXPORT_PREFIX.sub("", line, count=1)
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _tool_fields(tool: ToolDefinition | Mapping[str, Any]) -> tuple[str, str, dict[str, Any]]:
    if isinstance(tool, Mapping):
        name = tool.get("name", "")
        description = tool.get("description", "")
        schema = tool.get("input_schema", tool.get("parameters", {}))
    else:
        name = getattr(tool, "name", "")
        description = getattr(tool, "description", "")
        schema = getattr(tool, "input_schema", {})
    if not isinstance(schema, Mapping):
        schema = {}
    return _text(name), _text(description), dict(schema)


def _tool_call_fields(tool_call: Any) -> tuple[str, str, Any]:
    if isinstance(tool_call, Mapping):
        call_id = tool_call.get("id", "")
        function = tool_call.get("function")
        if isinstance(function, Mapping):
            name = function.get("name", "")
            arguments = function.get("arguments", {})
        else:
            name = tool_call.get("name", "")
            arguments = tool_call.get("arguments", {})
    else:
        call_id = getattr(tool_call, "id", "")
        name = getattr(tool_call, "name", "")
        arguments = getattr(tool_call, "arguments", {})
    return _text(call_id), _text(name), arguments


def _arguments_to_json(arguments: Any) -> str:
    if isinstance(arguments, str):
        return arguments
    if arguments is None:
        arguments = {}
    return json.dumps(arguments, ensure_ascii=False)


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"tool arguments are not valid JSON: {exc.msg}") from None
        if not isinstance(parsed, Mapping):
            raise LLMClientError("tool arguments must decode to a JSON object")
        return dict(parsed)
    raise LLMClientError("tool arguments must be a JSON object or string")


def build_openai_payload(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[ToolDefinition | Mapping[str, Any]] | None,
    max_tokens: int,
) -> dict[str, Any]:
    """Convert normalized conversation messages to an OpenAI chat payload."""

    converted: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            converted.append({"role": "system", "content": _text(message.get("content"))})
        elif role == "user":
            converted.append({"role": "user", "content": _text(message.get("content"))})
        elif role == "assistant":
            assistant: dict[str, Any] = {
                "role": "assistant",
                "content": _text(message.get("content")),
            }
            if message.get("reasoning_content") is not None:
                assistant["reasoning_content"] = _text(message.get("reasoning_content"))
            raw_tool_calls = message.get("tool_calls") or []
            tool_calls = []
            for raw_call in raw_tool_calls:
                call_id, name, arguments = _tool_call_fields(raw_call)
                tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": _arguments_to_json(arguments),
                        },
                    }
                )
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            converted.append(assistant)
        elif role == "tool":
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": _text(message.get("tool_call_id")),
                    "content": _text(message.get("content")),
                }
            )
        else:
            converted.append(
                {"role": _text(role or "user"), "content": _text(message.get("content"))}
            )

    payload: dict[str, Any] = {
        "model": model,
        "messages": converted,
        "max_tokens": max_tokens,
    }
    tool_specs = []
    for tool in tools or []:
        name, description, schema = _tool_fields(tool)
        tool_specs.append(
            {
                "type": "function",
                "function": {"name": name, "description": description, "parameters": schema},
            }
        )
    if tool_specs:
        payload["tools"] = tool_specs
    return payload


class LLMClient(Protocol):
    """Minimal synchronous client protocol implemented by every provider."""

    provider: str
    model: str

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolDefinition | Mapping[str, Any]] | None = None,
        *,
        max_tokens: int,
    ) -> LLMResponse: ...


def _redact(text: str, secret: str) -> str:
    cleaned = text
    for candidate in {secret, secret.strip()} if secret else set():
        if candidate:
            cleaned = cleaned.replace(candidate, "[REDACTED]")
    return cleaned


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _coerce_cost(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Mapping):
        nested = _first_present(value, ("usd", "amount", "total", "cost_usd"))
        return _coerce_cost(nested)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_cost(*sources: Any) -> float | None:
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        for key in _COST_KEYS:
            if key in source:
                cost = _coerce_cost(source[key])
                if cost is not None:
                    return cost
    return None


def _extract_cost_from_headers(headers: Mapping[str, Any]) -> float | None:
    lowered = {str(key).lower(): value for key, value in headers.items()}
    for key in _COST_HEADER_KEYS:
        if key in lowered:
            cost = _coerce_cost(lowered[key])
            if cost is not None:
                return cost
    return None


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: Mapping[str, str],
    timeout_seconds: float,
) -> dict[str, Any]:
    """POST a JSON payload and return the decoded JSON object response."""

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    request_headers.update(headers)
    request = urllib.request.Request(url, data=data, headers=request_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        raise LLMClientError(f"HTTP {exc.code}: {detail or exc.reason}") from None
    except Exception as exc:
        raise LLMClientError(f"request failed: {type(exc).__name__}: {exc}") from None
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise LLMClientError(f"response is not valid JSON: {exc.msg}") from None
    if not isinstance(parsed, dict):
        raise LLMClientError("response JSON must be an object")
    return parsed


def _openai_sdk_base_url(base_url: str) -> str:
    """Normalize a base URL before handing it to the OpenAI SDK."""

    base = base_url.rstrip("/")
    suffix = "/chat/completions"
    if base.endswith(suffix):
        base = base[: -len(suffix)]
    return base


def _create_openai_sdk_client(api_key: str, base_url: str, timeout_seconds: float) -> Any:
    """Create the official OpenAI client; tests monkeypatch this factory."""

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout_seconds,
        max_retries=0,
    )


class OpenAIClient:
    """OpenAI-compatible chat-completions client."""

    provider = "openai"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 120,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._api_key = api_key
        self._client = _create_openai_sdk_client(
            api_key,
            _openai_sdk_base_url(base_url),
            timeout_seconds,
        )

    def _redact(self, text: str) -> str:
        return _redact(text, self._api_key)

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolDefinition | Mapping[str, Any]] | None = None,
        *,
        max_tokens: int,
    ) -> LLMResponse:
        try:
            payload = build_openai_payload(self.model, messages, tools, max_tokens)
        except Exception as exc:
            raise LLMClientError(self._redact(f"failed to build request: {exc}")) from None
        create_kwargs: dict[str, Any] = {
            "model": payload["model"],
            "messages": payload["messages"],
            "max_tokens": payload["max_tokens"],
        }
        if "tools" in payload:
            create_kwargs["tools"] = payload["tools"]
        try:
            raw_response = self._client.chat.completions.with_raw_response.create(
                **create_kwargs
            )
            response = raw_response.parse()
            header_cost = _extract_cost_from_headers(raw_response.headers)
        except Exception as exc:
            raise LLMClientError(self._redact(f"OpenAI request failed: {exc}")) from None
        try:
            data = response.model_dump() if hasattr(response, "model_dump") else response
            if not isinstance(data, Mapping):
                raise LLMClientError("OpenAI response is not an object")
            return self._parse_response(data, header_cost=header_cost)
        except LLMClientError as exc:
            raise LLMClientError(self._redact(str(exc))) from None
        except Exception as exc:
            raise LLMClientError(self._redact(f"OpenAI response parse failed: {exc}")) from None

    def _parse_response(
        self,
        data: Mapping[str, Any],
        *,
        header_cost: float | None = None,
    ) -> LLMResponse:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMClientError("OpenAI response missing choices")
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise LLMClientError("OpenAI response choice is not an object")
        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise LLMClientError("OpenAI response choice missing message")

        tool_calls: list[ToolCall] = []
        raw_calls = message.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            raise LLMClientError("OpenAI response tool_calls is not a list")
        for index, raw_call in enumerate(raw_calls):
            if not isinstance(raw_call, Mapping):
                raise LLMClientError("OpenAI response tool call is not an object")
            function = raw_call.get("function") or {}
            if not isinstance(function, Mapping):
                raise LLMClientError("OpenAI response tool call function is not an object")
            name = function.get("name") or raw_call.get("name")
            if not name:
                raise LLMClientError("OpenAI response tool call missing function name")
            call_id = raw_call.get("id") or f"call_{index}"
            arguments = _parse_arguments(function.get("arguments", raw_call.get("arguments", {})))
            tool_calls.append(ToolCall(id=_text(call_id), name=_text(name), arguments=arguments))

        usage_raw = data.get("usage")
        usage_map: dict[str, Any] = dict(usage_raw) if isinstance(usage_raw, Mapping) else {}
        input_tokens = _as_int(
            _first_present(usage_map, ("prompt_tokens", "input_tokens")), 0
        )
        output_tokens = _as_int(
            _first_present(usage_map, ("completion_tokens", "output_tokens")), 0
        )
        raw_total = _first_present(usage_map, ("total_tokens",))
        total_default = input_tokens + output_tokens
        total_tokens = _as_int(raw_total, total_default) if raw_total is not None else total_default
        reasoning = message.get("reasoning_content")
        response_cost = _extract_cost(usage_map, data)
        if response_cost is None:
            response_cost = header_cost
        return LLMResponse(
            content=_text(message.get("content")),
            tool_calls=tool_calls,
            reasoning_content=None if reasoning is None else _text(reasoning),
            model=_text(message.get("model") or data.get("model") or self.model),
            provider=self.provider,
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                cost_usd=response_cost,
                raw=usage_map,
            ),
            finish_reason=(
                _text(choice.get("finish_reason"))
                if choice.get("finish_reason") is not None
                else None
            ),
        )


class AnthropicClient:
    """Minimal Anthropic Messages API client."""

    provider = "anthropic"

    def __init__(
        self,
        base_url: str | None,
        api_key: str,
        model: str,
        timeout_seconds: float = 120,
    ) -> None:
        self.base_url = (base_url or DEFAULT_ANTHROPIC_BASE_URL).rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._api_key = api_key
        if self.base_url.endswith("/v1/messages"):
            self._url = self.base_url
        elif self.base_url.endswith("/v1"):
            self._url = self.base_url + "/messages"
        else:
            self._url = self.base_url + "/v1/messages"

    def _redact(self, text: str) -> str:
        return _redact(text, self._api_key)

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolDefinition | Mapping[str, Any]] | None = None,
        *,
        max_tokens: int,
    ) -> LLMResponse:
        try:
            payload = self._build_payload(messages, tools, max_tokens)
        except Exception as exc:
            raise LLMClientError(self._redact(f"failed to build request: {exc}")) from None
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }
        try:
            data = _post_json(self._url, payload, headers, self.timeout_seconds)
        except Exception as exc:
            raise LLMClientError(self._redact(f"Anthropic request failed: {exc}")) from None
        try:
            return self._parse_response(data)
        except LLMClientError as exc:
            raise LLMClientError(self._redact(str(exc))) from None
        except Exception as exc:
            raise LLMClientError(self._redact(f"Anthropic response parse failed: {exc}")) from None

    def _build_payload(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolDefinition | Mapping[str, Any]] | None,
        max_tokens: int,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []
        last_tool_group = False
        for message in messages:
            role = message.get("role")
            if role == "system":
                system_parts.append(_text(message.get("content")))
                continue
            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                text = _text(message.get("content"))
                if text:
                    blocks.append({"type": "text", "text": text})
                for raw_call in message.get("tool_calls") or []:
                    call_id, name, arguments = _tool_call_fields(raw_call)
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call_id,
                            "name": name,
                            "input": _parse_arguments(arguments),
                        }
                    )
                if not blocks:
                    blocks.append({"type": "text", "text": ""})
                converted.append({"role": "assistant", "content": blocks})
                last_tool_group = False
            elif role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": _text(message.get("tool_call_id")),
                    "content": _text(message.get("content")),
                }
                if last_tool_group and converted and converted[-1]["role"] == "user":
                    converted[-1]["content"].append(block)
                else:
                    converted.append({"role": "user", "content": [block]})
                    last_tool_group = True
            else:
                converted.append({"role": "user", "content": _text(message.get("content"))})
                last_tool_group = False

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": converted,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        tool_specs = []
        for tool in tools or []:
            name, description, schema = _tool_fields(tool)
            tool_specs.append(
                {"name": name, "description": description, "input_schema": schema}
            )
        if tool_specs:
            payload["tools"] = tool_specs
        return payload

    def _parse_response(self, data: Mapping[str, Any]) -> LLMResponse:
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise LLMClientError("Anthropic response missing content blocks")
        texts: list[str] = []
        thoughts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in blocks:
            if not isinstance(block, Mapping):
                continue
            block_type = block.get("type")
            if block_type == "text":
                texts.append(_text(block.get("text")))
            elif block_type == "thinking":
                thoughts.append(_text(block.get("thinking")))
            elif block_type == "tool_use":
                name = block.get("name")
                if not name:
                    raise LLMClientError("Anthropic tool_use block missing name")
                tool_calls.append(
                    ToolCall(
                        id=_text(block.get("id") or f"call_{len(tool_calls)}"),
                        name=_text(name),
                        arguments=_parse_arguments(block.get("input", {})),
                    )
                )
        usage_raw = data.get("usage")
        usage_map: dict[str, Any] = dict(usage_raw) if isinstance(usage_raw, Mapping) else {}
        input_tokens = _as_int(_first_present(usage_map, ("input_tokens",)), 0)
        output_tokens = _as_int(_first_present(usage_map, ("output_tokens",)), 0)
        raw_total = _first_present(usage_map, ("total_tokens",))
        total_default = input_tokens + output_tokens
        total_tokens = _as_int(raw_total, total_default) if raw_total is not None else total_default
        return LLMResponse(
            content="".join(texts),
            tool_calls=tool_calls,
            reasoning_content="".join(thoughts) if thoughts else None,
            model=_text(data.get("model") or self.model),
            provider=self.provider,
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                cost_usd=_extract_cost(usage_map, data),
                raw=usage_map,
            ),
            finish_reason=(
                _text(data.get("stop_reason"))
                if data.get("stop_reason") is not None
                else None
            ),
        )


class GeminiClient:
    """Minimal Google Gemini generateContent client."""

    provider = "gemini"

    def __init__(
        self,
        base_url: str | None,
        api_key: str,
        model: str,
        timeout_seconds: float = 120,
    ) -> None:
        self.base_url = (base_url or DEFAULT_GEMINI_BASE_URL).rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._api_key = api_key
        if ":generateContent" in self.base_url:
            self._url = self.base_url
        else:
            model_name = self.model.removeprefix("models/")
            self._url = f"{self.base_url}/models/{model_name}:generateContent"

    def _redact(self, text: str) -> str:
        return _redact(text, self._api_key)

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolDefinition | Mapping[str, Any]] | None = None,
        *,
        max_tokens: int,
    ) -> LLMResponse:
        try:
            payload = self._build_payload(messages, tools, max_tokens)
        except Exception as exc:
            raise LLMClientError(self._redact(f"failed to build request: {exc}")) from None
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        try:
            data = _post_json(self._url, payload, headers, self.timeout_seconds)
        except Exception as exc:
            raise LLMClientError(self._redact(f"Gemini request failed: {exc}")) from None
        try:
            return self._parse_response(data)
        except LLMClientError as exc:
            raise LLMClientError(self._redact(str(exc))) from None
        except Exception as exc:
            raise LLMClientError(self._redact(f"Gemini response parse failed: {exc}")) from None

    def _build_payload(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolDefinition | Mapping[str, Any]] | None,
        max_tokens: int,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        last_tool_group = False
        for message in messages:
            role = message.get("role")
            if role == "system":
                system_parts.append(_text(message.get("content")))
                continue
            if role == "assistant":
                parts: list[dict[str, Any]] = []
                text = _text(message.get("content"))
                if text:
                    parts.append({"text": text})
                for raw_call in message.get("tool_calls") or []:
                    _, name, arguments = _tool_call_fields(raw_call)
                    parts.append(
                        {
                            "functionCall": {
                                "name": name,
                                "args": _parse_arguments(arguments),
                            }
                        }
                    )
                if not parts:
                    parts.append({"text": ""})
                contents.append({"role": "model", "parts": parts})
                last_tool_group = False
            elif role == "tool":
                block = {
                    "functionResponse": {
                        "name": _text(message.get("name")),
                        "response": {"result": _text(message.get("content"))},
                    }
                }
                if last_tool_group and contents and contents[-1]["role"] == "user":
                    contents[-1]["parts"].append(block)
                else:
                    contents.append({"role": "user", "parts": [block]})
                    last_tool_group = True
            else:
                contents.append(
                    {"role": "user", "parts": [{"text": _text(message.get("content"))}]}
                )
                last_tool_group = False

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"maxOutputTokens": max_tokens},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        declarations = []
        for tool in tools or []:
            name, description, schema = _tool_fields(tool)
            declarations.append({"name": name, "description": description, "parameters": schema})
        if declarations:
            payload["tools"] = [{"functionDeclarations": declarations}]
        return payload

    def _parse_response(self, data: Mapping[str, Any]) -> LLMResponse:
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise LLMClientError("Gemini response missing candidates")
        first = candidates[0]
        if not isinstance(first, Mapping):
            raise LLMClientError("Gemini response candidate is not an object")
        content_obj = first.get("content")
        parts = content_obj.get("parts") if isinstance(content_obj, Mapping) else None
        if parts is None:
            parts = []
        if not isinstance(parts, list):
            raise LLMClientError("Gemini response content parts is not a list")

        texts: list[str] = []
        thoughts: list[str] = []
        tool_calls: list[ToolCall] = []
        for part in parts:
            if not isinstance(part, Mapping):
                continue
            if "functionCall" in part:
                function_call = part.get("functionCall")
                if not isinstance(function_call, Mapping):
                    raise LLMClientError("Gemini functionCall part is not an object")
                name = function_call.get("name")
                if not name:
                    raise LLMClientError("Gemini functionCall missing name")
                args = function_call.get("args")
                if args is None:
                    args = {}
                if not isinstance(args, Mapping):
                    raise LLMClientError("Gemini functionCall args is not an object")
                tool_calls.append(
                    ToolCall(
                        id=_text(function_call.get("id") or f"call_{len(tool_calls)}"),
                        name=_text(name),
                        arguments=dict(args),
                    )
                )
            if isinstance(part.get("text"), str):
                if part.get("thought") is True:
                    thoughts.append(part["text"])
                else:
                    texts.append(part["text"])

        usage_raw = data.get("usageMetadata")
        usage_map: dict[str, Any] = dict(usage_raw) if isinstance(usage_raw, Mapping) else {}
        input_tokens = _as_int(_first_present(usage_map, ("promptTokenCount",)), 0)
        output_tokens = _as_int(_first_present(usage_map, ("candidatesTokenCount",)), 0)
        raw_total = _first_present(usage_map, ("totalTokenCount",))
        total_default = input_tokens + output_tokens
        total_tokens = _as_int(raw_total, total_default) if raw_total is not None else total_default
        return LLMResponse(
            content="".join(texts),
            tool_calls=tool_calls,
            reasoning_content="".join(thoughts) if thoughts else None,
            model=_text(data.get("modelVersion") or self.model),
            provider=self.provider,
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                cost_usd=_extract_cost(usage_map, data),
                raw=usage_map,
            ),
            finish_reason=(
                _text(first.get("finishReason"))
                if first.get("finishReason") is not None
                else None
            ),
        )


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _default_dotenv_path() -> Path:
    for candidate in (Path(".env"), Path(__file__).resolve().parents[1] / ".env"):
        if candidate.is_file():
            return candidate
    return Path(".env")


def create_llm_client(
    config: Any,
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | str | None = None,
) -> LLMClient:
    """Build a client from config and resolved environment variables.

    A dotenv file is consulted first and the environment layer overrides it.
    When ``env`` is explicitly given it replaces ``os.environ`` as that layer.
    """

    provider_raw = _config_get(config, "provider")
    if not provider_raw or not str(provider_raw).strip():
        raise LLMConfigError("provider is required in config")
    provider = str(provider_raw).strip().lower()

    model_raw = _config_get(config, "model")
    if not model_raw or not str(model_raw).strip():
        raise LLMConfigError("model is required in config")
    model = str(model_raw).strip()

    api_key_env = _config_get(config, "api_key_env")
    if not api_key_env or not str(api_key_env).strip():
        raise LLMConfigError("api_key_env is required in config")
    api_key_env = str(api_key_env).strip()

    timeout = _config_get(config, "timeout_seconds")
    if timeout is None:
        agent_config = _config_get(config, "agent")
        if agent_config is not None:
            timeout = _config_get(agent_config, "request_timeout_seconds")
    if timeout is None:
        timeout = 120
    try:
        timeout_seconds = float(timeout)
    except (TypeError, ValueError):
        timeout_seconds = 120.0
    if timeout_seconds <= 0:
        timeout_seconds = 120.0

    if dotenv_path is not None:
        dotenv_values = parse_dotenv(Path(dotenv_path))
    elif env is None:
        dotenv_values = parse_dotenv(_default_dotenv_path())
    else:
        dotenv_values = {}

    resolved: dict[str, str] = dict(dotenv_values)
    environment = os.environ if env is None else env
    for key, value in environment.items():
        if value is not None:
            resolved[str(key)] = str(value)

    api_key_raw = resolved.get(api_key_env)
    api_key = api_key_raw.strip() if isinstance(api_key_raw, str) else ""
    if not api_key:
        raise LLMConfigError(f"{api_key_env} is not set")

    if provider == "openai":
        base_url_env = _config_get(config, "base_url_env")
        if not base_url_env or not str(base_url_env).strip():
            raise LLMConfigError("base_url_env is required in config for provider openai")
        base_url_env = str(base_url_env).strip()
        base_url_raw = resolved.get(base_url_env)
        base_url = base_url_raw.strip() if isinstance(base_url_raw, str) else ""
        if not base_url:
            raise LLMConfigError(f"{base_url_env} is not set")
        return OpenAIClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
        )

    if provider == "anthropic":
        base_url = _resolve_optional_base_url(config, resolved)
        return AnthropicClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
        )

    if provider in ("google", "gemini"):
        base_url = _resolve_optional_base_url(config, resolved)
        return GeminiClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
        )

    raise LLMConfigError("unsupported provider: expected openai, anthropic, google or gemini")


def _resolve_optional_base_url(config: Any, resolved: Mapping[str, str]) -> str | None:
    base_url_env = _config_get(config, "base_url_env")
    if not base_url_env or not str(base_url_env).strip():
        return None
    raw = resolved.get(str(base_url_env).strip())
    value = raw.strip() if isinstance(raw, str) else ""
    return value or None
