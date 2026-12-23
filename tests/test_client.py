"""Tests for the provider-neutral LLM client layer (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from openai import OpenAI

from agent import client as client_module
from agent.client import (
    AnthropicClient,
    GeminiClient,
    LLMClientError,
    LLMConfigError,
    OpenAIClient,
    build_openai_payload,
    create_llm_client,
    parse_dotenv,
)
from agent.models import ToolCall, ToolDefinition

KEY = "fake-credential"
OPENAI_CONFIG = {
    "provider": "openai",
    "model": "cheap",
    "api_key_env": "OPENAI_API_KEY",
    "base_url_env": "OPENAI_BASE_URL",
}


def _sample_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "Use only retrieved records."},
        {"role": "user", "content": "What is known about target X?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "name": "get_target", "arguments": {"id": "ENSG1"}}
            ],
            "reasoning_content": "I should fetch the target.",
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "get_target",
            "content": '{"id": "ENSG1"}',
        },
    ]


def _sample_tools() -> list[ToolDefinition]:
    return [
        ToolDefinition(
            name="get_target",
            description="Fetch a target record.",
            input_schema={
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        )
    ]


def _install_openai_sdk(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> dict[str, Any]:
    factory_calls: dict[str, Any] = {}

    def create_client(api_key: str, base_url: str, timeout_seconds: float) -> OpenAI:
        factory_calls.update(
            api_key=api_key,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
        )
        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        )

    monkeypatch.setattr(client_module, "_create_openai_sdk_client", create_client)
    return factory_calls


def test_build_openai_payload_normalizes_quirky_messages() -> None:
    messages = _sample_messages() + [
        {
            "role": "assistant",
            "tool_calls": [{"id": "call_2", "name": "get_target", "arguments": {}}],
        }
    ]

    payload = build_openai_payload("cheap", messages, _sample_tools(), 321)

    assert payload["model"] == "cheap"
    assert payload["max_tokens"] == 321
    assert "tool_choice" not in payload
    assert "max_completion_tokens" not in payload

    assert payload["messages"][0] == {
        "role": "system",
        "content": "Use only retrieved records.",
    }
    assistant = payload["messages"][2]
    assert assistant["role"] == "assistant"
    assert assistant["content"] == ""
    assert assistant["reasoning_content"] == "I should fetch the target."
    assert assistant["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_target", "arguments": '{"id": "ENSG1"}'},
        }
    ]

    tool_message = payload["messages"][3]
    assert tool_message == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": '{"id": "ENSG1"}',
    }

    second_assistant = payload["messages"][4]
    assert second_assistant["content"] == ""
    assert "reasoning_content" not in second_assistant
    assert json.loads(second_assistant["tool_calls"][0]["function"]["arguments"]) == {}

    assert payload["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_target",
                "description": "Fetch a target record.",
                "parameters": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                },
            },
        }
    ]


def test_build_openai_payload_omits_tools_when_empty() -> None:
    payload = build_openai_payload("cheap", [{"role": "user", "content": "hi"}], [], 10)
    assert "tools" not in payload


def test_openai_client_request_and_response(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    fake_response = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "cheap",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Answer",
                    "reasoning_content": "Thought",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_target",
                                "arguments": '{"id": "ENSG1"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "cost_usd": 0.0012,
        },
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["payload"] = json.loads(request.content)
        return httpx2.Response(200, json=fake_response)

    factory_calls = _install_openai_sdk(monkeypatch, handler)
    client = OpenAIClient(
        base_url="https://router.test/v1/",
        api_key=KEY,
        model="cheap",
        timeout_seconds=7,
    )
    assert client.base_url == "https://router.test/v1/"
    assert client.model == "cheap"
    assert client.provider == "openai"

    response = client.complete(_sample_messages(), _sample_tools(), max_tokens=128)

    assert factory_calls["base_url"] == "https://router.test/v1"
    assert factory_calls["timeout_seconds"] == 7
    assert captured["url"] == "https://router.test/v1/chat/completions"
    assert captured["headers"]["authorization"] == f"Bearer {KEY}"
    assert captured["headers"]["user-agent"].startswith("OpenAI/Python")
    payload = captured["payload"]
    assert KEY not in json.dumps(payload)
    assert payload["max_tokens"] == 128
    assert "tool_choice" not in payload
    assert "max_completion_tokens" not in payload

    assert response.content == "Answer"
    assert response.reasoning_content == "Thought"
    assert response.model == "cheap"
    assert response.provider == "openai"
    assert response.finish_reason == "tool_calls"
    assert response.tool_calls == [
        ToolCall(id="call_1", name="get_target", arguments={"id": "ENSG1"})
    ]
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 5
    assert response.usage.total_tokens == 15
    assert response.usage.cost_usd == pytest.approx(0.0012)


def test_openai_client_accepts_full_endpoint_and_top_level_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["url"] = str(request.url)
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "cheap",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3},
                "cost_usd": 0.5,
            },
        )

    factory_calls = _install_openai_sdk(monkeypatch, handler)
    client = OpenAIClient(
        base_url="https://router.test/v1/chat/completions",
        api_key=KEY,
        model="cheap",
    )
    response = client.complete([{"role": "user", "content": "hi"}], None, max_tokens=9)

    assert factory_calls["base_url"] == "https://router.test/v1"
    assert captured["url"] == "https://router.test/v1/chat/completions"
    assert response.usage.total_tokens == 5
    assert response.usage.cost_usd == pytest.approx(0.5)
    assert response.tool_calls == []
    assert response.reasoning_content is None


def test_openai_client_reads_litellm_cost_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            headers={"x-litellm-response-cost": "0.00042"},
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "cheap",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            },
        )

    _install_openai_sdk(monkeypatch, handler)
    client = OpenAIClient("https://router.test/v1", KEY, "cheap")
    response = client.complete([{"role": "user", "content": "hi"}], None, max_tokens=8)

    assert response.usage.cost_usd == pytest.approx(0.00042)


def test_openai_client_redacts_key_on_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    class FailingRawResponse:
        def create(self, **kwargs: Any) -> Any:
            raise RuntimeError(f"HTTP 401: invalid credential {KEY}")

    class FailingCompletions:
        with_raw_response = FailingRawResponse()
    class FailingChat:
        completions = FailingCompletions()

    class FailingClient:
        chat = FailingChat()

    monkeypatch.setattr(
        client_module,
        "_create_openai_sdk_client",
        lambda api_key, base_url, timeout_seconds: FailingClient(),
    )
    client = OpenAIClient("https://router.test/v1", KEY, "cheap")

    with pytest.raises(LLMClientError) as exc_info:
        client.complete([{"role": "user", "content": "hi"}], None, max_tokens=8)

    assert KEY not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_openai_client_rejects_malformed_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    malformed = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "cheap",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "x",
                            "type": "function",
                            "function": {"name": "t", "arguments": "not-json"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=malformed)

    _install_openai_sdk(monkeypatch, handler)
    client = OpenAIClient("https://router.test/v1", KEY, "cheap")
    with pytest.raises(LLMClientError):
        client.complete([{"role": "user", "content": "hi"}], None, max_tokens=8)

    empty = {"id": "x", "object": "chat.completion", "created": 0, "model": "cheap", "choices": []}

    def empty_handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=empty)

    _install_openai_sdk(monkeypatch, empty_handler)
    with pytest.raises(LLMClientError):
        client.complete([{"role": "user", "content": "hi"}], None, max_tokens=8)


def test_create_llm_client_requires_openai_credentials() -> None:
    with pytest.raises(LLMConfigError) as exc_info:
        create_llm_client(
            OPENAI_CONFIG,
            env={"OPENAI_BASE_URL": "https://router.test/v1"},
        )
    assert "OPENAI_API_KEY" in str(exc_info.value)
    assert KEY not in str(exc_info.value)

    with pytest.raises(LLMConfigError) as exc_info:
        create_llm_client(OPENAI_CONFIG, env={"OPENAI_API_KEY": KEY})
    assert "OPENAI_BASE_URL" in str(exc_info.value)
    assert KEY not in str(exc_info.value)

    no_base_env_config = {
        "provider": "openai",
        "model": "cheap",
        "api_key_env": "OPENAI_API_KEY",
    }
    with pytest.raises(LLMConfigError):
        create_llm_client(no_base_env_config, env={"OPENAI_API_KEY": KEY})


def test_parse_dotenv_handles_comments_quotes_and_export(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "\n".join(
            [
                "# comment",
                "",
                'export OPENAI_API_KEY="from-dotenv"',
                "OPENAI_BASE_URL='https://dotenv.test/v1'",
                "PLAIN=value # trailing comment",
                "IGNORED_LINE",
                "EMPTY=",
            ]
        ),
        encoding="utf-8",
    )

    parsed = parse_dotenv(dotenv)

    assert parsed == {
        "OPENAI_API_KEY": "from-dotenv",
        "OPENAI_BASE_URL": "https://dotenv.test/v1",
        "PLAIN": "value",
        "EMPTY": "",
    }
    assert parse_dotenv(tmp_path / "missing.env") == {}


def test_create_llm_client_dotenv_with_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        'OPENAI_API_KEY="from-dotenv"\nOPENAI_BASE_URL=https://dotenv.test/v1\n',
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "cheap",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    factory_calls = _install_openai_sdk(monkeypatch, handler)
    client = create_llm_client(
        OPENAI_CONFIG,
        env={
            "OPENAI_API_KEY": KEY,
            "OPENAI_BASE_URL": "https://override.test/v1",
        },
        dotenv_path=dotenv,
    )

    assert isinstance(client, OpenAIClient)
    assert factory_calls["api_key"] == KEY
    assert factory_calls["base_url"] == "https://override.test/v1"
    client.complete([{"role": "user", "content": "hi"}], None, max_tokens=8)
    assert captured["url"] == "https://override.test/v1/chat/completions"
    assert captured["authorization"] == f"Bearer {KEY}"


def test_anthropic_and_gemini_clients_default_endpoints_and_wire_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def anthropic_post(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        captured.update(url=url, payload=payload, headers=headers)
        return {
            "content": [{"type": "text", "text": "claude answer"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 4},
        }

    monkeypatch.setattr(client_module, "_post_json", anthropic_post)
    anthropic = AnthropicClient(None, KEY, "claude-test")
    anthropic_response = anthropic.complete(
        _sample_messages(), _sample_tools(), max_tokens=64
    )

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == KEY
    assert captured["payload"]["system"] == "Use only retrieved records."
    assert captured["payload"]["max_tokens"] == 64
    assert captured["payload"]["messages"][1]["content"][0] == {
        "type": "tool_use",
        "id": "call_1",
        "name": "get_target",
        "input": {"id": "ENSG1"},
    }
    assert captured["payload"]["messages"][2]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "call_1",
        "content": '{"id": "ENSG1"}',
    }
    assert captured["payload"]["tools"][0]["input_schema"]["type"] == "object"
    assert anthropic_response.content == "claude answer"
    assert anthropic_response.usage.total_tokens == 7
    assert anthropic_response.provider == "anthropic"

    def gemini_post(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        captured.update(url=url, payload=payload, headers=headers)
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "gemini answer"},
                            {"functionCall": {"name": "get_target", "args": {"id": "X"}}},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 5},
        }

    monkeypatch.setattr(client_module, "_post_json", gemini_post)
    gemini = GeminiClient(None, KEY, "gemini-test")
    gemini_response = gemini.complete(_sample_messages(), _sample_tools(), max_tokens=64)

    assert captured["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    )
    assert captured["headers"]["x-goog-api-key"] == KEY
    assert captured["payload"]["systemInstruction"] == {
        "parts": [{"text": "Use only retrieved records."}]
    }
    assert captured["payload"]["generationConfig"] == {"maxOutputTokens": 64}
    assert captured["payload"]["contents"][1]["role"] == "model"
    assert captured["payload"]["contents"][2]["parts"][0]["functionResponse"] == {
        "name": "get_target",
        "response": {"result": '{"id": "ENSG1"}'},
    }
    assert captured["payload"]["tools"][0]["functionDeclarations"][0]["name"] == "get_target"
    assert gemini_response.content == "gemini answer"
    assert gemini_response.tool_calls == [
        ToolCall(id="call_0", name="get_target", arguments={"id": "X"})
    ]
    assert gemini_response.usage.total_tokens == 7
    assert gemini_response.provider == "gemini"

    created = create_llm_client(
        {"provider": "google", "model": "gemini-test", "api_key_env": "GEMINI_API_KEY"},
        env={"GEMINI_API_KEY": KEY},
    )
    assert isinstance(created, GeminiClient)
    assert created.base_url == "https://generativelanguage.googleapis.com/v1beta"
