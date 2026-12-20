"""Groq adapter (OpenAI-compatible chat API). The SDK client is injectable for tests."""
from __future__ import annotations

import json
from typing import Any, AsyncIterator

import groq as groq_sdk
from groq import AsyncGroq

from app.providers.base import (
    ChatMessage, LLMProvider, ProviderAuthError, ProviderError, ProviderRateLimitError,
    ProviderTransientError, ToolCall, ToolDef,
)


def _retry_after(exc: Exception) -> float | None:
    try:
        return float(exc.response.headers.get("retry-after"))  # type: ignore[attr-defined]
    except Exception:
        return None


def map_error(exc: Exception) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, groq_sdk.RateLimitError):
        return ProviderRateLimitError("groq rate limit/quota (HTTP 429)", _retry_after(exc))
    if isinstance(exc, (groq_sdk.AuthenticationError, groq_sdk.PermissionDeniedError)):
        return ProviderAuthError("groq auth/permission error")
    if isinstance(exc, (groq_sdk.APITimeoutError, groq_sdk.APIConnectionError, groq_sdk.InternalServerError)):
        return ProviderTransientError(f"groq network/server error: {type(exc).__name__}")
    if isinstance(exc, groq_sdk.APIStatusError):
        code = getattr(exc, "status_code", 0) or 0
        if code >= 500 or code == 408:
            return ProviderTransientError(f"groq server error (HTTP {code})")
        return ProviderError(f"groq request rejected (HTTP {code}); check LLM_MODEL (it may be retired)")
    return ProviderError(f"groq unexpected error: {type(exc).__name__}")


def _messages(system: str, messages: list[ChatMessage]) -> list[dict[str, str]]:
    return [{"role": "system", "content": system}] + [{"role": m.role, "content": m.content} for m in messages]


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self, api_key: str, model: str, timeout_s: float = 30.0, temperature: float = 0.1,
                 client: Any = None) -> None:
        self.model = model
        self.temperature = temperature
        # max_retries=0: retries/backoff/fallback are handled centrally by FallbackProvider
        self._client = client or AsyncGroq(api_key=api_key, timeout=timeout_s, max_retries=0)

    async def generate(self, system: str, messages: list[ChatMessage], max_tokens: int) -> str:
        try:
            r = await self._client.chat.completions.create(
                model=self.model, messages=_messages(system, messages),
                max_completion_tokens=max_tokens, temperature=self.temperature)
            text = r.choices[0].message.content
        except Exception as exc:
            raise map_error(exc) from exc
        if not text:
            raise ProviderError("groq returned no text")
        return text

    async def stream(self, system: str, messages: list[ChatMessage], max_tokens: int) -> AsyncIterator[str]:
        try:
            events = await self._client.chat.completions.create(
                model=self.model, messages=_messages(system, messages),
                max_completion_tokens=max_tokens, temperature=self.temperature, stream=True)
            async for ev in events:
                if ev.choices and ev.choices[0].delta.content:
                    yield ev.choices[0].delta.content
        except Exception as exc:
            raise map_error(exc) from exc

    async def select_tool(self, system: str, messages: list[ChatMessage], tools: list[ToolDef]) -> ToolCall | None:
        try:
            r = await self._client.chat.completions.create(
                model=self.model, messages=_messages(system, messages),
                tools=[t.to_openai() for t in tools], tool_choice="required",
                max_completion_tokens=256, temperature=0.0)
            calls = r.choices[0].message.tool_calls
        except Exception as exc:
            raise map_error(exc) from exc
        if not calls:
            return None
        try:
            args = json.loads(calls[0].function.arguments or "{}")
        except json.JSONDecodeError:
            return None
        return ToolCall(calls[0].function.name, args if isinstance(args, dict) else {})

    async def list_models(self) -> list[str]:
        try:
            r = await self._client.models.list()
            return sorted(m.id for m in r.data)
        except Exception as exc:
            raise map_error(exc) from exc
