"""Gemini adapter (google-genai SDK). The SDK client is injectable for tests."""
from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

import httpx
from google import genai
from google.genai import errors, types

from app.providers.base import (
    ChatMessage, LLMProvider, ProviderAuthError, ProviderError, ProviderRateLimitError,
    ProviderTransientError, ToolCall, ToolDef,
)


def map_error(exc: Exception) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", 0) or 0
        if code == 429:
            return ProviderRateLimitError(f"gemini rate limit/quota (HTTP 429)")
        if code in (401, 403):
            return ProviderAuthError(f"gemini auth/permission error (HTTP {code})")
        if code >= 500 or code == 408:
            return ProviderTransientError(f"gemini server error (HTTP {code})")
        return ProviderError(f"gemini request rejected (HTTP {code}); check LLM_MODEL and request format")
    if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException, httpx.TransportError, ConnectionError)):
        return ProviderTransientError(f"gemini network/timeout: {type(exc).__name__}")
    return ProviderError(f"gemini unexpected error: {type(exc).__name__}")


def _contents(messages: list[ChatMessage]) -> list[types.Content]:
    return [
        types.Content(role="user" if m.role == "user" else "model", parts=[types.Part(text=m.content)])
        for m in messages
    ]


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout_s: float = 30.0, temperature: float = 0.1,
                 client: Any = None) -> None:
        self.model = model
        self.temperature = temperature
        self._client = client or genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))

    def _config(self, system: str, max_tokens: int, **extra: Any) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=system, max_output_tokens=max_tokens, temperature=self.temperature, **extra)

    async def generate(self, system: str, messages: list[ChatMessage], max_tokens: int) -> str:
        try:
            resp = await self._client.aio.models.generate_content(
                model=self.model, contents=_contents(messages), config=self._config(system, max_tokens))
            text = resp.text
        except Exception as exc:
            raise map_error(exc) from exc
        if not text:
            raise ProviderError("gemini returned no text (blocked or empty response)")
        return text

    async def stream(self, system: str, messages: list[ChatMessage], max_tokens: int) -> AsyncIterator[str]:
        try:
            stream = await self._client.aio.models.generate_content_stream(
                model=self.model, contents=_contents(messages), config=self._config(system, max_tokens))
            async for chunk in stream:
                if chunk.text:
                    yield chunk.text
        except Exception as exc:
            raise map_error(exc) from exc

    async def select_tool(self, system: str, messages: list[ChatMessage], tools: list[ToolDef]) -> ToolCall | None:
        decls = [types.FunctionDeclaration(name=t.name, description=t.description,
                                           parameters_json_schema=t.parameters) for t in tools]
        cfg = self._config(
            system, 256,
            tools=[types.Tool(function_declarations=decls)],
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                mode="ANY", allowed_function_names=[t.name for t in tools])),
        )
        try:
            resp = await self._client.aio.models.generate_content(
                model=self.model, contents=_contents(messages), config=cfg)
            calls = resp.function_calls
        except Exception as exc:
            raise map_error(exc) from exc
        if not calls:
            return None
        return ToolCall(calls[0].name or "", dict(calls[0].args or {}))

    async def list_models(self) -> list[str]:
        try:
            pager = await self._client.aio.models.list()
            return sorted(
                (m.name or "").removeprefix("models/")
                async for m in pager
                if not m.supported_actions or "generateContent" in m.supported_actions
            )
        except Exception as exc:
            raise map_error(exc) from exc
