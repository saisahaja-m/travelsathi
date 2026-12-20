"""Retry with exponential backoff + ordered provider fallback.

Policy (all bounded, no infinite loops):
  * Transient errors (5xx, timeouts, connection): up to `max_retries` retries with exponential
    backoff + jitter, then move to the next provider.
  * Rate limit / quota (429): if another provider is configured, fail over immediately. If not,
    wait once (Retry-After, capped) and retry once.
  * Auth / bad request (wrong key, retired model): never retried; move to the next provider.
  * Streams: failover is only possible BEFORE the first token. After output has started, a
    failure raises ProviderStreamInterrupted (switching providers mid-sentence would corrupt
    the answer), and the caller reports the interruption.
Only the providers explicitly configured are ever used.
"""
from __future__ import annotations

import asyncio
import logging
import random
from typing import AsyncIterator, Awaitable, Callable, TypeVar

from app.providers.base import (
    AllProvidersFailedError, ChatMessage, LLMProvider, ProviderError, ProviderRateLimitError,
    ProviderStreamInterrupted, ProviderTransientError, ToolCall, ToolDef,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")


class FallbackProvider(LLMProvider):
    name = "fallback"

    def __init__(
        self,
        providers: list[LLMProvider],
        max_retries: int = 2,
        base_delay: float = 0.5,
        max_delay: float = 4.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        if not providers:
            raise ValueError("at least one provider is required")
        self.providers = providers
        self.max_retries, self.base_delay, self.max_delay = max_retries, base_delay, max_delay
        self._sleep, self._jitter = sleep, jitter
        self.last_used: str | None = None

    @property
    def model(self) -> str:  # type: ignore[override]
        return self.providers[0].model

    def _retry_delay(self, exc: ProviderError, attempt: int, has_next: bool) -> float | None:
        """Seconds to wait before retrying the SAME provider, or None to give up on it."""
        if isinstance(exc, ProviderTransientError) and attempt < self.max_retries:
            return min(self.max_delay, self.base_delay * 2**attempt) * (0.5 + self._jitter() / 2)
        if isinstance(exc, ProviderRateLimitError) and not has_next and attempt < 1:
            if exc.retry_after is None or exc.retry_after <= self.max_delay:
                return exc.retry_after or self.base_delay
        return None

    async def _call(self, fn: Callable[[LLMProvider], Awaitable[T]]) -> T:
        causes: list[tuple[str, Exception]] = []
        for i, p in enumerate(self.providers):
            attempt = 0
            while True:
                try:
                    result = await fn(p)
                    self.last_used = p.name
                    return result
                except ProviderError as exc:
                    delay = self._retry_delay(exc, attempt, i < len(self.providers) - 1)
                    logger.warning("LLM provider %s failed (%s); %s", p.name, type(exc).__name__,
                                   f"retrying in {delay:.1f}s" if delay is not None else "giving up on it")
                    if delay is None:
                        causes.append((p.name, exc))
                        break
                    await self._sleep(delay)
                    attempt += 1
        raise AllProvidersFailedError(causes)

    async def generate(self, system: str, messages: list[ChatMessage], max_tokens: int) -> str:
        return await self._call(lambda p: p.generate(system, messages, max_tokens))

    async def select_tool(self, system: str, messages: list[ChatMessage], tools: list[ToolDef]) -> ToolCall | None:
        return await self._call(lambda p: p.select_tool(system, messages, tools))

    async def stream(self, system: str, messages: list[ChatMessage], max_tokens: int) -> AsyncIterator[str]:
        causes: list[tuple[str, Exception]] = []
        for i, p in enumerate(self.providers):
            attempt = 0
            while True:
                emitted = False
                try:
                    async for token in p.stream(system, messages, max_tokens):
                        emitted = True
                        yield token
                    self.last_used = p.name
                    return
                except ProviderError as exc:
                    if emitted:
                        raise ProviderStreamInterrupted(f"{p.name} stream failed after output started") from exc
                    delay = self._retry_delay(exc, attempt, i < len(self.providers) - 1)
                    logger.warning("LLM stream on %s failed before first token (%s)", p.name, type(exc).__name__)
                    if delay is None:
                        causes.append((p.name, exc))
                        break
                    await self._sleep(delay)
                    attempt += 1
        raise AllProvidersFailedError(causes)
