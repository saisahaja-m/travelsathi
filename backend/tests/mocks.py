"""Mock LLM provider so tests never need API keys or consume quota."""
from typing import AsyncIterator, Callable

from app.providers.base import ChatMessage, LLMProvider, ToolCall, ToolDef


class MockProvider(LLMProvider):
    name = "mock"

    def __init__(self, tool_call: ToolCall | None = None, error: Exception | None = None,
                 chooser: Callable[[list[ChatMessage]], ToolCall | None] | None = None,
                 delay: float = 0.0) -> None:
        self.tool_call, self.error, self.chooser, self.delay = tool_call, error, chooser, delay
        self.calls = 0
        self.last_messages: list[ChatMessage] = []
        self.last_system = ""

    async def select_tool(self, system, messages, tools: list[ToolDef]):
        import asyncio
        self.calls += 1
        self.last_messages, self.last_system = messages, system
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.chooser(messages) if self.chooser else self.tool_call

    async def generate(self, system, messages, max_tokens):  # pragma: no cover
        return "mock"

    def stream(self, system, messages, max_tokens) -> AsyncIterator[str]:  # pragma: no cover
        raise NotImplementedError
