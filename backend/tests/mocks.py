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


class ScriptedLLM(LLMProvider):
    """Separate scripts for generate() (rewriter), stream() (answers) and select_tool() (router)."""
    name, model = "scripted", "scripted-model"

    def __init__(self, generate_text="", stream_tokens=None, tool_call=None, gen_exc=None, stream_exc=None,
                 stream_cut_after=None):
        self.generate_text, self.stream_tokens, self.tool_call = generate_text, stream_tokens, tool_call
        self.gen_exc, self.stream_exc, self.stream_cut_after = gen_exc, stream_exc, stream_cut_after
        self.generate_calls, self.stream_calls, self.tool_calls = [], [], []

    async def generate(self, system, messages, max_tokens):
        self.generate_calls.append((system, messages))
        if self.gen_exc:
            raise self.gen_exc
        return self.generate_text

    async def stream(self, system, messages, max_tokens):
        self.stream_calls.append((system, messages))
        if self.stream_exc:
            raise self.stream_exc
        for i, t in enumerate(self.stream_tokens or ["Answer [S1]."]):
            if self.stream_cut_after is not None and i == self.stream_cut_after:
                from app.providers.base import ProviderStreamInterrupted
                raise ProviderStreamInterrupted("cut")
            yield t

    async def select_tool(self, system, messages, tools):
        self.tool_calls.append(messages)
        return self.tool_call
