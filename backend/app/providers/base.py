"""Provider-independent LLM interface and tool-calling types.

Concrete Gemini/Groq implementations arrive in Phase 6; the router (Phase 4) depends only on
this interface, so it can be tested with a mock and swapped between providers via config.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal


class ProviderError(Exception):
    """Any provider failure (network, auth, bad response)."""


class ProviderRateLimitError(ProviderError):
    """Quota/rate limit hit; callers may retry later or fall back to another provider."""


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class ToolDef:
    """A tool the model may select. `parameters` is a JSON Schema object."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})

    def to_openai(self) -> dict[str, Any]:  # Groq (OpenAI-compatible) format
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }

    def to_gemini(self) -> dict[str, Any]:  # Gemini function_declarations entry
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


class LLMProvider(ABC):
    name: str

    @abstractmethod
    async def generate(self, system: str, messages: list[ChatMessage], max_tokens: int) -> str: ...

    @abstractmethod
    def stream(self, system: str, messages: list[ChatMessage], max_tokens: int) -> AsyncIterator[str]: ...

    @abstractmethod
    async def select_tool(
        self, system: str, messages: list[ChatMessage], tools: list[ToolDef]
    ) -> ToolCall | None:
        """Force the model to choose one of `tools`. Return None if it chose none/invalid."""
