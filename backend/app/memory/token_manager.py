"""Token estimation, history trimming and the input-budget plan.

Budget layout for ONE request (all numbers are estimates, kept conservative):

    MAX_CONTEXT_TOKENS (input)  =  system prompt
                                +  current question
                                +  conversation history   (<= 25% of the input budget)
                                +  retrieved context      (everything that is left)
    MAX_OUTPUT_TOKENS           is reserved separately and must fit, together with the input,
                                inside MODEL_CONTEXT_WINDOW (validated at startup).

Providers expose no local tokenizer, so we estimate ~3.5 characters per token for English
(real text is usually closer to 4, which leaves headroom).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from app.providers.base import ChatMessage

TRUNCATION_MARK = " …[truncated]"
REQUEST_OVERHEAD_TOKENS = 100  # role labels, delimiters, separators


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 3.5) if text else 0


def truncate_text(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max_chars - len(TRUNCATION_MARK)].rstrip() + TRUNCATION_MARK


def trim_history(
    messages: list[ChatMessage],
    max_messages: int,
    max_tokens: int,
    max_chars_per_message: int = 1200,
) -> list[ChatMessage]:
    """Most recent messages that fit, oldest dropped first.

    * keeps at most `max_messages` recent messages
    * truncates very long messages (old answers can be long)
    * drops a user message that was never answered (next message is also from the user)
    * never starts with an assistant message (some providers reject that)
    """
    if max_messages <= 0 or max_tokens <= 0:
        return []
    recent = [ChatMessage(m.role, truncate_text(m.content, max_chars_per_message)) for m in messages[-max_messages:]]
    cleaned: list[ChatMessage] = []
    for i, m in enumerate(recent):
        if m.role == "user" and i + 1 < len(recent) and recent[i + 1].role == "user":
            continue
        cleaned.append(m)
    while cleaned and (cleaned[0].role == "assistant" or sum(estimate_tokens(m.content) for m in cleaned) > max_tokens):
        cleaned.pop(0)
    return cleaned


@dataclass(frozen=True)
class BudgetPlan:
    history_tokens: int
    context_tokens: int
    output_tokens: int


def plan_budget(
    max_context_tokens: int,
    max_output_tokens: int,
    system_tokens: int,
    question_tokens: int,
    history_fraction: float = 0.25,
    min_context_tokens: int = 1500,
) -> BudgetPlan:
    """Split the INPUT budget. Retrieved context is guaranteed `min_context_tokens` before history
    gets anything beyond its cap, and the parts never sum to more than max_context_tokens."""
    available = max(max_context_tokens - system_tokens - question_tokens - REQUEST_OVERHEAD_TOKENS, 0)
    history = min(int(max_context_tokens * history_fraction), max(available - min_context_tokens, 0))
    return BudgetPlan(history_tokens=history, context_tokens=available - history, output_tokens=max_output_tokens)
