"""Provider-independent tool definitions and strict argument validation.

Every argument is a closed enum: model output can only SELECT a route, it can never inject
free text that reaches the user, the retrieval query or any executed code. Handlers are a fixed
mapping in the router, not looked up dynamically from model-supplied names.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from app.providers.base import ToolCall, ToolDef


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GreetingArgs(_Args):
    kind: Literal["hello", "thanks", "goodbye"]


class OutOfDomainArgs(_Args):
    category: Literal[
        "general_knowledge", "programming_or_tech", "entertainment_or_sports",
        "creative_writing", "personal_advice", "other",
    ]


class RailwayQuestionArgs(_Args):
    topic: Literal[
        "reservation", "refunds", "luggage", "passenger_rights", "amenities", "travel_rules", "other"
    ]


class UnsupportedArgs(_Args):
    reason: Literal["live_data", "outside_knowledge_base", "other"]


def _schema(model: type[BaseModel]) -> dict[str, Any]:
    s = model.model_json_schema()
    return {"type": "object", "properties": s["properties"], "required": s.get("required", [])}


TOOLS: dict[str, tuple[ToolDef, type[_Args]]] = {
    "handle_greeting": (
        ToolDef(
            "handle_greeting",
            "The ENTIRE message is only a greeting, thanks or goodbye (e.g. 'hi', 'good morning', "
            "'thank you', 'bye'). Not for messages that also contain a question.",
            _schema(GreetingArgs),
        ),
        GreetingArgs,
    ),
    "handle_out_of_domain": (
        ToolDef(
            "handle_out_of_domain",
            "The message is NOT about Indian Railways (e.g. programming, cricket, poems, general "
            "knowledge, machine learning).",
            _schema(OutOfDomainArgs),
        ),
        OutOfDomainArgs,
    ),
    "handle_railway_question": (
        ToolDef(
            "handle_railway_question",
            "A question about Indian Railway rules, policies or passenger information: reservation, "
            "tickets, Tatkal, RAC/waiting list, cancellation, refunds, TDR, luggage, amenities, "
            "accessibility, complaints/RailMadad, break of journey, the Railways Act. Also follow-up "
            "questions that continue an earlier railway topic. A later step checks whether the "
            "knowledge base has the answer, so choose this for any railway rule/policy question.",
            _schema(RailwayQuestionArgs),
        ),
        RailwayQuestionArgs,
    ),
    "handle_unsupported_railway_question": (
        ToolDef(
            "handle_unsupported_railway_question",
            "Railway-related but cannot be answered from rules/policy documents: live PNR status, "
            "live train running status, seat availability, or requests to book/cancel a ticket now.",
            _schema(UnsupportedArgs),
        ),
        UnsupportedArgs,
    ),
}

TOOL_DEFS: list[ToolDef] = [t for t, _ in TOOLS.values()]


class InvalidToolCall(ValueError):
    pass


def validate_tool_call(call: ToolCall | None) -> tuple[str, _Args]:
    """Return (tool_name, validated_args) or raise InvalidToolCall."""
    if call is None:
        raise InvalidToolCall("no tool selected")
    entry = TOOLS.get(call.name)
    if entry is None:
        raise InvalidToolCall(f"unknown tool {call.name[:40]!r}")
    try:
        return call.name, entry[1].model_validate(call.arguments or {})
    except ValidationError as exc:
        raise InvalidToolCall(f"invalid arguments for {call.name}: {exc.error_count()} error(s)") from exc
