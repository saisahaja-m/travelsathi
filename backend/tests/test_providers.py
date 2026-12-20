"""Provider adapters tested against REAL SDK types (responses/errors are built from the SDKs' own
pydantic models), with injected fake clients so no network or API key is needed."""
import asyncio
import json

import groq as groq_sdk
import httpx
import pytest
from google.genai import errors as gerrors
from google.genai import types as gtypes
from groq.types.chat import ChatCompletion, ChatCompletionChunk

from app.agents.tools import TOOL_DEFS
from app.config import Settings
from app.providers.base import (
    AllProvidersFailedError, ChatMessage, LLMConfigError, LLMProvider, ProviderAuthError, ProviderError,
    ProviderRateLimitError, ProviderStreamInterrupted, ProviderTransientError, ToolCall,
)
from app.providers.factory import build_llm
from app.providers.fallback import FallbackProvider
from app.providers.gemini import GeminiProvider, map_error as gmap
from app.providers.groq import GroqProvider, map_error as qmap

run = asyncio.run
MSGS = [ChatMessage("user", "hi"), ChatMessage("assistant", "hello"), ChatMessage("user", "refund?")]


# ============================================================ Gemini
def _gresp(parts):
    return gtypes.GenerateContentResponse.model_validate({"candidates": [{"content": {"role": "model", "parts": parts}}]})


class FakeGeminiModels:
    def __init__(self, resp=None, chunks=None, exc=None):
        self.resp, self.chunks, self.exc, self.kwargs = resp, chunks or [], exc, None

    async def generate_content(self, **kw):
        self.kwargs = kw
        if self.exc:
            raise self.exc
        return self.resp

    async def generate_content_stream(self, **kw):
        self.kwargs = kw
        if self.exc:
            raise self.exc

        async def gen():
            for c in self.chunks:
                yield c
        return gen()


class FakeGeminiClient:
    def __init__(self, models):
        self.aio = type("Aio", (), {"models": models})()


def gemini(models):
    return GeminiProvider("k", "test-model", client=FakeGeminiClient(models))


def test_gemini_generate_builds_request_and_parses_text():
    m = FakeGeminiModels(resp=_gresp([{"text": "Answer."}]))
    out = run(gemini(m).generate("SYS", MSGS, 77))
    assert out == "Answer."
    assert m.kwargs["model"] == "test-model"
    assert [c.role for c in m.kwargs["contents"]] == ["user", "model", "user"]  # assistant -> model
    cfg = m.kwargs["config"]
    assert cfg.system_instruction == "SYS" and cfg.max_output_tokens == 77 and cfg.temperature == 0.1


def test_gemini_empty_response_is_an_error():
    with pytest.raises(ProviderError):
        run(gemini(FakeGeminiModels(resp=_gresp([]))).generate("s", MSGS, 10))


def test_gemini_stream_yields_text_chunks_in_order():
    chunks = [_gresp([{"text": "Hel"}]), _gresp([{"text": ""}]), _gresp([{"text": "lo"}])]

    async def collect():
        return [t async for t in gemini(FakeGeminiModels(chunks=chunks)).stream("s", MSGS, 10)]
    assert run(collect()) == ["Hel", "lo"]


def test_gemini_tool_selection_forces_closed_tool_set():
    m = FakeGeminiModels(resp=_gresp([{"function_call": {"name": "handle_railway_question", "args": {"topic": "refunds"}}}]))
    call = run(gemini(m).select_tool("s", MSGS, TOOL_DEFS))
    assert call == ToolCall("handle_railway_question", {"topic": "refunds"})
    fc = m.kwargs["config"].tool_config.function_calling_config
    assert fc.mode == gtypes.FunctionCallingConfigMode.ANY
    assert set(fc.allowed_function_names) == {t.name for t in TOOL_DEFS}
    assert len(m.kwargs["config"].tools[0].function_declarations) == 4


def test_gemini_no_function_call_returns_none():
    assert run(gemini(FakeGeminiModels(resp=_gresp([{"text": "free text"}]))).select_tool("s", MSGS, TOOL_DEFS)) is None


@pytest.mark.parametrize("exc,expected", [
    (gerrors.ClientError(429, {"error": {"message": "quota"}}), ProviderRateLimitError),
    (gerrors.ClientError(403, {"error": {"message": "denied"}}), ProviderAuthError),
    (gerrors.ClientError(401, {"error": {"message": "bad key"}}), ProviderAuthError),
    (gerrors.ServerError(503, {"error": {"message": "overloaded"}}), ProviderTransientError),
    (gerrors.ClientError(404, {"error": {"message": "model not found"}}), ProviderError),
    (httpx.ConnectTimeout("t"), ProviderTransientError),
    (asyncio.TimeoutError(), ProviderTransientError),
    (ValueError("weird"), ProviderError),
])
def test_gemini_error_mapping(exc, expected):
    mapped = gmap(exc)
    assert type(mapped) is expected
    with pytest.raises(expected):
        run(gemini(FakeGeminiModels(exc=exc)).generate("s", MSGS, 10))


# ============================================================ Groq
def _completion(content=None, tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": msg}]})


def _chunk(text):
    return ChatCompletionChunk.model_validate({
        "id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": {"content": text}}]})


class FakeGroq:
    def __init__(self, resp=None, chunks=None, exc=None):
        self.resp, self.chunks, self.exc, self.kwargs = resp, chunks or [], exc, None
        self.chat = type("C", (), {"completions": self})()

    async def create(self, **kw):
        self.kwargs = kw
        if self.exc:
            raise self.exc
        if kw.get("stream"):
            async def gen():
                for c in self.chunks:
                    yield c
            return gen()
        return self.resp


def groqp(fake):
    return GroqProvider("k", "test-model", client=fake)


def test_groq_generate_request_shape():
    f = FakeGroq(resp=_completion("Answer."))
    assert run(groqp(f).generate("SYS", MSGS, 55)) == "Answer."
    assert f.kwargs["messages"][0] == {"role": "system", "content": "SYS"}
    assert [m["role"] for m in f.kwargs["messages"]] == ["system", "user", "assistant", "user"]
    assert f.kwargs["max_completion_tokens"] == 55 and f.kwargs["model"] == "test-model"


def test_groq_stream_chunks():
    async def collect():
        return [t async for t in groqp(FakeGroq(chunks=[_chunk("A"), _chunk(None), _chunk("B")])).stream("s", MSGS, 10)]
    assert run(collect()) == ["A", "B"]


def test_groq_tool_selection_required_and_arguments_parsed():
    tc = [{"id": "1", "type": "function", "function": {"name": "handle_greeting", "arguments": json.dumps({"kind": "hello"})}}]
    f = FakeGroq(resp=_completion(None, tc))
    assert run(groqp(f).select_tool("s", MSGS, TOOL_DEFS)) == ToolCall("handle_greeting", {"kind": "hello"})
    assert f.kwargs["tool_choice"] == "required" and len(f.kwargs["tools"]) == 4


def test_groq_malformed_tool_arguments_return_none():
    tc = [{"id": "1", "type": "function", "function": {"name": "handle_greeting", "arguments": "{not json"}}]
    assert run(groqp(FakeGroq(resp=_completion(None, tc))).select_tool("s", MSGS, TOOL_DEFS)) is None


def _http(status, headers=None):
    return httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com/x"), headers=headers or {})


@pytest.mark.parametrize("exc,expected", [
    (groq_sdk.RateLimitError("rl", response=_http(429, {"retry-after": "3"}), body=None), ProviderRateLimitError),
    (groq_sdk.AuthenticationError("a", response=_http(401), body=None), ProviderAuthError),
    (groq_sdk.InternalServerError("s", response=_http(500), body=None), ProviderTransientError),
    (groq_sdk.APITimeoutError(request=httpx.Request("POST", "https://x")), ProviderTransientError),
    (groq_sdk.APIConnectionError(request=httpx.Request("POST", "https://x")), ProviderTransientError),
    (groq_sdk.NotFoundError("model gone", response=_http(404), body=None), ProviderError),
])
def test_groq_error_mapping(exc, expected):
    with pytest.raises(expected) as ei:
        run(groqp(FakeGroq(exc=exc)).generate("s", MSGS, 10))
    assert type(ei.value) is expected


def test_groq_rate_limit_carries_retry_after():
    e = groq_sdk.RateLimitError("rl", response=_http(429, {"retry-after": "3"}), body=None)
    assert qmap(e).retry_after == 3.0


# ============================================================ fallback / retry
class Scripted(LLMProvider):
    def __init__(self, name, script):
        self.name, self.model, self.script, self.calls = name, name + "-model", list(script), 0

    def _next(self):
        self.calls += 1
        item = self.script.pop(0) if self.script else "ok"
        if isinstance(item, Exception):
            raise item
        return item

    async def generate(self, system, messages, max_tokens):
        return self._next()

    async def select_tool(self, system, messages, tools):
        return ToolCall(self._next(), {})

    async def stream(self, system, messages, max_tokens):
        for item in self.script.pop(0) if self.script else ["ok"]:
            if isinstance(item, Exception):
                raise item
            yield item
        self.calls += 1


class Sleeps:
    def __init__(self):
        self.delays = []

    async def __call__(self, d):
        self.delays.append(d)


def fb(providers, **kw):
    s = Sleeps()
    return FallbackProvider(providers, sleep=s, jitter=lambda: 1.0, **kw), s


def test_transient_errors_retried_with_exponential_backoff_then_succeed():
    p = Scripted("gemini", [ProviderTransientError("x"), ProviderTransientError("x"), "done"])
    f, s = fb([p], max_retries=2)
    assert run(f.generate("s", MSGS, 5)) == "done" and p.calls == 3
    assert s.delays == [0.5, 1.0]  # base * 2**attempt, jitter pinned to 1.0


def test_retries_are_bounded_then_fallback_provider_used():
    a = Scripted("gemini", [ProviderTransientError("x")] * 10)
    b = Scripted("groq", ["from-groq"])
    f, s = fb([a, b], max_retries=2)
    assert run(f.generate("s", MSGS, 5)) == "from-groq"
    assert a.calls == 3 and f.last_used == "groq"  # 1 try + 2 retries, then switch


def test_rate_limit_fails_over_immediately_without_waiting():
    a = Scripted("gemini", [ProviderRateLimitError("429")])
    b = Scripted("groq", ["ok-b"])
    f, s = fb([a, b])
    assert run(f.generate("s", MSGS, 5)) == "ok-b" and a.calls == 1 and s.delays == []


def test_rate_limit_without_fallback_waits_once_then_gives_up():
    a = Scripted("gemini", [ProviderRateLimitError("429", retry_after=1.0), ProviderRateLimitError("429")])
    f, s = fb([a])
    with pytest.raises(AllProvidersFailedError):
        run(f.generate("s", MSGS, 5))
    assert a.calls == 2 and s.delays == [1.0]


def test_long_retry_after_is_not_waited_for():
    a = Scripted("gemini", [ProviderRateLimitError("429", retry_after=300)])
    f, s = fb([a])
    with pytest.raises(AllProvidersFailedError):
        run(f.generate("s", MSGS, 5))
    assert a.calls == 1 and s.delays == []


def test_auth_error_never_retried_and_moves_on():
    a = Scripted("gemini", [ProviderAuthError("bad key")])
    b = Scripted("groq", ["ok"])
    f, s = fb([a, b])
    assert run(f.generate("s", MSGS, 5)) == "ok" and a.calls == 1 and s.delays == []


def test_all_providers_failing_raises_with_causes():
    f, _ = fb([Scripted("gemini", [ProviderError("a")]), Scripted("groq", [ProviderTransientError("b")] * 5)], max_retries=1)
    with pytest.raises(AllProvidersFailedError) as ei:
        run(f.generate("s", MSGS, 5))
    assert [n for n, _ in ei.value.causes] == ["gemini", "groq"]


def test_tool_selection_also_goes_through_fallback():
    f, _ = fb([Scripted("gemini", [ProviderRateLimitError("x")]), Scripted("groq", ["handle_greeting"])])
    assert run(f.select_tool("s", MSGS, TOOL_DEFS)).name == "handle_greeting"


def test_stream_fails_over_before_first_token():
    a = Scripted("gemini", [[ProviderRateLimitError("x")]])
    b = Scripted("groq", [["A", "B"]])
    f, _ = fb([a, b])

    async def collect():
        return [t async for t in f.stream("s", MSGS, 5)]
    assert run(collect()) == ["A", "B"] and f.last_used == "groq"


def test_stream_failure_after_first_token_is_not_silently_switched():
    a = Scripted("gemini", [["Partial ", ProviderTransientError("cut")]])
    b = Scripted("groq", [["SHOULD NOT APPEAR"]])
    f, _ = fb([a, b])
    got = []

    async def collect():
        async for t in f.stream("s", MSGS, 5):
            got.append(t)
    with pytest.raises(ProviderStreamInterrupted):
        run(collect())
    assert got == ["Partial "] and b.calls == 0


# ============================================================ factory
def S(**kw):
    return Settings(_env_file=None, **kw)


def test_no_default_model_is_an_explicit_error():
    with pytest.raises(LLMConfigError, match="LLM_MODEL"):
        build_llm(S(gemini_api_key="k"))


def test_missing_primary_key_is_an_error():
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        build_llm(S(llm_model="m"))


def test_fallback_added_only_when_other_key_and_model_present():
    only = build_llm(S(gemini_api_key="k", llm_model="m"))
    assert [p.name for p in only.providers] == ["gemini"]
    no_model = build_llm(S(gemini_api_key="k", groq_api_key="g", llm_model="m"))
    assert [p.name for p in no_model.providers] == ["gemini"]
    both = build_llm(S(gemini_api_key="k", groq_api_key="g", llm_model="m", llm_fallback_model="m2"))
    assert [(p.name, p.model) for p in both.providers] == [("gemini", "m"), ("groq", "m2")]
    flipped = build_llm(S(llm_provider="groq", gemini_api_key="k", groq_api_key="g", llm_model="m", llm_fallback_model="m2"))
    assert [p.name for p in flipped.providers] == ["groq", "gemini"]
