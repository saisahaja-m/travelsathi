import json

import pytest
from fastapi.testclient import TestClient

from app.api.sse import format_sse
from app.auth import AuthUser
from app.config import Settings
from app.core.exceptions import AuthenticationError
from app.main import create_app
from app.providers.base import ProviderTransientError, ToolCall
from app.services.container import ServiceUnavailableError, assemble
from tests.mocks import ScriptedLLM
from tests.test_chat_service import U1, U2, make_retriever


class FakeVerifier:
    users = {"tok-1": U1, "tok-2": U2}

    async def verify(self, token):
        if token not in self.users:
            raise AuthenticationError("Invalid token.")
        return AuthUser(self.users[token], token)


def make_client(llm=None, **kw):
    llm = llm or ScriptedLLM(tool_call=ToolCall("handle_railway_question", {"topic": "refunds"}),
                             stream_tokens=["A flat charge ", "applies [S1]."])
    settings = Settings(_env_file=None, environment="test")
    svc = assemble(settings, make_retriever(), llm)
    app = create_app(settings, services=svc, verifier=FakeVerifier())
    return TestClient(app), llm


H1, H2 = {"Authorization": "Bearer tok-1"}, {"Authorization": "Bearer tok-2"}


def parse_sse(text):
    out = []
    for block in text.strip().split("\n\n"):
        if block.startswith(":"):
            continue
        lines = dict(l.split(": ", 1) for l in block.split("\n"))
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def chat(c, msg, headers=H1, cid=None):
    body = {"message": msg, **({"conversation_id": cid} if cid else {})}
    return c.post("/api/chat/stream", json=body, headers=headers)


# ---------------------------------------------------------------- framing
def test_format_sse_is_single_event_with_one_line_json():
    s = format_sse({"type": "token", "text": "line1\nline2 \"q\" हिंदी"})
    assert s.startswith("event: token\ndata: ") and s.endswith("\n\n") and s.count("\n") == 3
    assert json.loads(s.split("data: ", 1)[1])["text"] == "line1\nline2 \"q\" हिंदी"


# ---------------------------------------------------------------- streaming happy path
def test_stream_response_headers_and_event_order():
    c, _ = make_client()
    r = chat(c, "What is the cancellation charge for a confirmed ticket?")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"].startswith("no-cache") and r.headers["x-accel-buffering"] == "no"
    ev = parse_sse(r.text)
    types = [t for t, _ in ev]
    assert types[0] == "start" and types[-1] == "done" and types[-2] == "sources"
    assert set(types[1:-2]) == {"token"} and "".join(d["text"] for t, d in ev if t == "token") == "A flat charge applies [S1]."
    assert ev[-1][1]["status"] == "completed" and ev[-2][1]["sources"][0]["doc_id"] in ("d-refund", "d-lug")
    assert "x-request-id" in r.headers


def test_conversation_is_created_listed_and_messages_persisted_after_stream():
    c, _ = make_client()
    cid = parse_sse(chat(c, "What is the cancellation charge for a confirmed ticket?").text)[0][1]["conversation_id"]
    assert [x["id"] for x in c.get("/api/conversations", headers=H1).json()] == [cid]
    msgs = c.get(f"/api/conversations/{cid}/messages", headers=H1).json()
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["metadata"]["sources"]
    # follow-up in the same conversation
    r = chat(c, "And what about just before departure?", cid=cid)
    assert parse_sse(r.text)[-1][1]["status"] in ("completed", "abstained")
    assert len(c.get(f"/api/conversations/{cid}/messages", headers=H1).json()) == 4


# ---------------------------------------------------------------- auth
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Basic abc"}, {"Authorization": "Bearer"},
                                     {"Authorization": "Bearer wrong"}])
def test_every_protected_route_rejects_missing_or_bad_credentials(headers):
    c, llm = make_client()
    cid = "11111111-1111-4111-8111-111111111111"
    calls = [c.get("/api/conversations", headers=headers), c.post("/api/conversations", json={}, headers=headers),
             c.get(f"/api/conversations/{cid}", headers=headers), c.delete(f"/api/conversations/{cid}", headers=headers),
             c.get(f"/api/conversations/{cid}/messages", headers=headers),
             c.post("/api/chat/stream", json={"message": "hi"}, headers=headers)]
    assert [r.status_code for r in calls] == [401] * 6
    assert all(r.json()["error"]["code"] == "unauthenticated" for r in calls)
    assert llm.stream_calls == [] and llm.tool_calls == []


def test_default_verifier_fails_closed():
    settings = Settings(_env_file=None, environment="test")
    c = TestClient(create_app(settings, services=assemble(settings, make_retriever(), ScriptedLLM())))
    assert c.get("/api/conversations", headers=H1).status_code == 401
    assert c.get("/health").status_code == 200  # health stays public


def test_client_supplied_user_id_is_rejected_not_trusted():
    c, _ = make_client()
    r = c.post("/api/chat/stream", json={"message": "hi", "user_id": U2}, headers=H1)
    assert r.status_code == 422
    assert c.post("/api/conversations", json={"user_id": U2}, headers=H1).status_code == 422


# ---------------------------------------------------------------- isolation over HTTP
def test_users_cannot_read_stream_into_or_delete_each_others_conversations():
    c, llm = make_client()
    cid = parse_sse(chat(c, "What is the cancellation charge for a confirmed ticket?").text)[0][1]["conversation_id"]
    streams_before = len(llm.stream_calls)
    for r in [c.get(f"/api/conversations/{cid}", headers=H2), c.get(f"/api/conversations/{cid}/messages", headers=H2),
              c.delete(f"/api/conversations/{cid}", headers=H2), chat(c, "intrude", H2, cid)]:
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert c.get("/api/conversations", headers=H2).json() == []
    assert len(llm.stream_calls) == streams_before  # intruder never reached the LLM
    assert c.delete(f"/api/conversations/{cid}", headers=H1).status_code == 204
    assert c.get(f"/api/conversations/{cid}", headers=H1).status_code == 404


def test_unknown_or_malformed_conversation_id_is_404_not_a_200_stream():
    c, _ = make_client()
    for cid in ["22222222-2222-4222-8222-999999999999", "not-a-uuid", "x&user_id=neq.1"]:
        assert chat(c, "hello", cid=cid).status_code == 404


# ---------------------------------------------------------------- validation
def test_input_validation():
    c, _ = make_client()
    assert chat(c, "").status_code == 422
    assert chat(c, "x" * 4001).status_code == 422
    assert c.post("/api/chat/stream", json={}, headers=H1).status_code == 422
    r = c.post("/api/chat/stream", content="not json", headers={**H1, "Content-Type": "application/json"})
    assert r.status_code == 422 and "error" in r.json()


def test_whitespace_only_message_is_rejected_event_and_not_stored():
    c, _ = make_client()
    ev = parse_sse(chat(c, "   ").text)
    assert ev[-1][1]["status"] == "rejected"
    cid = ev[0][1]["conversation_id"]
    assert c.get(f"/api/conversations/{cid}/messages", headers=H1).json() == []


# ---------------------------------------------------------------- failures inside the stream
def test_provider_outage_is_a_terminal_error_event_and_nothing_is_saved():
    from app.providers.fallback import FallbackProvider
    import asyncio

    class Down(ScriptedLLM):
        async def stream(self, *a):
            raise ProviderTransientError("down")
            yield ""
    inner = Down(tool_call=ToolCall("handle_railway_question", {"topic": "refunds"}))
    c, _ = make_client(FallbackProvider([inner], max_retries=0, sleep=lambda d: asyncio.sleep(0)))
    ev = parse_sse(chat(c, "What is the cancellation charge for a confirmed ticket?").text)
    assert ev[-1][0] == "error" and ev[-1][1]["code"] == "provider_unavailable" and "done" not in [t for t, _ in ev]
    cid = ev[0][1]["conversation_id"]
    assert [m["role"] for m in c.get(f"/api/conversations/{cid}/messages", headers=H1).json()] == ["user"]


def test_interrupted_stream_ends_with_error_event_and_no_assistant_message():
    c, _ = make_client(ScriptedLLM(tool_call=ToolCall("handle_railway_question", {"topic": "refunds"}),
                                   stream_tokens=["Partial ", "answer"], stream_cut_after=1))
    ev = parse_sse(chat(c, "What is the cancellation charge for a confirmed ticket?").text)
    assert [t for t, _ in ev] == ["start", "token", "error"] and ev[-1][1]["code"] == "stream_interrupted"
    cid = ev[0][1]["conversation_id"]
    assert [m["role"] for m in c.get(f"/api/conversations/{cid}/messages", headers=H1).json()] == ["user"]


def test_unexpected_exception_mid_stream_does_not_leak_internals():
    class Boom(ScriptedLLM):
        async def stream(self, *a):
            yield "ok "
            raise RuntimeError("secret internal path /srv/x password=hunter2")
    c, _ = make_client(Boom(tool_call=ToolCall("handle_railway_question", {"topic": "refunds"})))
    r = chat(c, "What is the cancellation charge for a confirmed ticket?")
    ev = parse_sse(r.text)
    assert ev[-1] == ("error", {"code": "internal_error", "message": "Something went wrong. Please try again."})
    assert "hunter2" not in r.text and "/srv/x" not in r.text


def test_failure_inside_retrieval_becomes_generic_error_event():
    c, _ = make_client()
    c.app.state.services.retriever.retrieve = None  # breaks after `start` was already sent
    c2 = TestClient(c.app, raise_server_exceptions=False)
    ev = parse_sse(chat(c2, "What is the cancellation charge for a confirmed ticket?").text)
    assert ev[-1][0] == "error" and ev[-1][1]["code"] in ("internal_error",)


# ---------------------------------------------------------------- service availability
def test_missing_index_gives_503_with_actionable_message(tmp_path):
    settings = Settings(_env_file=None, environment="test", data_dir=tmp_path, llm_model="m")
    c = TestClient(create_app(settings, verifier=FakeVerifier()))
    r = c.get("/api/conversations", headers=H1)
    assert r.status_code == 503 and r.json()["error"]["code"] == "service_unavailable"
    assert "build_index" in r.json()["error"]["message"] and str(tmp_path) not in r.text


def test_production_without_database_config_refuses_instead_of_using_memory():
    settings = Settings(_env_file=None, environment="production")
    svc = assemble(settings, make_retriever(), ScriptedLLM())
    c = TestClient(create_app(settings, services=svc, verifier=FakeVerifier()))
    r = c.get("/api/conversations", headers=H1)
    assert r.status_code == 503 and "Database is not configured" in r.json()["error"]["message"]


def test_heartbeat_ping_is_emitted_during_a_slow_generation(monkeypatch):
    import asyncio
    import app.api.routes as routes
    monkeypatch.setattr(routes, "HEARTBEAT_S", 0.05)

    class Slow(ScriptedLLM):
        async def stream(self, *a):
            await asyncio.sleep(0.2)
            yield "Answer [S1]."
    c, _ = make_client(Slow(tool_call=ToolCall("handle_railway_question", {"topic": "refunds"})))
    r = chat(c, "What is the cancellation charge for a confirmed ticket?")
    assert ": ping" in r.text and parse_sse(r.text)[-1][0] == "done"


def test_production_preloads_services_in_background_without_blocking_startup(monkeypatch):
    import threading
    import time as _t
    import app.services.container as container
    gate, called = threading.Event(), []

    def slow_build(settings):
        called.append(1)
        gate.wait(5)
        return assemble(settings, make_retriever(), ScriptedLLM())
    monkeypatch.setattr(container, "build_services", slow_build)
    settings = Settings(_env_file=None, environment="production")
    t0 = _t.monotonic()
    app = create_app(settings, verifier=FakeVerifier())
    assert _t.monotonic() - t0 < 1.0                       # startup did not wait for the build
    assert TestClient(app).get("/health").status_code == 200   # health answers while the model "loads"
    gate.set()
    for _ in range(50):
        if app.state.services is not None:
            break
        _t.sleep(0.05)
    assert app.state.services is not None and called == [1]


def test_failed_preload_does_not_crash_and_is_retried_on_first_request(monkeypatch):
    import time as _t
    import app.services.container as container
    attempts = []

    def flaky(settings):
        attempts.append(1)
        if len(attempts) == 1:
            raise container.ServiceUnavailableError("index missing")
        return assemble(settings, make_retriever(), ScriptedLLM())
    monkeypatch.setattr(container, "build_services", flaky)
    import app.api.routes as routes
    monkeypatch.setattr(routes, "build_services", flaky)
    settings = Settings(_env_file=None, environment="production")
    app = create_app(settings, verifier=FakeVerifier())
    _t.sleep(0.3)
    assert app.state.services is None and attempts == [1]
    c = TestClient(app)
    assert c.get("/health").status_code == 200
    r = c.get("/api/conversations", headers=H1)                # first request retries the build
    assert attempts == [1, 1] and app.state.services is not None
    # the retry worked; the 503 now is the (intended) refusal to run production without a database
    assert r.status_code == 503 and "Database is not configured" in r.json()["error"]["message"]
