import json
import time

import httpx
import pytest

import api_client as api


def sse(*events):
    out = ""
    for name, data in events:
        out += f"event: {name}\ndata: {json.dumps(data)}\n\n"
    return out


# ------------------------------------------------------------------ SSE parser
def test_parse_sse_basic_and_comments_and_unicode():
    text = ": ping\n\n" + sse(("start", {"conversation_id": "c1"}), ("token", {"text": "नमस्ते \"q\""}), ("done", {"status": "completed"}))
    ev = list(api.parse_sse(text.split("\n")))
    assert [e for e, _ in ev] == ["start", "token", "done"] and ev[1][1]["text"] == 'नमस्ते "q"'


def test_parse_sse_is_robust():
    # CRLF line endings, multi-line data, stream cut without trailing blank line, malformed JSON skipped
    lines = ["event: token\r", 'data: {"text": "a"}\r', "\r", "event: bad", "data: {not json", "",
             "event: token", 'data: {"text":', 'data:  "b"}', "", "event: done", 'data: {"status": "completed"}']
    assert list(api.parse_sse(lines)) == [("token", {"text": "a"}), ("token", {"text": "b"}), ("done", {"status": "completed"})]
    assert list(api.parse_sse([])) == [] and list(api.parse_sse(["", "", ": x"])) == []


# ------------------------------------------------------------------ Supabase auth
def auth_client(handler):
    return api.SupabaseAuth("https://p.supabase.co/", "ANON", httpx.Client(transport=httpx.MockTransport(handler)))


def test_sign_in_request_shape_and_session():
    seen = {}

    def h(req):
        seen.update(url=str(req.url), key=req.headers["apikey"], body=json.loads(req.content))
        return httpx.Response(200, json={"access_token": "AT", "refresh_token": "RT", "expires_in": 3600,
                                         "user": {"id": "u1", "email": "a@b.c"}})
    s = auth_client(h).sign_in("a@b.c", "pw123456")
    assert seen["url"] == "https://p.supabase.co/auth/v1/token?grant_type=password" and seen["key"] == "ANON"
    assert seen["body"] == {"email": "a@b.c", "password": "pw123456"}
    assert (s.access_token, s.refresh_token, s.user_id, s.email) == ("AT", "RT", "u1", "a@b.c")
    assert not s.needs_refresh() and s.needs_refresh(time.time() + 3600)


@pytest.mark.parametrize("status,body,expect", [
    (400, {"error_code": "invalid_credentials", "msg": "Invalid login credentials"}, "Invalid email or password"),
    (400, {"error_code": "email_not_confirmed", "msg": "Email not confirmed"}, "confirm your email"),
    (422, {"error_code": "weak_password", "msg": "Password should be at least 6 characters"}, "at least 6"),
    (429, {"error_code": "over_request_rate_limit"}, "Too many attempts"),
    (500, {}, "Sign-in failed"),
])
def test_auth_errors_become_friendly_messages(status, body, expect):
    with pytest.raises(api.AuthError, match=expect):
        auth_client(lambda r: httpx.Response(status, json=body)).sign_in("a@b.c", "x")


def test_auth_network_error_and_no_secret_leak():
    def boom(r):
        raise httpx.ConnectError("secret-host.internal refused")
    with pytest.raises(api.AuthError) as e:
        auth_client(boom).sign_in("a@b.c", "x")
    assert "secret-host" not in str(e.value)


def test_sign_up_with_and_without_auto_confirm():
    ok = {"access_token": "AT", "refresh_token": "RT", "expires_in": 3600, "user": {"id": "u", "email": "e"}}
    assert auth_client(lambda r: httpx.Response(200, json=ok)).sign_up("e", "pw123456").access_token == "AT"
    assert auth_client(lambda r: httpx.Response(200, json={"id": "u", "email": "e"})).sign_up("e", "pw123456") is None


def test_refresh_failure_means_session_expired():
    with pytest.raises(api.SessionExpired):
        auth_client(lambda r: httpx.Response(400, json={"error_code": "refresh_token_not_found"})).refresh("old")


# ------------------------------------------------------------------ backend client
def backend(handler):
    return api.BackendClient("https://api.example/", "TOK", httpx.Client(transport=httpx.MockTransport(handler)))


def test_requests_carry_bearer_token_and_paths():
    seen = []

    def h(req):
        seen.append((req.method, req.url.path, req.headers["authorization"]))
        return httpx.Response(204) if req.method == "DELETE" else httpx.Response(200, json=[])
    b = backend(h)
    b.list_conversations(); b.messages("c1"); b.delete_conversation("c1")
    assert seen == [("GET", "/api/conversations", "Bearer TOK"), ("GET", "/api/conversations/c1/messages", "Bearer TOK"),
                    ("DELETE", "/api/conversations/c1", "Bearer TOK")]


def test_backend_errors_401_structured_and_unreachable():
    with pytest.raises(api.SessionExpired):
        backend(lambda r: httpx.Response(401, json={"error": {"code": "unauthenticated", "message": "x"}})).list_conversations()
    with pytest.raises(api.BackendError) as e:
        backend(lambda r: httpx.Response(404, json={"error": {"code": "not_found", "message": "Conversation not found."}})).messages("x")
    assert (e.value.status, e.value.code, e.value.message) == (404, "not_found", "Conversation not found.")
    with pytest.raises(api.BackendError) as e:
        backend(lambda r: httpx.Response(502, text="<html>bad gateway</html>")).list_conversations()
    assert e.value.status == 502 and "<html>" not in e.value.message

    def boom(r):
        raise httpx.ConnectTimeout("t")
    with pytest.raises(api.BackendError) as e:
        backend(boom).list_conversations()
    assert e.value.code == "unreachable" and "waking up" in e.value.message


def test_stream_chat_parses_events_and_sends_body():
    sent = {}

    def h(req):
        sent["body"] = json.loads(req.content)
        return httpx.Response(200, text=sse(("start", {"conversation_id": "c1"}), ("token", {"text": "Hi "}),
                                            ("token", {"text": "[S1]"}), ("sources", {"sources": [{"title": "T"}]}),
                                            ("done", {"status": "completed"})),
                              headers={"content-type": "text/event-stream"})
    ev = list(backend(h).stream_chat("hello", "c0"))
    assert sent["body"] == {"message": "hello", "conversation_id": "c0"}
    assert [e for e, _ in ev] == ["start", "token", "token", "sources", "done"]
    assert list(backend(h).stream_chat("hello"))[0][0] == "start" and "conversation_id" not in sent["body"]


def test_stream_chat_http_errors_and_dropped_connection():
    with pytest.raises(api.BackendError) as e:
        list(backend(lambda r: httpx.Response(404, json={"error": {"code": "not_found", "message": "nope"}})).stream_chat("x", "c"))
    assert e.value.code == "not_found"
    with pytest.raises(api.SessionExpired):
        list(backend(lambda r: httpx.Response(401, json={})).stream_chat("x"))

    class Dropping(httpx.SyncByteStream):
        def __iter__(self):
            yield b'event: token\ndata: {"text": "par"}\n\n'
            raise httpx.ReadError("connection reset")
    ev = list(backend(lambda r: httpx.Response(200, stream=Dropping())).stream_chat("x"))
    assert ev[0] == ("token", {"text": "par"}) and ev[-1][0] == "error" and ev[-1][1]["code"] == "connection_lost"
