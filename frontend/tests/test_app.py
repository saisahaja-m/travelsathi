import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import api_client as api

APP = str(Path(__file__).resolve().parents[1] / "app.py")
SRC = {"doc_id": "d1", "title": "IRCTC Refund Rules", "page": 3, "locator": "Page 3", "organization": "IRCTC",
       "url": "https://example.org/r", "publication_date": "2015-11-12", "effective_date": "not provided",
       "version": "v1", "status": "uncertain"}


DEFAULT_STREAM = [("start", {"conversation_id": "c9"}), ("token", {"text": "A flat "}),
                  ("token", {"text": "charge [S1]."}), ("sources", {"sources": [SRC]}), ("done", {"status": "completed"})]


class FakeBackend:
    instances = []
    convs = [{"id": "c1", "title": "Refund question", "created_at": "t", "updated_at": "t"}]
    history = [{"id": "m1", "role": "user", "content": "old q", "metadata": {}},
               {"id": "m2", "role": "assistant", "content": "old answer [S1]", "metadata": {"sources": [SRC]}}]
    stream = DEFAULT_STREAM
    raise_on = None
    all_calls = []  # every backend call across reruns, in order

    def __init__(self, base, token, client=None):
        self.token, self.calls = token, FakeBackend.all_calls
        FakeBackend.instances.append(self)

    def ensure_profile(self, name=None):
        self.calls.append("profile")
        if FakeBackend.raise_on == "profile":
            raise api.SessionExpired("x")
        return {}

    def list_conversations(self):
        return list(FakeBackend.convs)

    def messages(self, cid):
        return list(FakeBackend.history)

    def delete_conversation(self, cid):
        self.calls.append(("delete", cid))

    def stream_chat(self, message, cid=None):
        self.calls.append(("chat", message, cid))
        yield from FakeBackend.stream


class FakeAuth:
    def __init__(self, url, key, client=None):
        pass

    def sign_in(self, email, pw):
        if pw != "right-password":
            raise api.AuthError("Invalid email or password.")
        return api.Session("AT", "RT", time.time() + 3600, "u1", email)

    def sign_up(self, email, pw):
        return None

    def refresh(self, rt):
        raise api.SessionExpired("expired")


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("BACKEND_URL", "https://api.example")
    monkeypatch.setenv("SUPABASE_URL", "https://p.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "anon")
    monkeypatch.setattr(api, "BackendClient", FakeBackend)
    monkeypatch.setattr(api, "SupabaseAuth", FakeAuth)
    monkeypatch.setattr(FakeBackend, "raise_on", None)
    monkeypatch.setattr(FakeBackend, "stream", list(DEFAULT_STREAM))  # restored after every test
    monkeypatch.setattr(FakeBackend, "all_calls", [])
    monkeypatch.setattr(FakeBackend, "instances", [])


def authed(**state):
    at = AppTest.from_file(APP, default_timeout=10)
    at.session_state["session"] = api.Session("AT", "RT", time.time() + 3600, "u1", "me@example.com")
    for k, v in state.items():
        at.session_state[k] = v
    return at


def texts(at):
    return [m.value for m in at.markdown]


def test_missing_configuration_is_reported_not_crashed(monkeypatch):
    monkeypatch.delenv("SUPABASE_ANON_KEY")
    at = AppTest.from_file(APP, default_timeout=10).run()
    assert not at.exception and "SUPABASE_ANON_KEY" in at.error[0].value


def test_login_screen_and_failed_then_successful_sign_in():
    at = AppTest.from_file(APP, default_timeout=10).run()
    assert not at.exception and [t.label for t in at.tabs] == ["Sign in", "Create account"]
    at.text_input[0].set_value("me@example.com"); at.text_input[1].set_value("wrong")
    at.button[0].click().run()
    assert any("Invalid email or password" in e.value for e in at.error) and "session" not in at.session_state
    at.text_input[1].set_value("right-password"); at.button[0].click().run()
    assert at.session_state["session"].email == "me@example.com" and not at.exception
    assert any("Signed in as" in t for t in texts(at))


def test_sign_up_needing_email_confirmation_shows_message():
    at = AppTest.from_file(APP, default_timeout=10).run()
    at.text_input[2].set_value("new@example.com"); at.text_input[3].set_value("abcdef")
    at.button[1].click().run()
    assert any("confirm" in s.value.lower() for s in at.success)


def test_authenticated_view_lists_conversations_and_opens_history_with_sources():
    at = authed().run()
    assert not at.exception and "profile" in FakeBackend.all_calls
    assert FakeBackend.instances[0].token == "AT"
    assert any("Refund question" in b.label for b in at.sidebar.button)
    next(b for b in at.sidebar.button if "Refund question" in b.label).click().run()
    assert at.session_state["conversation_id"] == "c1"
    assert any("old answer" in t for t in texts(at)) and any("Sources (1)" in e.label for e in at.expander)
    assert any("IRCTC Refund Rules" in t and "Open source" in t for t in texts(at))


def test_new_chat_streams_answer_and_shows_sources():
    at = authed().run()
    at.chat_input[0].set_value("What is the refund?").run()
    assert not at.exception
    assert FakeBackend.all_calls.count(("chat", "What is the refund?", None)) == 1   # sent once, no conversation yet
    assert at.session_state["conversation_id"] == "c9"
    assert FakeBackend.instances[-1].token == "AT"


def test_streamed_answer_and_citations_render_in_an_existing_conversation():
    at = authed(conversation_id="c1").run()
    at.chat_input[0].set_value("And for RAC tickets?").run()
    assert not at.exception
    assert FakeBackend.all_calls.count(("chat", "And for RAC tickets?", "c1")) == 1   # continues the open conversation
    assert any(t == "A flat charge [S1]." for t in texts(at))                          # final streamed text
    assert sum("Sources (1)" in e.label for e in at.expander) == 2                      # old answer + the new one


def test_error_event_is_shown_and_partial_text_kept():
    FakeBackend.stream = [("start", {"conversation_id": "c1"}), ("token", {"text": "Partial"}),
                          ("error", {"code": "stream_interrupted", "message": "The answer was interrupted. Please ask again."})]
    at = authed(conversation_id="c1").run()
    at.chat_input[0].set_value("q").run()
    assert any("interrupted" in e.value for e in at.error) and not at.exception
    assert any("Partial" in t for t in texts(at))


def test_expired_session_returns_to_login_with_notice():
    FakeBackend.raise_on = "profile"
    at = authed().run()
    assert "session" not in at.session_state and any("expired" in w.value.lower() for w in at.warning)
    assert at.tabs[0].label == "Sign in"


def test_sign_out_clears_state():
    at = authed(conversation_id="c1").run()
    next(b for b in at.sidebar.button if b.label == "Sign out").click().run()
    assert "session" not in at.session_state and "conversation_id" not in at.session_state


def test_delete_conversation_calls_backend():
    at = authed(conversation_id="c1").run()
    next(b for b in at.sidebar.button if b.label == "✕").click().run()
    assert FakeBackend.all_calls.count(("delete", "c1")) == 1
    assert "conversation_id" not in at.session_state
