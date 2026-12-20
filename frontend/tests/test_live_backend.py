"""Integration: frontend BackendClient <-> real FastAPI server on a real TCP socket (mock LLM, fake verifier)."""
import asyncio
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import api_client as api  # noqa: E402
from app.auth import AuthUser  # noqa: E402
from app.config import Settings  # noqa: E402
from app.core.exceptions import AuthenticationError  # noqa: E402
from app.main import create_app  # noqa: E402
from app.providers.base import ToolCall  # noqa: E402
from app.services.container import assemble  # noqa: E402
from tests.mocks import ScriptedLLM  # noqa: E402
from tests.test_chat_service import make_retriever  # noqa: E402

U1, U2 = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"


class Verifier:
    async def verify(self, token):
        if token not in ("tok1", "tok2"):
            raise AuthenticationError("Invalid token.")
        return AuthUser(U1 if token == "tok1" else U2, token)


class SlowLLM(ScriptedLLM):
    async def stream(self, system, messages, max_tokens):
        for t in ["A flat ", "charge ", "applies ", "[S1]."]:
            await asyncio.sleep(0.15)
            yield t


@pytest.fixture(scope="module")
def server():
    llm = SlowLLM(tool_call=ToolCall("handle_railway_question", {"topic": "refunds"}))
    settings = Settings(_env_file=None, environment="test")
    app = create_app(settings, services=assemble(settings, make_retriever(), llm), verifier=Verifier())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True); t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True; t.join(timeout=5)


def test_tokens_arrive_incrementally_over_a_real_socket(server):
    b = api.BackendClient(server, "tok1")
    stamps, kinds = [], []
    t0 = time.monotonic()
    for ev, data in b.stream_chat("What is the cancellation charge for a confirmed ticket?"):
        kinds.append(ev)
        if ev == "token":
            stamps.append(time.monotonic() - t0)
    assert kinds[0] == "start" and kinds[-1] == "done" and kinds[-2] == "sources"
    assert len(stamps) == 4 and stamps[-1] - stamps[0] > 0.3, stamps   # streamed over time, not buffered to the end


def test_full_conversation_lifecycle_and_isolation_over_http(server):
    b1, b2 = api.BackendClient(server, "tok1"), api.BackendClient(server, "tok2")
    assert b1.ensure_profile("Sahaja")["display_name"] == "Sahaja"
    evs = list(b1.stream_chat("What is the cancellation charge for a confirmed ticket?"))
    cid = evs[0][1]["conversation_id"]
    assert cid in [c["id"] for c in b1.list_conversations()]
    msgs = b1.messages(cid)
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["content"] == "A flat charge applies [S1]."
    assert msgs[1]["metadata"]["sources"][0]["doc_id"]
    with pytest.raises(api.BackendError) as e:
        b2.messages(cid)
    assert e.value.status == 404
    assert cid not in [c["id"] for c in b2.list_conversations()]            # other user never sees it
    b1.delete_conversation(cid)
    assert cid not in [c["id"] for c in b1.list_conversations()]
    with pytest.raises(api.BackendError):
        b1.messages(cid)                                                      # gone for the owner too


def test_bad_token_is_session_expired(server):
    with pytest.raises(api.SessionExpired):
        api.BackendClient(server, "forged").list_conversations()
    with pytest.raises(api.SessionExpired):
        list(api.BackendClient(server, "forged").stream_chat("hi"))
