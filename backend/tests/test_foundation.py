import logging

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.core.exceptions import AppError, NotFoundError
from app.core.logging import redact
from app.main import create_app


@pytest.fixture
def client() -> TestClient:
    settings = Settings(_env_file=None, environment="test")
    app = create_app(settings)

    r = APIRouter()

    @r.get("/_boom")
    async def boom():
        raise RuntimeError("secret internal detail api_key=abc123")

    @r.get("/_missing")
    async def missing():
        raise NotFoundError("Conversation not found.")

    @r.get("/_typed/{n}")
    async def typed(n: int):
        return {"n": n}

    app.include_router(r)
    return TestClient(app, raise_server_exceptions=False)


def test_health_ok(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "app": "TravelSathi", "environment": "test"}


def test_request_id_generated_and_echoed(client):
    assert len(client.get("/health").headers["x-request-id"]) > 0
    res = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert res.headers["x-request-id"] == "abc-123"


def test_oversized_request_id_replaced(client):
    res = client.get("/health", headers={"X-Request-ID": "x" * 200})
    assert res.headers["x-request-id"] != "x" * 200


def test_app_error_structured(client):
    res = client.get("/_missing")
    body = res.json()["error"]
    assert res.status_code == 404
    assert body["code"] == "not_found"
    assert body["request_id"] == res.headers["x-request-id"]


def test_unhandled_error_does_not_leak_details(client):
    res = client.get("/_boom")
    assert res.status_code == 500
    assert "secret" not in res.text and "abc123" not in res.text
    assert res.json()["error"]["code"] == "internal_error"


def test_validation_error_structured(client):
    res = client.get("/_typed/notanint")
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "validation_error"


def test_unknown_route_structured_404(client):
    res = client.get("/nope")
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "http_404"


def test_settings_defaults_and_secrets_not_in_repr():
    s = Settings(_env_file=None, gemini_api_key="AIzaSySUPERSECRETKEY1234567890")
    assert s.top_k == 5 and s.max_history_messages == 10
    assert "SUPERSECRET" not in repr(s)


def test_settings_reject_overlap_ge_size():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=200, chunk_overlap=200)


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("TOP_K", "8")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    s = Settings(_env_file=None)
    assert s.top_k == 8 and s.llm_provider == "groq"


def test_settings_reject_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_cors_origins_fallback_to_frontend_url():
    s = Settings(_env_file=None, frontend_url="https://app.example.com")
    assert s.allowed_origins == ["https://app.example.com"]


def test_redaction():
    assert "AIzaSyABCDEFGHIJKLMNOPQRSTUV" not in redact("key AIzaSyABCDEFGHIJKLMNOPQRSTUV")
    assert "gsk_" not in redact("gsk_abcdefghijklmnopqrstuvwxyz")
    assert "xyz789" not in redact("password=xyz789")
    assert "Bearer [REDACTED]" in redact("Authorization: Bearer abc.def.ghi")


def test_logs_are_redacted(caplog):
    with caplog.at_level(logging.INFO):
        logging.getLogger("t").info("calling with api_key=SUPERSECRET")
    # The filter lives on the handler installed by setup_logging; verify it directly.
    from app.core.logging import _ContextFilter

    rec = logging.LogRecord("t", logging.INFO, "", 0, "token=SUPERSECRET", (), None)
    _ContextFilter().filter(rec)
    assert "SUPERSECRET" not in rec.msg
