"""HTTP clients used by the Streamlit app. No Streamlit imports here, so everything is unit-testable.

The frontend knows NOTHING about retrieval or LLMs: it signs the user in with Supabase Auth (anon key
only), then talks to the FastAPI backend over HTTP with the user's access token.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Iterable, Iterator

import httpx

REFRESH_MARGIN_S = 60


class AuthError(Exception):
    """Sign-in / sign-up problem with a message that is safe to show the user."""


class SessionExpired(Exception):
    """The backend rejected the token (401) and it could not be refreshed."""


class BackendError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass
class Session:
    access_token: str
    refresh_token: str
    expires_at: float
    user_id: str
    email: str

    def needs_refresh(self, now: float | None = None) -> bool:
        return (now or time.time()) >= self.expires_at - REFRESH_MARGIN_S


# ------------------------------------------------------------------ Supabase Auth
class SupabaseAuth:
    def __init__(self, url: str, anon_key: str, client: httpx.Client | None = None, timeout: float = 15.0) -> None:
        self.base = url.rstrip("/") + "/auth/v1"
        self.headers = {"apikey": anon_key, "Content-Type": "application/json"}
        self.client = client or httpx.Client(timeout=timeout)

    def _post(self, path: str, body: dict, params: dict | None = None) -> dict:
        try:
            r = self.client.post(f"{self.base}/{path}", json=body, params=params, headers=self.headers)
        except httpx.HTTPError as exc:
            raise AuthError("Could not reach the sign-in service. Please try again.") from exc
        if r.status_code >= 400:
            raise AuthError(self._message(r))
        return r.json()

    @staticmethod
    def _message(r: httpx.Response) -> str:
        try:
            body = r.json()
        except ValueError:
            body = {}
        text = str(body.get("error_description") or body.get("msg") or body.get("message") or "").lower()
        code = str(body.get("error_code") or "")
        if "email not confirmed" in text or code == "email_not_confirmed":
            return "Please confirm your email first (check your inbox), then sign in."
        if "invalid login" in text or code == "invalid_credentials":
            return "Invalid email or password."
        if "already" in text and "registered" in text or code == "user_already_exists":
            return "This email is already registered. Try signing in."
        if r.status_code == 422 or "password" in text:
            return "Please use a valid email and a password of at least 6 characters."
        if r.status_code == 429 or code in ("over_email_send_rate_limit", "over_request_rate_limit"):
            return "Too many attempts. Please wait a few minutes and try again."
        return "Sign-in failed. Please try again."

    @staticmethod
    def _session(d: dict) -> Session:
        user = d.get("user") or {}
        return Session(d["access_token"], d["refresh_token"],
                       float(d.get("expires_at") or time.time() + float(d.get("expires_in", 3600))),
                       user.get("id", ""), user.get("email", ""))

    def sign_in(self, email: str, password: str) -> Session:
        return self._session(self._post("token", {"email": email, "password": password}, {"grant_type": "password"}))

    def sign_up(self, email: str, password: str) -> Session | None:
        """Returns a session if the project auto-confirms; None if the user must confirm by email first."""
        d = self._post("signup", {"email": email, "password": password})
        return self._session(d) if d.get("access_token") else None

    def refresh(self, refresh_token: str) -> Session:
        try:
            return self._session(self._post("token", {"refresh_token": refresh_token},
                                            {"grant_type": "refresh_token"}))
        except AuthError as exc:
            raise SessionExpired("Your session expired. Please sign in again.") from exc


# ------------------------------------------------------------------ SSE
def parse_sse(lines: Iterable[str]) -> Iterator[tuple[str, dict]]:
    """Yield (event, data) pairs from SSE lines. Ignores comments (': ping'); joins multi-line data;
    skips malformed JSON instead of crashing the UI."""
    event, data = "message", []
    for raw in lines:
        line = raw.rstrip("\r")
        if line == "":
            if data:
                try:
                    yield event, json.loads("\n".join(data))
                except ValueError:
                    pass
            event, data = "message", []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:  # stream ended without a trailing blank line
        try:
            yield event, json.loads("\n".join(data))
        except ValueError:
            pass


# ------------------------------------------------------------------ backend
class BackendClient:
    def __init__(self, base_url: str, token: str, client: httpx.Client | None = None) -> None:
        self.base = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}"}
        # long read timeout: the first request may wake a sleeping free-tier server
        self.client = client or httpx.Client(timeout=httpx.Timeout(60.0, read=120.0))

    def _raise(self, r: httpx.Response) -> None:
        if r.status_code == 401:
            raise SessionExpired("Your session expired. Please sign in again.")
        try:
            err = r.json()["error"]
            raise BackendError(r.status_code, err.get("code", "error"), err.get("message", "Request failed."))
        except (ValueError, KeyError, TypeError):
            raise BackendError(r.status_code, "error", f"The server returned an error ({r.status_code}).") from None

    def _call(self, method: str, path: str, **kw: Any) -> Any:
        try:
            r = self.client.request(method, f"{self.base}{path}", headers=self.headers, **kw)
        except httpx.HTTPError as exc:
            raise BackendError(0, "unreachable", "Could not reach the server. It may be waking up; try again in a minute.") from exc
        if r.status_code >= 400:
            self._raise(r)
        return r.json() if r.content else None

    def ensure_profile(self, display_name: str | None = None) -> dict:
        return self._call("POST", "/api/auth/profile", json={"display_name": display_name} if display_name else {})

    def list_conversations(self) -> list[dict]:
        return self._call("GET", "/api/conversations")

    def create_conversation(self, title: str | None = None) -> dict:
        return self._call("POST", "/api/conversations", json={"title": title} if title else {})

    def delete_conversation(self, cid: str) -> None:
        self._call("DELETE", f"/api/conversations/{cid}")

    def messages(self, cid: str) -> list[dict]:
        return self._call("GET", f"/api/conversations/{cid}/messages")

    def stream_chat(self, message: str, conversation_id: str | None = None) -> Iterator[tuple[str, dict]]:
        body: dict[str, Any] = {"message": message}
        if conversation_id:
            body["conversation_id"] = conversation_id
        try:
            with self.client.stream("POST", f"{self.base}/api/chat/stream", json=body, headers=self.headers) as r:
                if r.status_code >= 400:
                    r.read()
                    self._raise(r)
                yield from parse_sse(r.iter_lines())
        except httpx.HTTPError as exc:
            yield "error", {"code": "connection_lost", "message": "The connection was lost. Please try again."}
            return
