"""Authentication seam.

`user_id` ALWAYS comes from a verified token, never from a request body, query or header the client
chooses. Phase 8 defines the contract; Phase 9 supplies the real Supabase JWT verifier.
Until a verifier is installed the default FAILS CLOSED: every protected route returns 401.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from fastapi import Request

from app.core.exceptions import AuthenticationError


@dataclass(frozen=True)
class AuthUser:
    user_id: str
    token: str  # the caller's own JWT, forwarded to Supabase so row-level security applies
    email: str | None = None


class TokenVerifier(Protocol):
    async def verify(self, token: str) -> AuthUser: ...


class FailClosedVerifier:
    async def verify(self, token: str) -> AuthUser:
        raise AuthenticationError("Authentication is not configured on this server.")


def _bearer(request: Request) -> str:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AuthenticationError("Missing or malformed Authorization header.")
    return token.strip()


async def get_current_user(request: Request) -> AuthUser:
    verifier: TokenVerifier = request.app.state.verifier
    return await verifier.verify(_bearer(request))
