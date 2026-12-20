"""Supabase JWT verification.

Supabase signs user tokens either with a shared HS256 secret (legacy) or with an asymmetric key
(ES256/RS256/EdDSA) published at <project>/auth/v1/.well-known/jwks.json. Both are supported, and
the KEY SOURCE is fixed by the algorithm so a token cannot pick its own verification method
(algorithm-confusion attack):

    HS256            -> SUPABASE_JWT_SECRET only
    ES256/RS256/EdDSA -> the project's JWKS only (key chosen by `kid`)
    anything else, including "none" -> rejected

Required claims: exp, sub (a UUID), aud == "authenticated", iss == <SUPABASE_URL>/auth/v1.
The public anon key is itself a JWT (role=anon, no sub), so it is rejected as a user credential.
"""
from __future__ import annotations

import asyncio
import logging
import uuid

import jwt
from jwt import PyJWKClient

from app.auth import AuthUser
from app.config import Settings
from app.core.exceptions import AuthenticationError

logger = logging.getLogger(__name__)
ASYMMETRIC = {"ES256", "RS256", "EdDSA"}
LEEWAY_S = 10


class SupabaseJWTVerifier:
    def __init__(self, settings: Settings, jwks_client: PyJWKClient | None = None) -> None:
        self.base = settings.supabase_url.rstrip("/")
        self.issuer = f"{self.base}/auth/v1"
        self.secret = settings.supabase_jwt_secret.get_secret_value()
        self._jwks = jwks_client or (
            PyJWKClient(f"{self.issuer}/.well-known/jwks.json", cache_keys=True, lifespan=600, timeout=5)
            if self.base else None)

    def _decode(self, token: str) -> dict:
        try:
            alg = jwt.get_unverified_header(token).get("alg")
        except jwt.PyJWTError as exc:
            raise AuthenticationError("Invalid token.") from exc
        if alg == "HS256":
            if not self.secret:
                raise AuthenticationError("Invalid token.")  # HS256 not configured: never guess a key
            key = self.secret
        elif alg in ASYMMETRIC:
            if self._jwks is None:
                raise AuthenticationError("Authentication is not configured on this server.")
            try:
                key = self._jwks.get_signing_key_from_jwt(token).key
            except jwt.PyJWKClientError as exc:
                logger.warning("JWKS lookup failed: %s", type(exc).__name__)
                raise AuthenticationError("Invalid token.") from exc
        else:
            raise AuthenticationError("Invalid token.")
        try:
            return jwt.decode(
                token, key, algorithms=[alg], audience="authenticated", issuer=self.issuer, leeway=LEEWAY_S,
                options={"require": ["exp", "sub", "aud", "iss"]})
        except jwt.ExpiredSignatureError as exc:
            raise AuthenticationError("Token has expired.") from exc
        except jwt.PyJWTError as exc:
            raise AuthenticationError("Invalid token.") from exc

    async def verify(self, token: str) -> AuthUser:
        if not self.base:
            raise AuthenticationError("Authentication is not configured on this server.")
        claims = await asyncio.to_thread(self._decode, token)  # JWKS fetch is blocking network I/O
        try:
            user_id = str(uuid.UUID(str(claims["sub"])))
        except ValueError as exc:
            raise AuthenticationError("Invalid token.") from exc
        if claims.get("role", "authenticated") != "authenticated":
            raise AuthenticationError("Invalid token.")
        return AuthUser(user_id=user_id, token=token, email=claims.get("email"))
