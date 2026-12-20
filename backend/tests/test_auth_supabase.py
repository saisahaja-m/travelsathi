import asyncio
import time
import uuid

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

from app.auth import FailClosedVerifier
from app.auth_supabase import SupabaseJWTVerifier
from app.config import Settings
from app.core.exceptions import AuthenticationError
from app.main import _default_verifier, create_app
from app.services.container import assemble
from tests.mocks import ScriptedLLM
from tests.test_chat_service import make_retriever

URL = "https://proj.supabase.co"
SECRET = "s" * 40
UID = str(uuid.uuid4())
EC_KEY, OTHER_EC = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())


class FakeJWKS:
    """Stands in for PyJWKClient: returns the public key whose kid matches, else fails like the real one."""
    def __init__(self, keys):
        self.keys = keys

    def get_signing_key_from_jwt(self, token):
        kid = jwt.get_unverified_header(token).get("kid")
        if kid not in self.keys:
            raise jwt.PyJWKClientError("no matching key")
        return type("K", (), {"key": self.keys[kid].public_key()})()


def claims(**over):
    c = {"sub": UID, "aud": "authenticated", "iss": f"{URL}/auth/v1", "role": "authenticated",
         "email": "a@example.com", "exp": int(time.time()) + 3600, "iat": int(time.time())}
    c.update(over)
    return {k: v for k, v in c.items() if v is not None}


def hs(**over):
    return jwt.encode(claims(**over), SECRET, algorithm="HS256")


def es(key=EC_KEY, kid="k1", **over):
    return jwt.encode(claims(**over), key, algorithm="ES256", headers={"kid": kid})


class UnreachableJWKS:
    def get_signing_key_from_jwt(self, token):
        raise jwt.PyJWKClientConnectionError("connection refused")


def verifier(secret=SECRET, jwks=True):
    s = Settings(_env_file=None, supabase_url=URL, supabase_jwt_secret=secret)
    return SupabaseJWTVerifier(s, FakeJWKS({"k1": EC_KEY}) if jwks else UnreachableJWKS())


def verify(tok, **kw):
    return asyncio.run(verifier(**kw).verify(tok))


def rejected(tok, **kw):
    with pytest.raises(AuthenticationError):
        verify(tok, **kw)


def test_valid_hs256_and_es256_tokens_yield_user_and_forward_token():
    for tok in (hs(), es()):
        u = verify(tok)
        assert u.user_id == UID and u.token == tok and u.email == "a@example.com"


def test_subject_is_normalised_uuid():
    assert verify(hs(sub=UID.upper())).user_id == UID


@pytest.mark.parametrize("make", [
    lambda: hs(exp=int(time.time()) - 60),                    # expired
    lambda: hs(aud="anon"), lambda: hs(aud=None),             # wrong / missing audience
    lambda: hs(iss="https://evil.example/auth/v1"), lambda: hs(iss=None),
    lambda: hs(sub=None), lambda: hs(sub="not-a-uuid"),       # no / invalid subject
    lambda: hs(exp=None),                                     # no expiry
    lambda: hs(role="anon"),                                  # the public anon key's role
    lambda: jwt.encode(claims(), "different-secret-" * 3, algorithm="HS256"),  # wrong signature
    lambda: es(key=OTHER_EC),                                 # signed by someone else's EC key
    lambda: es(kid="unknown-kid"),                            # kid not in JWKS
    lambda: hs()[:-3] + "AAA",                                # tampered signature
    lambda: "not.a.jwt", lambda: "", lambda: "a.b.c",
])
def test_bad_tokens_are_rejected(make):
    rejected(make())


def test_expired_token_gets_a_specific_message():
    with pytest.raises(AuthenticationError, match="expired"):
        verify(hs(exp=int(time.time()) - 60))


def test_alg_none_is_rejected():
    import base64, json
    b = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()  # noqa: E731
    rejected(f"{b({'alg': 'none', 'typ': 'JWT'})}.{b(claims())}.")


def test_algorithm_confusion_cannot_use_public_key_as_hmac_secret():
    pem = EC_KEY.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    # PyJWT refuses to HMAC-sign with a PEM key, so build the forgery by hand
    import base64, hashlib, hmac, json
    b = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()  # noqa: E731
    signing = f"{b({'alg': 'HS256', 'typ': 'JWT'})}.{b(claims())}"
    sig = base64.urlsafe_b64encode(hmac.new(pem, signing.encode(), hashlib.sha256).digest()).rstrip(b"=").decode()
    rejected(f"{signing}.{sig}")


def test_hs256_rejected_when_no_secret_configured():
    rejected(hs(), secret="")


def test_unreachable_jwks_server_means_401_not_a_crash_and_hs256_still_works():
    rejected(es(), jwks=False)
    assert verify(hs(), jwks=False).user_id == UID


def test_es256_token_cannot_be_verified_with_the_hmac_secret_and_vice_versa():
    # an HS256 token whose header claims a kid still only ever uses the secret
    rejected(jwt.encode(claims(), "x" * 40, algorithm="HS256", headers={"kid": "k1"}))


def test_default_verifier_selection():
    assert isinstance(_default_verifier(Settings(_env_file=None)), FailClosedVerifier)
    assert isinstance(_default_verifier(Settings(_env_file=None, supabase_url=URL)), SupabaseJWTVerifier)
    with pytest.raises(AuthenticationError):
        asyncio.run(SupabaseJWTVerifier(Settings(_env_file=None)).verify(hs()))


# ---------------------------------------------------------------- end to end through the API with the REAL verifier
def api_client():
    settings = Settings(_env_file=None, environment="test", supabase_url=URL, supabase_jwt_secret=SECRET)
    svc = assemble(settings, make_retriever(), ScriptedLLM())
    # no Supabase anon key => in-memory repository, so only the auth layer is under test here
    return TestClient(create_app(settings, services=svc, verifier=verifier()))


def bearer(tok):
    return {"Authorization": f"Bearer {tok}"}


def test_api_accepts_real_tokens_and_rejects_forged_ones():
    c = api_client()
    assert c.get("/api/conversations", headers=bearer(hs())).status_code == 200
    assert c.get("/api/conversations", headers=bearer(es())).status_code == 200
    for bad in (hs(exp=int(time.time()) - 60), hs(aud="anon"), "garbage"):
        r = c.get("/api/conversations", headers=bearer(bad))
        assert r.status_code == 401 and r.json()["error"]["code"] == "unauthenticated"


def test_profile_endpoint_is_idempotent_scoped_to_token_subject_and_keeps_name():
    c = api_client()
    h = bearer(hs())
    r = c.post("/api/auth/profile", json={"display_name": "Sahaja"}, headers=h)
    assert r.status_code == 200 and r.json()["id"] == UID and r.json()["display_name"] == "Sahaja"
    again = c.post("/api/auth/profile", json={}, headers=h).json()
    assert again["display_name"] == "Sahaja" and again["created_at"] == r.json()["created_at"]
    assert c.post("/api/auth/profile", json={"id": str(uuid.uuid4())}, headers=h).status_code == 422
    assert c.post("/api/auth/profile", json={"display_name": "x" * 81}, headers=h).status_code == 422
    assert c.post("/api/auth/profile", json={}).status_code == 401
