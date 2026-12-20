import time
from dataclasses import replace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from portfolio_mcp.auth import EntraTokenVerifier
from portfolio_mcp.config import Settings

TENANT = "11111111-2222-3333-4444-555555555555"
AUDIENCE = "api://portfolio-mcp"
ISSUER = f"https://login.microsoftonline.com/{TENANT}/v2.0"

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def make_token(key=KEY, **overrides) -> str:
    now = int(time.time())
    claims = {"iss": ISSUER, "aud": AUDIENCE, "iat": now, "nbf": now, "exp": now + 600,
              "oid": "user-oid-1", "preferred_username": "analyst@example.com", "azp": "client-app",
              "roles": ["Portfolio.Documents.Read"], "tid": TENANT}
    claims.update(overrides)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, key, algorithm="RS256")


@pytest.fixture
def verifier():
    return EntraTokenVerifier(TENANT, AUDIENCE, key_resolver=lambda _t: KEY.public_key())


@pytest.mark.anyio
async def test_valid_token(verifier):
    token = await verifier.verify_token(make_token(scp="user_impersonation"))
    assert token is not None
    assert token.scopes == ["Portfolio.Documents.Read", "user_impersonation"]
    assert token.subject == "user-oid-1"
    assert token.client_id == "client-app"
    assert token.claims["preferred_username"] == "analyst@example.com"


@pytest.mark.anyio
async def test_bare_client_id_audience_is_accepted(verifier):
    assert await verifier.verify_token(make_token(aud="portfolio-mcp")) is not None


@pytest.mark.anyio
@pytest.mark.parametrize("overrides", [
    {"aud": "api://some-other-api"},
    {"iss": "https://login.microsoftonline.com/another-tenant/v2.0"},
    {"exp": int(time.time()) - 3600},
    {"exp": None},
    {"key": OTHER_KEY},
])
async def test_invalid_tokens_are_rejected(verifier, overrides):
    key = overrides.pop("key", KEY)
    assert await verifier.verify_token(make_token(key=key, **overrides)) is None


@pytest.mark.anyio
async def test_unsigned_token_is_rejected(verifier):
    unsigned = jwt.encode({"iss": ISSUER, "aud": AUDIENCE, "exp": int(time.time()) + 600}, None, algorithm="none")
    assert await verifier.verify_token(unsigned) is None


@pytest.mark.anyio
async def test_garbage_is_rejected(verifier):
    assert await verifier.verify_token("not-a-jwt") is None


def test_hosted_config_fails_closed():
    base = Settings(host="0.0.0.0")
    with pytest.raises(SystemExit, match="only allowed on localhost"):
        base.validate_for_http()
    with pytest.raises(SystemExit, match="needs MCP_API_TOKEN"):
        replace(base, auth_mode="token").validate_for_http()
    with pytest.raises(SystemExit, match="at least 32"):
        replace(base, auth_mode="token", api_token="short").validate_for_http()
    with pytest.raises(SystemExit, match="did not resolve"):
        replace(base, auth_mode="token", api_token="@Microsoft.KeyVault(SecretUri=https://x)").validate_for_http()
    with pytest.raises(SystemExit, match="ENTRA_TENANT_ID"):
        replace(base, auth_mode="entra").validate_for_http()
    replace(base, auth_mode="token", api_token="x" * 32).validate_for_http()  # valid
