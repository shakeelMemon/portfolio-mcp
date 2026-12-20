"""Authentication and per-tool authorization.

AUTH_MODE=entra  Microsoft Entra ID access tokens (JWT, RS256) verified against the tenant's
                 signing keys (JWKS): signature, issuer, audience, expiry. App roles from the
                 token's `roles` claim (and delegated `scp` scopes) decide which tools a caller may use.
AUTH_MODE=token  One shared bearer token (simple deployments). Grants every role.
AUTH_MODE=none   Local stdio use only. Grants every role.

The SDK's bearer middleware calls `verify_token`; tools call `require_role`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import jwt
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.mcpserver.exceptions import ToolError

from portfolio_mcp.config import ROLE_DATA, ROLE_DOCUMENTS

log = logging.getLogger(__name__)

ALL_ROLES = (ROLE_DATA, ROLE_DOCUMENTS)
KeyResolver = Callable[[str], Any]  # token -> public key


class EntraTokenVerifier:
    """Validates Entra ID v2.0 access tokens issued for this server's app registration."""

    def __init__(self, tenant_id: str, audience: str, key_resolver: KeyResolver | None = None,
                 issuer: str | None = None) -> None:
        self.issuer = issuer or f"https://login.microsoftonline.com/{tenant_id}/v2.0"
        # Accept both forms Entra may put in `aud`: the Application ID URI and the bare client ID.
        self.audiences = [audience] + ([audience.removeprefix("api://")] if audience.startswith("api://") else [])
        if key_resolver is None:
            jwks = jwt.PyJWKClient(
                f"https://login.microsoftonline.com/{tenant_id}/discovery/v2.0/keys",
                cache_keys=True, lifespan=3600,
            )
            key_resolver = lambda token: jwks.get_signing_key_from_jwt(token).key  # noqa: E731
        self._resolve_key = key_resolver

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            claims = jwt.decode(
                token,
                self._resolve_key(token),
                algorithms=["RS256"],
                audience=self.audiences,
                issuer=self.issuer,
                options={"require": ["exp", "iat", "iss", "aud"]},
                leeway=60,
            )
        except (jwt.PyJWTError, ValueError) as e:
            log.info("rejected access token", extra={"extra_fields": {"reason": type(e).__name__}})
            return None
        scopes = sorted(set(claims.get("roles", [])) | set(claims.get("scp", "").split()))
        return AccessToken(
            token=token,
            client_id=claims.get("azp") or claims.get("appid") or "unknown",
            scopes=[s for s in scopes if s],
            expires_at=claims.get("exp"),
            subject=claims.get("oid") or claims.get("sub"),
            claims={k: claims.get(k) for k in ("iss", "tid", "oid", "preferred_username", "name", "azp") if k in claims},
        )


def current_principal() -> str | None:
    """Who is calling, for the audit log: user principal name, object ID or app ID."""
    token = get_access_token()
    if token is None:
        return None
    claims = token.claims or {}
    return claims.get("preferred_username") or token.subject or f"app:{token.client_id}"


def require_role(role: str) -> None:
    """Raise ToolError unless the caller holds `role`.

    With no access token in context (stdio, or AUTH_MODE=token/none where the transport
    already authenticated the caller) every role is granted.
    """
    token = get_access_token()
    if token is None:
        return
    if role not in token.scopes:
        raise ToolError(f"Access denied: this tool requires the '{role}' role.")
