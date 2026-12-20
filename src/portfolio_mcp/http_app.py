"""Streamable HTTP hosting (e.g. Azure App Service or Container Apps).

Request path, outermost first:
  1. rate limit per client IP (429 + audit)
  2. shared bearer token when AUTH_MODE=token (401 + audit);
     with AUTH_MODE=entra the SDK's bearer middleware validates Entra ID tokens instead
  3. MCP Streamable HTTP endpoint at /mcp (stateless, JSON responses)

/health (liveness) and /ready (readiness) are unauthenticated and reveal no data.
"""

from __future__ import annotations

import hmac
import time
from collections import OrderedDict, deque
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse

from portfolio_mcp import __version__
from portfolio_mcp.config import Settings
from portfolio_mcp.rag.embeddings import Embedder
from portfolio_mcp.rag.search import index_status

PUBLIC_PATHS = ("/health", "/ready")


class RateLimiter:
    """Sliding one-minute window per key, bounded memory (oldest idle keys are evicted).

    In-process: with several instances each enforces its own limit. Put Azure API Management
    or Front Door rate limiting in front for a global limit.
    """

    def __init__(self, per_minute: int, max_keys: int = 10_000) -> None:
        self.per_minute = per_minute
        self.max_keys = max_keys
        self._windows: OrderedDict[str, deque[float]] = OrderedDict()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        window = self._windows.pop(key, None) or deque()
        while window and now - window[0] > 60:
            window.popleft()
        allowed = len(window) < self.per_minute
        if allowed:
            window.append(now)
        self._windows[key] = window  # move to the end (most recently used)
        while len(self._windows) > self.max_keys:
            self._windows.popitem(last=False)
        return allowed


def client_ip(scope: dict[str, Any], trust_proxy_headers: bool) -> str:
    """The caller's IP. X-Forwarded-For is only trusted behind a known proxy, because clients can forge it."""
    if trust_proxy_headers:
        headers = dict(scope.get("headers") or [])
        forwarded = headers.get(b"x-forwarded-for", b"").decode().split(",")[0].strip()
        if forwarded:
            # Azure App Service sends "ip:port"; strip the port but keep IPv6 addresses intact.
            return forwarded.rsplit(":", 1)[0] if forwarded.count(":") == 1 else forwarded
    return (scope.get("client") or ("unknown", 0))[0]


def build_http_app(mcp: MCPServer, settings: Settings, embedder: Embedder | None = None):
    settings.validate_for_http()
    audit = mcp.audit  # type: ignore[attr-defined]

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        """Liveness: the process is up."""
        return JSONResponse({"status": "ok", "version": __version__})

    @mcp.custom_route("/ready", methods=["GET"])
    async def ready(request: Request) -> JSONResponse:
        """Readiness: both stores are present (and the semantic index, when embeddings are configured)."""
        checks: dict[str, Any] = {"portfolio_db": settings.portfolio_db.exists(), "docs_db": settings.docs_db.exists()}
        if checks["docs_db"]:
            status = index_status(settings.docs_db, embedder)
            checks["chunks"] = status["chunks"]
            checks["semantic_ready"] = status["semantic_ready"] if embedder else "disabled"
        ok = checks["portfolio_db"] and checks["docs_db"] and checks.get("semantic_ready") in (True, "disabled")
        return JSONResponse({"status": "ready" if ok else "not_ready", **checks}, status_code=200 if ok else 503)

    allowed = settings.allowed_hosts
    security = (
        TransportSecuritySettings(enable_dns_rebinding_protection=True,
                                  allowed_hosts=allowed + [f"{h}:*" for h in allowed])
        if allowed else None
    )
    app = mcp.streamable_http_app(stateless_http=True, json_response=True, transport_security=security,
                                  host=settings.host)

    limiter = RateLimiter(settings.rate_limit_per_minute)
    expected = f"Bearer {settings.api_token}".encode() if settings.auth_mode == "token" else None

    async def guarded(scope, receive, send):
        if scope["type"] != "http" or scope["path"] in PUBLIC_PATHS:
            await app(scope, receive, send)
            return

        ip = client_ip(scope, settings.trust_proxy_headers)
        if not limiter.allow(ip):
            audit.write("http_rate_limit", {"path": scope["path"], "ip": ip}, "denied",
                        error=f"more than {settings.rate_limit_per_minute} requests per minute")
            await JSONResponse({"error": "too many requests"}, status_code=429,
                               headers={"Retry-After": "60"})(scope, receive, send)
            return

        if expected is not None:
            supplied = dict(scope.get("headers") or []).get(b"authorization", b"")
            if not hmac.compare_digest(supplied, expected):
                audit.write("http_auth", {"path": scope["path"], "ip": ip}, "denied",
                            error="missing or invalid bearer token")
                await JSONResponse({"error": "unauthorized"}, status_code=401,
                                   headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
                return

        await app(scope, receive, send)

    return guarded
