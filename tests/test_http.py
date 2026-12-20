"""HTTP transport end to end: a real uvicorn server on a free local port."""

import json
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import replace

import httpx2 as httpx
import pytest
import uvicorn
from mcp import Client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from portfolio_mcp.auth import EntraTokenVerifier
from portfolio_mcp.http_app import RateLimiter, build_http_app, client_ip
from portfolio_mcp.server import build_server
from tests.test_auth import AUDIENCE, KEY, TENANT, make_token

TOKEN = "t" * 40


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def running(settings, verifier=None):
    mcp = build_server(settings, token_verifier=verifier)
    app = build_http_app(mcp, settings)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=settings.port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("server did not start")
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{settings.port}"
    finally:
        server.should_exit = True
        thread.join(5)


async def mcp_client(url, token):
    http = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})
    return Client(streamable_http_client(f"{url}/mcp", http_client=http))


@pytest.fixture
def token_settings(settings):
    return replace(settings, port=free_port(), auth_mode="token", api_token=TOKEN, rate_limit_per_minute=1000)


def test_health_ready_and_token_required(token_settings):
    with running(token_settings) as url:
        assert httpx.get(f"{url}/health").json()["status"] == "ok"
        ready = httpx.get(f"{url}/ready")
        assert ready.status_code == 200 and ready.json()["semantic_ready"] == "disabled"
        r = httpx.post(f"{url}/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert r.status_code == 401
        r = httpx.post(f"{url}/mcp", headers={"Authorization": "Bearer wrong"},
                       json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert r.status_code == 401
    events = [json.loads(line) for line in token_settings.audit_log.read_text().splitlines()]
    assert sum(e["event"] == "http_auth" and e["status"] == "denied" for e in events) == 2


def test_ready_reports_missing_index(token_settings):
    token_settings.docs_db.unlink()
    with running(token_settings) as url:
        r = httpx.get(f"{url}/ready")
        assert r.status_code == 503 and r.json()["docs_db"] is False


@pytest.mark.anyio
async def test_tools_over_http_with_token(token_settings):
    with running(token_settings) as url:
        async with await mcp_client(url, TOKEN) as client:
            tools = (await client.list_tools()).tools
            assert len(tools) == 8
            r = await client.call_tool("query_data", {"sql": "DELETE FROM cashflow"})
            assert r.is_error


def test_rate_limit(token_settings):
    limited = replace(token_settings, rate_limit_per_minute=3)
    with running(limited) as url:
        codes = [httpx.post(f"{url}/mcp", json={}).status_code for _ in range(5)]
        assert codes[:3] == [401, 401, 401] and codes[3:] == [429, 429]
        assert httpx.get(f"{url}/health").status_code == 200  # health is never rate limited


def test_rate_limiter_window_and_memory_bound():
    rl = RateLimiter(per_minute=2, max_keys=2)
    assert rl.allow("a", 0) and rl.allow("a", 1) and not rl.allow("a", 2)
    assert rl.allow("a", 62)  # window slid
    rl.allow("b", 62)
    rl.allow("c", 62)
    assert len(rl._windows) == 2  # oldest key evicted


def test_forwarded_for_is_only_trusted_when_configured():
    scope = {"client": ("10.0.0.5", 1234), "headers": [(b"x-forwarded-for", b"203.0.113.9:5555, 10.0.0.1")]}
    assert client_ip(scope, trust_proxy_headers=False) == "10.0.0.5"  # a client cannot spoof its IP
    assert client_ip(scope, trust_proxy_headers=True) == "203.0.113.9"
    v6 = {"client": ("10.0.0.5", 1), "headers": [(b"x-forwarded-for", b"2001:db8::1")]}
    assert client_ip(v6, trust_proxy_headers=True) == "2001:db8::1"


@pytest.mark.anyio
async def test_entra_roles_gate_tools(settings):
    entra = replace(settings, port=free_port(), auth_mode="entra", entra_tenant_id=TENANT, entra_audience=AUDIENCE,
                    public_base_url="http://127.0.0.1", rate_limit_per_minute=1000)
    verifier = EntraTokenVerifier(TENANT, AUDIENCE, key_resolver=lambda _t: KEY.public_key())
    with running(entra, verifier) as url:
        # No token: the SDK answers 401 with a pointer to the protected-resource metadata (RFC 9728)
        r = httpx.post(f"{url}/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert r.status_code == 401 and "resource_metadata" in r.headers.get("www-authenticate", "")

        docs_only = make_token(roles=["Portfolio.Documents.Read"])
        async with await mcp_client(url, docs_only) as client:
            ok = await client.call_tool("search_documents", {"query": "leverage covenant"})
            assert not ok.is_error
            denied = await client.call_tool("query_data", {"sql": "SELECT * FROM fund"})
            assert denied.is_error and "Portfolio.Data.Read" in denied.content[0].text

        both = make_token(roles=["Portfolio.Documents.Read", "Portfolio.Data.Read"])
        async with await mcp_client(url, both) as client:
            assert not (await client.call_tool("query_data", {"sql": "SELECT * FROM fund"})).is_error

    events = [json.loads(line) for line in settings.audit_log.read_text().splitlines()]
    denied_event = next(e for e in events if e["event"] == "query_data" and e["status"] == "denied")
    assert denied_event["principal"] == "analyst@example.com"
