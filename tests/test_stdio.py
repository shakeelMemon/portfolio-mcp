"""The packaged entry point really serves MCP over stdio (what Claude Desktop / Claude Code launch)."""

import os
import sys

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client


@pytest.mark.anyio
async def test_stdio_entry_point(settings):
    env = {**os.environ, "DATA_DIR": str(settings.portfolio_db.parent), "AUTH_MODE": "none",
           "EMBEDDINGS_PROVIDER": "none", "PORTFOLIO_DB": str(settings.portfolio_db),
           "DOCS_DB": str(settings.docs_db), "AUDIT_LOG": str(settings.audit_log)}
    params = StdioServerParameters(command=sys.executable, args=["-m", "portfolio_mcp", "serve"], env=env)
    async with Client(stdio_client(params)) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        assert {"query_data", "search_documents", "get_index_status"} <= names
        r = await client.call_tool("search_documents", {"query": "leverage covenant", "top_k": 1})
        assert not r.is_error and r.structured_content["results"][0]["citation"]["file"].endswith(".pdf")
