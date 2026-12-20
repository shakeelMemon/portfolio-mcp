"""End-to-end through the MCP protocol, with the SDK client connected in-process."""

import json

import pytest
from mcp import Client

from portfolio_mcp.server import build_server

pytestmark = pytest.mark.anyio

EXPECTED_TOOLS = {
    "list_datasets", "describe_dataset", "query_data", "check_data_quality", "get_fund_cashflows",
    "list_documents", "search_documents", "get_index_status",
}


async def call(client, tool, args=None):
    result = await client.call_tool(tool, args or {})
    return result


async def test_lists_tools_resource_and_prompts(settings):
    async with Client(build_server(settings)) as client:
        tools = (await client.list_tools()).tools
        assert {t.name for t in tools} == EXPECTED_TOOLS
        assert all(t.annotations.read_only_hint for t in tools)
        catalog = await client.read_resource("catalog://datasets")
        assert "cashflow" in catalog.contents[0].text
        prompts = {p.name for p in (await client.list_prompts()).prompts}
        assert prompts == {"data_quality_review", "cited_answer"}


async def test_data_quality_finds_the_three_planted_problems(settings):
    async with Client(build_server(settings)) as client:
        cash = (await call(client, "check_data_quality",
                           {"dataset": "cashflow", "date_column": "cashflow_date"})).structured_content
        assert cash["status"] == "FAIL"
        assert cash["null_counts"] == {"amount_cad": 1}
        assert cash["duplicates"][0]["source_file"] == "alterdomus_2025Q3.csv"
        nav = (await call(client, "check_data_quality",
                          {"dataset": "nav_snapshot", "date_column": "as_of_date"})).structured_content
        stale = {r["fund_code"] for r in nav["freshness"]["by_fund"] if r["stale"]}
        assert "INF-I" in stale


async def test_cashflows_warn_about_missing_cad(settings):
    async with Client(build_server(settings)) as client:
        data = (await call(client, "get_fund_cashflows", {"fund_code": "INF-I"})).structured_content
        assert data["warning"].startswith("1 cashflow(s) missing")
        assert data["totals_cad"]["contributions"] == -5_480_000


@pytest.mark.parametrize("sql", ["DELETE FROM cashflow", "SELECT * FROM sqlite_master", "SELECT 1; DROP TABLE fund"])
async def test_governance_blocks_and_audits(settings, sql):
    async with Client(build_server(settings)) as client:
        result = await call(client, "query_data", {"sql": sql})
        assert result.is_error
    last = json.loads(settings.audit_log.read_text().splitlines()[-1])
    assert last["event"] == "query_data" and last["status"] == "rejected" and last["args"] == {"sql": sql}


async def test_successful_call_is_audited_with_rows_and_timing(settings):
    async with Client(build_server(settings)) as client:
        await call(client, "query_data", {"sql": "SELECT * FROM fund"})
    entry = json.loads(settings.audit_log.read_text().splitlines()[-1])
    assert entry["status"] == "ok" and entry["rows"] == 3 and entry["duration_ms"] is not None


async def test_unknown_dataset_gives_a_clear_error(settings):
    async with Client(build_server(settings)) as client:
        result = await call(client, "describe_dataset", {"dataset": "secrets"})
        assert result.is_error and "restricted dataset" in result.content[0].text


async def test_search_documents_keyword_and_hybrid(semantic_settings, embedder):
    async with Client(build_server(semantic_settings)) as client:
        data = (await call(client, "search_documents", {"query": "leverage covenant breach"})).structured_content
        assert data["retrieval"] == "keyword"
    async with Client(build_server(semantic_settings, embedder)) as client:
        data = (await call(client, "search_documents",
                           {"query": "Who went over the agreed limit?", "top_k": 1})).structured_content
        assert data["retrieval"] == "hybrid"
        assert data["results"][0]["citation"]["file"] == "PC-II_Q2-2026_Quarterly_Report.pdf"
        status = (await call(client, "get_index_status")).structured_content
        assert status["semantic_ready"] is True


async def test_search_input_limits(settings):
    async with Client(build_server(settings)) as client:
        assert (await call(client, "search_documents", {"query": "  "})).is_error
        assert (await call(client, "search_documents", {"query": "x" * 1001})).is_error
        data = (await call(client, "search_documents", {"query": "fund", "top_k": 500})).structured_content
        assert data["result_count"] <= 10


async def test_missing_index_is_a_tool_error_not_a_crash(settings):
    settings.docs_db.unlink()
    async with Client(build_server(settings)) as client:
        result = await call(client, "search_documents", {"query": "covenant"})
        assert result.is_error and "portfolio-mcp ingest" in result.content[0].text
