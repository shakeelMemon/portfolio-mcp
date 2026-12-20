import sqlite3

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from portfolio_mcp.governance import QueryTimeout, run_select, validate_select


def test_select_is_allowed(settings):
    rows, truncated = run_select(settings.portfolio_db, "SELECT fund_code FROM fund ORDER BY 1", 200, 5)
    assert [r["fund_code"] for r in rows] == ["INF-I", "PC-II", "PE-IV"]
    assert truncated is False


def test_with_clause_is_allowed(settings):
    rows, _ = run_select(settings.portfolio_db, "WITH x AS (SELECT * FROM cashflow) SELECT COUNT(*) n FROM x", 200, 5)
    assert rows == [{"n": 8}]


@pytest.mark.parametrize("sql, message", [
    ("DELETE FROM cashflow", "Only SELECT"),
    ("SELECT 1; DROP TABLE fund", "one SQL statement"),
    ("", "must not be empty"),
    ("   ;  ", "must not be empty"),
])
def test_prechecks_reject(sql, message):
    with pytest.raises(ToolError, match=message):
        validate_select(sql)


@pytest.mark.parametrize("sql", [
    "SELECT * FROM sqlite_master",                       # system table
    "SELECT * FROM fund f JOIN sqlite_schema s",         # system table via join
    "WITH t AS (SELECT * FROM sqlite_master) SELECT * FROM t",
])
def test_authorizer_blocks_non_allowlisted_tables(settings, sql):
    with pytest.raises(sqlite3.DatabaseError):
        run_select(settings.portfolio_db, sql, 200, 5)


def test_database_is_read_only_even_without_prechecks(settings):
    from portfolio_mcp.governance import connect

    with connect(settings.portfolio_db) as con, pytest.raises(sqlite3.DatabaseError):
        con.execute("UPDATE fund SET fund_name = 'x'")


def test_row_cap_truncates(settings):
    rows, truncated = run_select(settings.portfolio_db, "SELECT * FROM cashflow", 3, 5)
    assert len(rows) == 3 and truncated is True


def test_slow_query_is_cancelled(settings):
    # 8^10 rows: an expensive AI-written cross join on an allowed table
    heavy = "SELECT COUNT(*) FROM " + ", ".join(f"cashflow c{i}" for i in range(10))
    with pytest.raises(QueryTimeout):
        run_select(settings.portfolio_db, heavy, 200, 0.2)


def test_recursive_ctes_are_blocked(settings):
    # The authorizer cannot tell a CTE name from a table name, so recursion stays off (fail closed).
    with pytest.raises(sqlite3.DatabaseError):
        run_select(settings.portfolio_db, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n "
                   "WHERE i < 3) SELECT * FROM n", 200, 5)
