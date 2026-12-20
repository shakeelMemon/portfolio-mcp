"""Governed, read-only access to the portfolio database.

Defence in depth for AI-written SQL:
  1. the database file is opened read-only (mode=ro)
  2. a SQLite authorizer allows only SELECTs that read allow-listed tables
  3. one statement per call, SELECT/WITH only
  4. a row cap and a wall-clock timeout on every query
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError

# Only these datasets are visible to the AI, each with a business description.
ALLOWED_DATASETS: dict[str, str] = {
    "fund": "One row per fund: code, name, asset class, vintage year, base currency.",
    "cashflow": "Contributions (negative) and distributions (positive) per fund, "
    "in local currency and CAD, with the fund-administrator source file.",
    "nav_snapshot": "Net asset value per fund per as-of date, in local currency and CAD.",
}


def _authorizer(action: int, arg1: str | None, arg2: str | None, db: str | None, trigger: str | None) -> int:
    """SQLite authorizer: allow only SELECTs that read allow-listed tables."""
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        return sqlite3.SQLITE_OK if arg1 in ALLOWED_DATASETS else sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY  # INSERT, UPDATE, DELETE, DROP, PRAGMA, ATTACH ...


def connect(db_path: Path, governed: bool = True) -> sqlite3.Connection:
    """Open the portfolio database read-only. `governed=False` is for trusted, server-written SQL only."""
    if not db_path.exists():
        raise ToolError(f"{db_path.name} not found. Run: portfolio-mcp seed")
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    if governed:
        con.set_authorizer(_authorizer)
    return con


def check_dataset(name: str) -> None:
    if name not in ALLOWED_DATASETS:
        raise ToolError(f"Unknown or restricted dataset '{name}'. Allowed: {', '.join(ALLOWED_DATASETS)}")


def fetch(cur: sqlite3.Cursor, limit: int) -> list[dict[str, Any]]:
    return [dict(r) for r in cur.fetchmany(limit)]


def validate_select(sql: str) -> str:
    """Cheap pre-checks for a clear error message; the authorizer is the real enforcement."""
    stripped = sql.strip().rstrip(";").strip()
    if not stripped:
        raise ToolError("SQL must not be empty.")
    if ";" in stripped:
        raise ToolError("Only one SQL statement is allowed.")
    if not stripped.lower().startswith(("select", "with")):
        raise ToolError("Only SELECT queries are allowed.")
    return stripped


class QueryTimeout(Exception):
    pass


def run_select(db_path: Path, sql: str, max_rows: int, timeout_seconds: float) -> tuple[list[dict[str, Any]], bool]:
    """Run one governed SELECT. Returns (rows, truncated)."""
    statement = validate_select(sql)
    with connect(db_path) as con:
        # SQLite calls the handler every 10,000 VM steps; returning 1 cancels the query.
        deadline = time.monotonic() + timeout_seconds
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        try:
            rows = fetch(con.execute(statement), max_rows + 1)
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e):
                raise QueryTimeout(timeout_seconds) from e
            raise
    return rows[:max_rows], len(rows) > max_rows
