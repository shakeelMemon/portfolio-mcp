"""SQLite document store: documents, chunks, an FTS5 keyword index and chunk embeddings."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS document (
    doc_id      INTEGER PRIMARY KEY,
    file_name   TEXT UNIQUE NOT NULL,
    title       TEXT,
    fund_code   TEXT,
    pages       INTEGER,
    sha256      TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunk (
    chunk_id  INTEGER PRIMARY KEY,
    doc_id    INTEGER NOT NULL REFERENCES document(doc_id) ON DELETE CASCADE,
    page      INTEGER NOT NULL,
    chunk_no  INTEGER NOT NULL,
    text      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_chunk_doc ON chunk(doc_id);
-- Keyword index (BM25 ranking built into FTS5). Porter stemming: "breached" matches "breach".
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
    text, content='chunk', content_rowid='chunk_id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS chunk_ai AFTER INSERT ON chunk BEGIN
    INSERT INTO chunk_fts(rowid, text) VALUES (new.chunk_id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunk_ad AFTER DELETE ON chunk BEGIN
    INSERT INTO chunk_fts(chunk_fts, rowid, text) VALUES ('delete', old.chunk_id, old.text);
END;
-- One vector per chunk for the active embedding model (float32, L2-normalised).
CREATE TABLE IF NOT EXISTS chunk_embedding (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunk(chunk_id) ON DELETE CASCADE,
    model    TEXT NOT NULL,
    dim      INTEGER NOT NULL,
    vector   BLOB NOT NULL
);
"""


def open_writable(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")  # readers keep working during a nightly re-ingest
    _migrate(con)
    con.executescript(SCHEMA)
    con.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
    return con


def _migrate(con: sqlite3.Connection) -> None:
    """v1 (BM25 in Python, no FTS/meta tables) -> v2: rebuild from the PDFs on the next ingest."""
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "chunk" in tables and "meta" not in tables:
        con.executescript("DROP TABLE IF EXISTS chunk; DROP TABLE IF EXISTS document;")


def open_readonly(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"{db_path.name} not found. Run: portfolio-mcp ingest")
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con
