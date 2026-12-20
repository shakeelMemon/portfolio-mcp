"""Hybrid retrieval: FTS5 BM25 keyword search + embedding similarity, fused with Reciprocal Rank Fusion.

Why hybrid: keyword search is precise on exact terms (fund codes, "CORRA", "TVPI") but misses
paraphrases ("borrowing ceiling" vs "leverage covenant"); embeddings catch meaning but can miss
rare exact tokens. RRF combines the two rankings without having to calibrate their scores.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from portfolio_mcp.rag.embeddings import Embedder
from portfolio_mcp.rag.store import open_readonly

Mode = Literal["keyword", "semantic", "hybrid"]

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with "
    "what which who how when why does did do any so far".split()
)
CANDIDATES = 50  # per retriever, before fusion


def query_terms(query: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in STOPWORDS]


def fts_query(query: str) -> str | None:
    """Build a safe FTS5 MATCH expression: each term quoted (no operator injection), OR-ed."""
    terms = list(dict.fromkeys(query_terms(query)))
    return " OR ".join(f'"{t}"' for t in terms) if terms else None


@dataclass
class Hit:
    chunk_id: int
    keyword_rank: int | None = None
    semantic_rank: int | None = None
    score: float = 0.0


def _keyword(con, query: str, fund_code: str | None) -> list[int]:
    match = fts_query(query)
    if match is None:
        return []
    sql = (
        "SELECT c.chunk_id FROM chunk_fts f JOIN chunk c ON c.chunk_id = f.rowid "
        "JOIN document d USING (doc_id) WHERE chunk_fts MATCH ?"
    )
    params: list[Any] = [match]
    if fund_code:
        sql += " AND d.fund_code = ?"
        params.append(fund_code)
    sql += " ORDER BY bm25(chunk_fts) LIMIT ?"
    params.append(CANDIDATES)
    return [r[0] for r in con.execute(sql, params)]


def _semantic(con, query: str, fund_code: str | None, embedder: Embedder) -> list[int]:
    sql = (
        "SELECT e.chunk_id, e.dim, e.vector FROM chunk_embedding e JOIN chunk c USING (chunk_id) "
        "JOIN document d USING (doc_id) WHERE e.model = ?"
    )
    params: list[Any] = [embedder.name]
    if fund_code:
        sql += " AND d.fund_code = ?"
        params.append(fund_code)
    rows = con.execute(sql, params).fetchall()
    if not rows:
        return []
    ids = np.array([r[0] for r in rows])
    matrix = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float32).reshape(len(rows), rows[0][1])
    sims = matrix @ embedder.embed_query(query)
    order = np.argsort(-sims)[:CANDIDATES]
    return [int(ids[i]) for i in order]


def index_status(db_path: Path, embedder: Embedder | None) -> dict[str, Any]:
    with open_readonly(db_path) as con:
        chunks = con.execute("SELECT COUNT(*) FROM chunk").fetchone()[0]
        vectors = (
            con.execute("SELECT COUNT(*) FROM chunk_embedding WHERE model = ?", (embedder.name,)).fetchone()[0]
            if embedder else 0
        )
    return {
        "chunks": chunks,
        "embedding_model": embedder.name if embedder else None,
        "embedded_chunks": vectors,
        "semantic_ready": bool(embedder) and chunks > 0 and vectors == chunks,
    }


def search(
    query: str,
    db_path: Path,
    *,
    top_k: int = 5,
    fund_code: str | None = None,
    embedder: Embedder | None = None,
    mode: Mode = "hybrid",
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Return ranked passages with citations. Falls back to keyword search when no embedder is configured."""
    if mode in ("semantic", "hybrid") and embedder is None:
        if mode == "semantic":
            raise ValueError("Semantic search needs an embedding provider (EMBEDDINGS_PROVIDER).")
        mode = "keyword"

    with open_readonly(db_path) as con:
        hits: dict[int, Hit] = {}
        if mode in ("keyword", "hybrid"):
            for rank, cid in enumerate(_keyword(con, query, fund_code), start=1):
                hits.setdefault(cid, Hit(cid)).keyword_rank = rank
        if mode in ("semantic", "hybrid"):
            for rank, cid in enumerate(_semantic(con, query, fund_code, embedder), start=1):  # type: ignore[arg-type]
                hits.setdefault(cid, Hit(cid)).semantic_rank = rank

        for h in hits.values():  # Reciprocal Rank Fusion: sum of 1 / (k + rank) over retrievers
            h.score = sum(1 / (rrf_k + r) for r in (h.keyword_rank, h.semantic_rank) if r is not None)
        ranked = sorted(hits.values(), key=lambda h: (-h.score, h.chunk_id))[:top_k]
        if not ranked:
            return []

        placeholders = ",".join("?" * len(ranked))
        details = {
            r["chunk_id"]: r
            for r in con.execute(
                f"SELECT c.chunk_id, c.page, c.text, d.file_name, d.title, d.fund_code "
                f"FROM chunk c JOIN document d USING (doc_id) WHERE c.chunk_id IN ({placeholders})",
                [h.chunk_id for h in ranked],
            )
        }

    results = []
    for i, h in enumerate(ranked, start=1):
        r = details[h.chunk_id]
        results.append({
            "rank": i,
            "score": round(h.score, 5),
            "matched_by": [name for name, rank in (("keyword", h.keyword_rank), ("semantic", h.semantic_rank))
                           if rank is not None],
            "text": r["text"],
            "citation": {"file": r["file_name"], "page": r["page"], "title": r["title"], "fund_code": r["fund_code"]},
        })
    return results


def list_documents(db_path: Path) -> list[dict[str, Any]]:
    with open_readonly(db_path) as con:
        return [
            dict(r)
            for r in con.execute(
                "SELECT d.file_name, d.title, d.fund_code, d.pages, d.ingested_at, COUNT(c.chunk_id) AS chunks "
                "FROM document d LEFT JOIN chunk c USING (doc_id) GROUP BY d.doc_id ORDER BY d.file_name"
            )
        ]
