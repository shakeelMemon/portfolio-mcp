"""Document ingestion: PDF -> page text -> paragraph chunks -> FTS5 index + embeddings.

* Idempotent: each file is hashed (SHA-256); unchanged files are skipped, changed files re-chunked.
* Deleted files are removed from the index, so retired documents can no longer be cited.
* Every chunk keeps its file and page, so answers can cite sources.
* If the embedding model changes, missing vectors are (re)computed without re-reading PDFs.
"""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pypdf import PdfReader

from portfolio_mcp.rag.embeddings import Embedder
from portfolio_mcp.rag.store import open_writable

log = logging.getLogger(__name__)

MAX_CHUNK_CHARS = 700
FUND_CODE = re.compile(r"\b(PE-IV|PC-II|INF-I)\b")


def chunk_page(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split a page into paragraph-sized chunks of at most max_chars, cutting at sentence ends."""
    text = re.sub(r"[ \t]+", " ", text)
    # pypdf returns wrapped lines; rebuild paragraphs from blank lines and sentence ends.
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|(?<=\.)\n(?=[A-Z][a-z-]+\.)", text) if p.strip()]
    chunks: list[str] = []
    for p in paragraphs:
        p = p.replace("\n", " ")
        while len(p) > max_chars:
            cut = p.rfind(". ", 0, max_chars) + 1 or max_chars
            chunks.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            chunks.append(p)
    return chunks


def ingest(documents_dir: Path, db_path: Path, embedder: Embedder | None = None) -> dict[str, int]:
    """Ingest every PDF in documents_dir. Returns counts of added/updated/skipped/removed files."""
    con = open_writable(db_path)
    stats = {"added": 0, "updated": 0, "skipped": 0, "removed": 0, "chunks": 0, "embedded": 0}
    pdfs = sorted(documents_dir.glob("*.pdf"))

    with con:
        present = {p.name for p in pdfs}
        for doc_id, name in con.execute("SELECT doc_id, file_name FROM document").fetchall():
            if name not in present:
                con.execute("DELETE FROM document WHERE doc_id = ?", (doc_id,))
                stats["removed"] += 1
                log.info("removed retired document", extra={"extra_fields": {"file": name}})

        for pdf in pdfs:
            digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
            row = con.execute("SELECT doc_id, sha256 FROM document WHERE file_name = ?", (pdf.name,)).fetchone()
            if row and row[1] == digest:
                stats["skipped"] += 1
                continue

            reader = PdfReader(pdf)
            pages = [page.extract_text() or "" for page in reader.pages]
            title = (reader.metadata.title if reader.metadata else None) or pdf.stem
            fund = FUND_CODE.search(pdf.name) or FUND_CODE.search(" ".join(pages))

            if row:
                con.execute("DELETE FROM document WHERE doc_id = ?", (row[0],))
                stats["updated"] += 1
            else:
                stats["added"] += 1
            doc_id = con.execute(
                "INSERT INTO document (file_name, title, fund_code, pages, sha256, ingested_at) VALUES (?,?,?,?,?,?)",
                (pdf.name, title, fund.group(1) if fund else None, len(pages), digest,
                 datetime.now(UTC).isoformat(timespec="seconds")),
            ).lastrowid

            for page_no, text in enumerate(pages, start=1):
                for chunk_no, chunk in enumerate(chunk_page(text), start=1):
                    if chunk.strip() == title.strip():
                        continue  # skip the bare title line
                    con.execute(
                        "INSERT INTO chunk (doc_id, page, chunk_no, text) VALUES (?,?,?,?)",
                        (doc_id, page_no, chunk_no, chunk),
                    )
                    stats["chunks"] += 1

        if embedder is not None:
            stats["embedded"] = _embed_missing(con, embedder)
            con.execute("INSERT OR REPLACE INTO meta VALUES ('embedding_model', ?)", (embedder.name,))

    con.close()
    return stats


def _embed_missing(con, embedder: Embedder) -> int:
    """Embed chunks that have no vector for the active model (new chunks, or after a model change)."""
    con.execute("DELETE FROM chunk_embedding WHERE model <> ?", (embedder.name,))
    todo = con.execute(
        "SELECT c.chunk_id, d.title, c.text FROM chunk c JOIN document d USING (doc_id) "
        "LEFT JOIN chunk_embedding e USING (chunk_id) WHERE e.chunk_id IS NULL ORDER BY c.chunk_id"
    ).fetchall()
    if not todo:
        return 0
    # Prefix the document title: a short chunk ("Outlook. ...") is ambiguous without it.
    vectors = embedder.embed_documents([f"{title}\n{text}" for _, title, text in todo])
    con.executemany(
        "INSERT INTO chunk_embedding (chunk_id, model, dim, vector) VALUES (?,?,?,?)",
        [(cid, embedder.name, vectors.shape[1], np.asarray(v, dtype=np.float32).tobytes())
         for (cid, _, _), v in zip(todo, vectors, strict=True)],
    )
    return len(todo)
