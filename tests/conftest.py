from __future__ import annotations

import re
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from portfolio_mcp.config import Settings
from portfolio_mcp.rag.embeddings import normalize
from portfolio_mcp.rag.ingest import ingest
from portfolio_mcp.sample_data import seed

REPO_DOCUMENTS = Path(__file__).resolve().parents[1] / "data" / "documents"


@pytest.fixture
def anyio_backend():
    return "asyncio"


class ConceptEmbedder:
    """Deterministic stand-in for a real embedding model, for tests only.

    Each dimension is a 'concept' with several synonyms, so a paraphrase lands near the
    original text without sharing its words. Real semantic quality is measured in CI
    with a real model (see the eval job).
    """

    name = "test:concepts"
    CONCEPTS = [
        {"covenant", "ceiling", "limit", "breach", "breached", "exceeded", "leverage", "borrowing"},
        {"distribution", "distributions", "payout", "paid", "returned", "given"},
        {"stale", "old", "outdated", "frozen", "carried"},
        {"fx", "exchange", "currency", "conversion", "rate"},
        {"written", "marked", "down", "lower", "valued"},
        {"waiver", "forgiving", "fee", "charge"},
    ]

    def _vec(self, text: str) -> np.ndarray:
        words = set(re.findall(r"[a-z]+", text.lower()))
        v = np.array([len(words & c) for c in self.CONCEPTS], dtype=np.float32) + 1e-3
        return normalize(v)[0]

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """A fully built data directory: sample database + ingested documents (keyword index)."""
    docs = tmp_path / "documents"
    shutil.copytree(REPO_DOCUMENTS, docs)
    s = Settings(
        data_dir=tmp_path,
        portfolio_db=tmp_path / "portfolio.db",
        docs_db=tmp_path / "docs.db",
        documents_dir=docs,
        audit_log=tmp_path / "audit.log",
    )
    seed(s.portfolio_db)
    ingest(s.documents_dir, s.docs_db)
    return s


@pytest.fixture
def embedder() -> ConceptEmbedder:
    return ConceptEmbedder()


@pytest.fixture
def semantic_settings(settings: Settings, embedder: ConceptEmbedder) -> Settings:
    ingest(settings.documents_dir, settings.docs_db, embedder)
    return replace(settings)
