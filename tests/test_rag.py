import shutil

import pytest

from portfolio_mcp.rag.ingest import chunk_page, ingest
from portfolio_mcp.rag.search import fts_query, index_status, list_documents, search


def test_chunking_respects_max_size_and_sentence_ends():
    text = ("Alpha sentence one. " * 60).strip()
    chunks = chunk_page(text, max_chars=200)
    assert all(len(c) <= 200 for c in chunks)
    assert all(c.endswith(".") for c in chunks)
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_ingest_is_idempotent(settings):
    stats = ingest(settings.documents_dir, settings.docs_db)
    assert stats == {"added": 0, "updated": 0, "skipped": 4, "removed": 0, "chunks": 0, "embedded": 0}


def test_changed_file_is_reindexed_and_old_text_is_gone(settings):
    src = settings.documents_dir / "Valuation_Policy_2026.pdf"
    target = settings.documents_dir / "PC-II_Q2-2026_Quarterly_Report.pdf"
    shutil.copy(src, target)  # the PC-II report's content changes
    stats = ingest(settings.documents_dir, settings.docs_db)
    assert stats["updated"] == 1
    hits = search("Northern Fabrication leverage covenant", settings.docs_db, top_k=5)
    assert all("Northern Fabrication" not in h["text"] for h in hits)  # FTS index has no stale rows


def test_deleted_file_is_removed_from_index(settings):
    (settings.documents_dir / "INF-I_Q3-2025_Quarterly_Report.pdf").unlink()
    assert ingest(settings.documents_dir, settings.docs_db)["removed"] == 1
    assert "INF-I_Q3-2025_Quarterly_Report.pdf" not in {d["file_name"] for d in list_documents(settings.docs_db)}
    assert search("port terminal valuation", settings.docs_db, fund_code="INF-I") == []


def test_keyword_search_returns_citations(settings):
    top = search("Which borrower breached its leverage covenant?", settings.docs_db, top_k=1)[0]
    assert top["citation"] == {"file": "PC-II_Q2-2026_Quarterly_Report.pdf", "page": 2,
                               "title": "Lakeshore Private Credit II - Q2 2026 Quarterly Report", "fund_code": "PC-II"}
    assert top["matched_by"] == ["keyword"]


def test_stemming_matches_word_forms(settings):
    # "borrowing" matches "borrower" through Porter stemming
    top = search("borrowing", settings.docs_db, top_k=1)[0]
    assert top["citation"]["fund_code"] == "PC-II"


def test_fund_filter(settings):
    hits = search("valuation", settings.docs_db, top_k=10, fund_code="INF-I")
    assert hits and {h["citation"]["fund_code"] for h in hits} == {"INF-I"}


@pytest.mark.parametrize("query", ['"unbalanced', "NEAR(a b)", "covenant OR", "col:text", "*", "a AND NOT b", "-"])
def test_fts_operators_cannot_be_injected(settings, query):
    search(query, settings.docs_db)  # must not raise an FTS5 syntax error


def test_fts_query_quotes_terms():
    assert fts_query('leverage "covenant" OR x') == '"leverage" OR "covenant" OR "x"'
    assert fts_query("the of and") is None


def test_hybrid_finds_paraphrase_that_keyword_misses(semantic_settings, embedder):
    query = "Who went over the agreed limit?"
    keyword = search(query, semantic_settings.docs_db, top_k=3, mode="keyword")
    hybrid = search(query, semantic_settings.docs_db, top_k=3, embedder=embedder, mode="hybrid")
    target = ("PC-II_Q2-2026_Quarterly_Report.pdf", 2)
    assert target not in {(h["citation"]["file"], h["citation"]["page"]) for h in keyword}
    assert (hybrid[0]["citation"]["file"], hybrid[0]["citation"]["page"]) == target
    assert "semantic" in hybrid[0]["matched_by"]


def test_rrf_rewards_agreement_between_retrievers(semantic_settings, embedder):
    hits = search("leverage covenant breached", semantic_settings.docs_db, top_k=5, embedder=embedder)
    assert hits[0]["matched_by"] == ["keyword", "semantic"]
    assert hits[0]["score"] == pytest.approx(2 / 61, rel=1e-3)  # rank 1 in both: 1/61 + 1/61


def test_hybrid_without_embedder_falls_back_to_keyword(settings):
    assert search("leverage covenant", settings.docs_db, mode="hybrid")[0]["matched_by"] == ["keyword"]
    with pytest.raises(ValueError):
        search("leverage covenant", settings.docs_db, mode="semantic")


def test_model_change_reembeds(semantic_settings, embedder):
    assert index_status(semantic_settings.docs_db, embedder)["semantic_ready"] is True

    class Other(type(embedder)):
        name = "test:other-model"

    other = Other()
    assert index_status(semantic_settings.docs_db, other)["semantic_ready"] is False
    stats = ingest(semantic_settings.documents_dir, semantic_settings.docs_db, other)
    assert stats["embedded"] == 15
    assert index_status(semantic_settings.docs_db, other)["semantic_ready"] is True
