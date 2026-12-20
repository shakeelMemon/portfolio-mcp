"""Retrieval evaluation against a labelled question set.

Metrics (each question has one correct file + page):
  Hit@1 / Hit@3  share of questions whose correct source is ranked 1st / in the top 3
  MRR            mean reciprocal rank of the first correct result (0 if not in the top k)

"paraphrase" questions deliberately avoid the documents' own words. Keyword search
misses many of them; that gap is what semantic and hybrid retrieval are for.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from portfolio_mcp.rag.embeddings import Embedder
from portfolio_mcp.rag.search import Mode, search

# (question, expected file, expected page, style)
EVAL_SET = [
    ("Which borrower breached its leverage covenant?", "PC-II_Q2-2026_Quarterly_Report.pdf", 2, "keyword"),
    ("What is the net IRR and TVPI of PE-IV?", "PE-IV_Q2-2026_Quarterly_Report.pdf", 1, "keyword"),
    ("Why was the port terminal valuation delayed?", "INF-I_Q3-2025_Quarterly_Report.pdf", 1, "keyword"),
    ("When must a NAV be flagged as stale?", "Valuation_Policy_2026.pdf", 1, "keyword"),
    ("Which FX rate is used to convert amounts to CAD?", "Valuation_Policy_2026.pdf", 2, "keyword"),
    ("What spread over CORRA do the loans pay?", "PC-II_Q2-2026_Quarterly_Report.pdf", 1, "keyword"),
    ("Which portfolio company was written down?", "PE-IV_Q2-2026_Quarterly_Report.pdf", 2, "keyword"),
    ("When does the USD 900,000 distribution settle?", "INF-I_Q3-2025_Quarterly_Report.pdf", 2, "keyword"),
    ("What happens if an administrator file gets loaded two times?", "Valuation_Policy_2026.pdf", 2, "paraphrase"),
    ("Is any debt investment currently not paying interest?", "PC-II_Q2-2026_Quarterly_Report.pdf", 2, "paraphrase"),
    ("How much money has the buyout fund given back to investors so far?", "PE-IV_Q2-2026_Quarterly_Report.pdf", 1, "paraphrase"),
    ("Who exceeded the borrowing ceiling agreed with lenders?", "PC-II_Q2-2026_Quarterly_Report.pdf", 2, "paraphrase"),
    ("Which holding got marked lower because fewer people visited?", "PE-IV_Q2-2026_Quarterly_Report.pdf", 2, "paraphrase"),
    # v2 additions: written from the documents' content, mostly avoiding their vocabulary
    ("How many businesses does the buyout vehicle own?", "PE-IV_Q2-2026_Quarterly_Report.pdf", 2, "paraphrase"),
    ("What did the lender charge for forgiving the ratio violation?", "PC-II_Q2-2026_Quarterly_Report.pdf", 2, "paraphrase"),
    ("Which clean power assets does the infrastructure vehicle hold?", "INF-I_Q3-2025_Quarterly_Report.pdf", 1, "paraphrase"),
    ("Why is the harbour asset's worth frozen at an old figure?", "INF-I_Q3-2025_Quarterly_Report.pdf", 1, "paraphrase"),
    ("Who receives the valuation results?", "Valuation_Policy_2026.pdf", 1, "paraphrase"),
    ("Is the private equity vehicle going to ask investors for more money this year?",
     "PE-IV_Q2-2026_Quarterly_Report.pdf", 2, "paraphrase"),
    ("How profitable are the credit fund's loans on average?", "PC-II_Q2-2026_Quarterly_Report.pdf", 1, "paraphrase"),
    ("What should happen when a currency conversion figure is unavailable?", "Valuation_Policy_2026.pdf", 2, "paraphrase"),
    ("Which company improved its earnings and got valued higher?", "PE-IV_Q2-2026_Quarterly_Report.pdf", 2, "paraphrase"),
    ("How large is the infrastructure fund?", "INF-I_Q3-2025_Quarterly_Report.pdf", 1, "paraphrase"),
    ("How many borrowers are on the watch list?", "PC-II_Q2-2026_Quarterly_Report.pdf", 2, "keyword"),
    ("When will the toll road payout reach investors?", "INF-I_Q3-2025_Quarterly_Report.pdf", 2, "paraphrase"),
]



def evaluate(db_path: Path, mode: Mode = "keyword", embedder: Embedder | None = None, top_k: int = 5,
             verbose: bool = False) -> dict[str, Any]:
    rows: list[tuple[str, int | None, str]] = []
    for question, file, page, style in EVAL_SET:
        results = search(question, db_path, top_k=top_k, embedder=embedder, mode=mode)
        rank = next(
            (r["rank"] for r in results if r["citation"]["file"] == file and r["citation"]["page"] == page), None
        )
        rows.append((style, rank, question))

    def hit(sub: list, k: int) -> float:
        return round(sum(1 for _, r, _ in sub if r and r <= k) / len(sub), 2)

    summary: dict[str, Any] = {
        "mode": mode,
        "questions": len(rows),
        "hit@1": hit(rows, 1),
        "hit@3": hit(rows, 3),
        "mrr": round(sum(1 / r for _, r, _ in rows if r) / len(rows), 2),
    }
    for style in ("keyword", "paraphrase"):
        summary[f"hit@3_{style}"] = hit([r for r in rows if r[0] == style], 3)
    if verbose:
        print(f"\n[{mode}]  {'style':11} {'rank':>4}  question")
        for style, rank, q in rows:
            print(f"{'':{len(mode) + 3}}{style:11} {rank if rank else '-':>4}  {q}")
    return summary
