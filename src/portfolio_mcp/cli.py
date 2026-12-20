"""Command line: portfolio-mcp <command>

  seed     create the sample portfolio database
  docs     regenerate the sample PDFs (needs the 'dev' extra)
  ingest   index the PDFs (keyword index, plus embeddings when configured)
  eval     score retrieval quality; --min-hit3 makes it a quality gate for CI
  serve    run the MCP server over stdio (default) or Streamable HTTP (--http)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from portfolio_mcp import __version__
from portfolio_mcp.config import load_settings
from portfolio_mcp.observability import configure_logging

log = logging.getLogger("portfolio_mcp")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="portfolio-mcp", description="Portfolio Data MCP server")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("seed", help="create the sample portfolio database")
    sub.add_parser("docs", help="regenerate the sample PDFs")
    sub.add_parser("ingest", help="index the documents")
    ev = sub.add_parser("eval", help="evaluate retrieval quality")
    ev.add_argument("--mode", choices=["keyword", "semantic", "hybrid", "all"], default="all")
    ev.add_argument("--min-hit3", type=float, default=None, help="fail if the best mode's Hit@3 is below this")
    ev.add_argument("--json", dest="json_out", default=None, help="write the summaries to this JSON file")
    ev.add_argument("-v", "--verbose", action="store_true", help="show the rank of every question")
    srv = sub.add_parser("serve", help="run the MCP server")
    srv.add_argument("--http", action="store_true", help="Streamable HTTP instead of stdio")
    args = parser.parse_args(argv)

    settings = load_settings()
    configure_logging(settings.log_level)

    if args.command == "seed":
        from portfolio_mcp.sample_data import seed

        seed(settings.portfolio_db)
        print(f"Created {settings.portfolio_db}")
        return 0

    if args.command == "docs":
        from portfolio_mcp.sample_documents import build

        for path in build(settings.documents_dir):
            print(f"Created {path}")
        return 0

    from portfolio_mcp.rag.embeddings import build_embedder

    embedder = build_embedder(settings)

    if args.command == "ingest":
        from portfolio_mcp.rag.ingest import ingest
        from portfolio_mcp.rag.search import list_documents

        stats = ingest(settings.documents_dir, settings.docs_db, embedder)
        print(f"Added {stats['added']}, updated {stats['updated']}, skipped {stats['skipped']} (unchanged), "
              f"removed {stats['removed']}; {stats['chunks']} new chunks, {stats['embedded']} embedded "
              f"({embedder.name if embedder else 'keyword-only: EMBEDDINGS_PROVIDER=none'}).")
        for d in list_documents(settings.docs_db):
            print(f"  {d['file_name']:40} fund={d['fund_code'] or '-':6} pages={d['pages']} chunks={d['chunks']}")
        return 0

    if args.command == "eval":
        from portfolio_mcp.evaluation import evaluate

        modes = ["keyword", "semantic", "hybrid"] if args.mode == "all" else [args.mode]
        if embedder is None:
            skipped = [m for m in modes if m != "keyword"]
            modes = [m for m in modes if m == "keyword"]
            if skipped:
                print(f"Skipping {', '.join(skipped)}: set EMBEDDINGS_PROVIDER to evaluate them.")
        summaries = [evaluate(settings.docs_db, m, embedder, verbose=args.verbose) for m in modes]  # type: ignore[arg-type]

        cols = ["mode", "hit@1", "hit@3", "mrr", "hit@3_keyword", "hit@3_paraphrase"]
        print("\n" + " | ".join(f"{c:>16}" for c in cols))
        for s in summaries:
            print(" | ".join(f"{s[c]!s:>16}" for c in cols))
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(summaries, f, indent=2)
        if args.min_hit3 is not None:
            best = max(s["hit@3"] for s in summaries)
            if best < args.min_hit3:
                print(f"\nQUALITY GATE FAILED: best Hit@3 {best} < {args.min_hit3}")
                return 1
            print(f"\nQuality gate passed: best Hit@3 {best} >= {args.min_hit3}")
        return 0

    # serve
    from portfolio_mcp.server import build_server

    mcp = build_server(settings, embedder)
    if args.http:
        import uvicorn

        from portfolio_mcp.http_app import build_http_app

        app = build_http_app(mcp, settings, embedder)
        log.info("starting HTTP server", extra={"extra_fields": {
            "host": settings.host, "port": settings.port, "auth_mode": settings.auth_mode,
            "retrieval": embedder.name if embedder else "keyword"}})
        uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning",
                    proxy_headers=settings.trust_proxy_headers)
    else:
        mcp.run()  # stdio
    return 0


if __name__ == "__main__":
    sys.exit(main())
