#!/bin/sh
# Container / App Service start-up: build the sample database and the document index, then serve HTTP.
# Ingest is incremental, so restarts only re-index PDFs that changed.
set -e
portfolio-mcp seed
portfolio-mcp ingest
exec portfolio-mcp serve --http
