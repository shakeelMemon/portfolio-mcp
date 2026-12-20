#!/bin/sh
# Azure App Service (Linux, Python) startup command:  sh scripts/startup.sh
# App settings to configure: AUTH_MODE, MCP_API_TOKEN (Key Vault reference) or ENTRA_*, ALLOWED_HOSTS,
# PUBLIC_BASE_URL, TRUST_PROXY_HEADERS=true (App Service sits behind a front end that sets X-Forwarded-For).
set -e
pip install --no-cache-dir . >/dev/null
export DATA_DIR="${DATA_DIR:-/home/data}"
mkdir -p "$DATA_DIR"
[ -d "$DATA_DIR/documents" ] || cp -r data/documents "$DATA_DIR/documents"
exec sh scripts/entrypoint.sh
