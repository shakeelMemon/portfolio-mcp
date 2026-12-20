"""Settings, read once from environment variables (12-factor style).

Every setting has a safe default for local use. Hosted deployments set them as
app settings; secrets (MCP_API_TOKEN) come from Key Vault references.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

AuthMode = Literal["none", "token", "entra"]
EmbeddingsProvider = Literal["none", "fastembed", "azure_openai"]

# App roles (Entra ID) that gate the tools. Each tool needs one of them.
ROLE_DATA = "Portfolio.Data.Read"
ROLE_DOCUMENTS = "Portfolio.Documents.Read"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_bool(name: str, default: bool = False) -> bool:
    value = _env(name)
    return default if not value else value.lower() in ("1", "true", "yes", "on")


def _env_list(name: str) -> list[str]:
    return [v.strip() for v in _env(name).split(",") if v.strip()]


@dataclass(frozen=True)
class Settings:
    # Storage
    data_dir: Path = Path("data")
    portfolio_db: Path = Path("data/portfolio.db")
    docs_db: Path = Path("data/docs.db")
    documents_dir: Path = Path("data/documents")
    audit_log: Path = Path("data/audit.log")

    # Query governance
    max_rows: int = 200
    query_timeout_seconds: float = 5.0

    # HTTP hosting
    host: str = "127.0.0.1"
    port: int = 8000
    allowed_hosts: list[str] = field(default_factory=list)
    public_base_url: str = ""  # e.g. https://portfolio-mcp.azurewebsites.net (needed for Entra metadata)
    rate_limit_per_minute: int = 60
    trust_proxy_headers: bool = False  # only trust X-Forwarded-For behind a known proxy (Azure front end)

    # Authentication
    auth_mode: AuthMode = "none"
    api_token: str = ""
    entra_tenant_id: str = ""
    entra_audience: str = ""  # Application ID URI or client ID of the server's app registration

    # Retrieval
    embeddings_provider: EmbeddingsProvider = "none"
    embeddings_model: str = "BAAI/bge-small-en-v1.5"
    azure_openai_endpoint: str = ""
    azure_openai_deployment: str = ""
    rrf_k: int = 60  # Reciprocal Rank Fusion constant

    log_level: str = "INFO"

    @property
    def is_local_bind(self) -> bool:
        return self.host in ("127.0.0.1", "localhost", "::1")

    def validate_for_http(self) -> None:
        """Refuse unsafe hosted configurations at startup (fail closed)."""
        if self.auth_mode == "none" and not self.is_local_bind:
            raise SystemExit("Refusing to start: AUTH_MODE=none is only allowed on localhost.")
        if self.auth_mode == "token":
            if not self.api_token:
                raise SystemExit("Refusing to start: AUTH_MODE=token needs MCP_API_TOKEN.")
            if self.api_token.startswith("@Microsoft.KeyVault"):
                raise SystemExit(
                    "Refusing to start: the Key Vault reference for MCP_API_TOKEN did not resolve. "
                    "Check the app's managed identity and its 'Key Vault Secrets User' role."
                )
            if len(self.api_token) < 32:
                raise SystemExit("Refusing to start: MCP_API_TOKEN must be at least 32 characters.")
        if self.auth_mode == "entra":
            missing = [n for n, v in (("ENTRA_TENANT_ID", self.entra_tenant_id),
                                       ("ENTRA_AUDIENCE", self.entra_audience),
                                       ("PUBLIC_BASE_URL", self.public_base_url)) if not v]
            if missing:
                raise SystemExit(f"Refusing to start: AUTH_MODE=entra needs {', '.join(missing)}.")


def load_settings() -> Settings:
    data_dir = Path(_env("DATA_DIR", "data"))
    token = _env("MCP_API_TOKEN")
    # Backward compatible: a token on its own still means token auth.
    auth_mode = _env("AUTH_MODE") or ("token" if token else "none")
    if auth_mode not in ("none", "token", "entra"):
        raise SystemExit(f"Invalid AUTH_MODE '{auth_mode}'. Use none, token or entra.")
    provider = _env("EMBEDDINGS_PROVIDER", "none")
    if provider not in ("none", "fastembed", "azure_openai"):
        raise SystemExit(f"Invalid EMBEDDINGS_PROVIDER '{provider}'. Use none, fastembed or azure_openai.")

    return Settings(
        data_dir=data_dir,
        portfolio_db=Path(_env("PORTFOLIO_DB", str(data_dir / "portfolio.db"))),
        docs_db=Path(_env("DOCS_DB", str(data_dir / "docs.db"))),
        documents_dir=Path(_env("DOCUMENTS_DIR", str(data_dir / "documents"))),
        audit_log=Path(_env("AUDIT_LOG", str(data_dir / "audit.log"))),
        max_rows=int(_env("MAX_ROWS", "200")),
        query_timeout_seconds=float(_env("QUERY_TIMEOUT_SECONDS", "5")),
        host=_env("HOST", "127.0.0.1"),
        port=int(_env("PORT", "8000")),
        allowed_hosts=_env_list("ALLOWED_HOSTS"),
        public_base_url=_env("PUBLIC_BASE_URL").rstrip("/"),
        rate_limit_per_minute=int(_env("RATE_LIMIT_PER_MINUTE", "60")),
        trust_proxy_headers=_env_bool("TRUST_PROXY_HEADERS"),
        auth_mode=auth_mode,  # type: ignore[arg-type]
        api_token=token,
        entra_tenant_id=_env("ENTRA_TENANT_ID"),
        entra_audience=_env("ENTRA_AUDIENCE"),
        embeddings_provider=provider,  # type: ignore[arg-type]
        embeddings_model=_env("EMBEDDINGS_MODEL", "BAAI/bge-small-en-v1.5"),
        azure_openai_endpoint=_env("AZURE_OPENAI_ENDPOINT"),
        azure_openai_deployment=_env("AZURE_OPENAI_DEPLOYMENT"),
        rrf_k=int(_env("RRF_K", "60")),
        log_level=_env("LOG_LEVEL", "INFO").upper(),
    )
