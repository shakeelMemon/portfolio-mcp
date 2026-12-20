"""Embedding providers for semantic search.

All providers return L2-normalised float32 vectors, so cosine similarity is a dot product.

* FastEmbedEmbedder   local ONNX model (default BAAI/bge-small-en-v1.5, 384 dims), no external service.
* AzureOpenAIEmbedder Azure OpenAI deployment, authenticated with Entra ID (managed identity), no API key.

`build_embedder` returns None when EMBEDDINGS_PROVIDER=none; retrieval then runs keyword-only.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from portfolio_mcp.config import Settings

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str  # stored with the vectors; a change triggers re-embedding

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class FastEmbedEmbedder:
    def __init__(self, model: str) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise RuntimeError("EMBEDDINGS_PROVIDER=fastembed needs: pip install 'portfolio-mcp[semantic]'") from e
        self.name = f"fastembed:{model}"
        self._model = TextEmbedding(model)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return normalize(np.array(list(self._model.passage_embed(list(texts)))))

    def embed_query(self, text: str) -> np.ndarray:
        # query_embed adds the model's query instruction (BGE models are asymmetric).
        return normalize(np.array(list(self._model.query_embed([text]))))[0]


class AzureOpenAIEmbedder:
    """Azure OpenAI embeddings with keyless Entra ID auth (DefaultAzureCredential / managed identity)."""

    def __init__(self, endpoint: str, deployment: str, client: object | None = None) -> None:
        if not endpoint or not deployment:
            raise RuntimeError("EMBEDDINGS_PROVIDER=azure_openai needs AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_DEPLOYMENT")
        self.name = f"azure_openai:{deployment}"
        self._deployment = deployment
        if client is None:  # pragma: no cover - needs Azure
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider
            from openai import AzureOpenAI

            token_provider = get_bearer_token_provider(
                DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
            )
            client = AzureOpenAI(azure_endpoint=endpoint, azure_ad_token_provider=token_provider, api_version="2024-10-21")
        self._client = client

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), 64):  # stay well inside the per-request input limit
            response = self._client.embeddings.create(model=self._deployment, input=list(texts[start:start + 64]))
            vectors.extend(item.embedding for item in response.data)
        return normalize(np.array(vectors))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]


def build_embedder(settings: Settings) -> Embedder | None:
    if settings.embeddings_provider == "fastembed":
        return FastEmbedEmbedder(settings.embeddings_model)
    if settings.embeddings_provider == "azure_openai":
        return AzureOpenAIEmbedder(settings.azure_openai_endpoint, settings.azure_openai_deployment)
    return None
