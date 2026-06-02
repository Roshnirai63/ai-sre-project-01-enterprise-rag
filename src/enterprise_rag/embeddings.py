"""Voyage AI embedding client.

Wraps the Voyage SDK with batching and a clean interface. Generation uses
Claude (see Phase 2); embeddings use Voyage, Anthropic's recommended
embeddings partner.
"""

from __future__ import annotations

import logging

from enterprise_rag.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Voyage accepts up to 128 inputs per embed call.
_MAX_BATCH = 128


class VoyageEmbedder:
    """Embed documents and queries via Voyage AI."""

    def __init__(self, settings: Settings | None = None, client: object | None = None):
        self._settings = settings or get_settings()
        self._client = client  # injectable for tests

    @property
    def client(self):
        if self._client is None:
            import voyageai

            if not self._settings.voyage_api_key:
                raise RuntimeError("VOYAGE_API_KEY is not set")
            self._client = voyageai.Client(api_key=self._settings.voyage_api_key)
        return self._client

    @property
    def dimension(self) -> int:
        return self._settings.embedding_dimension

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), _MAX_BATCH):
            batch = texts[i : i + _MAX_BATCH]
            result = self.client.embed(
                batch,
                model=self._settings.embedding_model,
                input_type=input_type,
            )
            vectors.extend(result.embeddings)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document chunks for storage."""
        if not texts:
            return []
        logger.info("Embedding %d document chunks", len(texts))
        return self._embed(texts, input_type="document")

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        return self._embed([text], input_type="query")[0]
