"""Retrieval: embed a query and fetch the most relevant chunks from Qdrant."""

from __future__ import annotations

import logging

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.embeddings import VoyageEmbedder
from enterprise_rag.models import RetrievedChunk
from enterprise_rag.vectorstore import QdrantVectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """Embed a query and return the top-k most similar chunks."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: VoyageEmbedder | None = None,
        store: QdrantVectorStore | None = None,
    ):
        self._settings = settings or get_settings()
        self._embedder = embedder or VoyageEmbedder(self._settings)
        self._store = store or QdrantVectorStore(self._settings)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        query = query.strip()
        if not query:
            return []
        k = top_k or self._settings.top_k
        query_vector = self._embedder.embed_query(query)
        results = self._store.search(query_vector, top_k=k)
        logger.info("Retrieved %d chunks for query (k=%d)", len(results), k)
        return results
