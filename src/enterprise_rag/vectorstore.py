"""Qdrant vector store wrapper.

Owns collection lifecycle and upserts in Phase 1. Search is added in Phase 2.
"""

from __future__ import annotations

import logging

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.models import Chunk

logger = logging.getLogger(__name__)


class QdrantVectorStore:
    """Thin wrapper over qdrant-client for the RAG collection."""

    def __init__(self, settings: Settings | None = None, client: object | None = None):
        self._settings = settings or get_settings()
        self._client = client  # injectable for tests

    @property
    def client(self):
        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(
                url=self._settings.qdrant_url,
                api_key=self._settings.qdrant_api_key or None,
            )
        return self._client

    @property
    def collection(self) -> str:
        return self._settings.qdrant_collection

    def ensure_collection(self) -> None:
        """Create the collection if it does not already exist."""
        from qdrant_client.models import Distance, VectorParams

        if self.client.collection_exists(self.collection):
            return
        logger.info(
            "Creating Qdrant collection '%s' (dim=%d, cosine)",
            self.collection,
            self._settings.embedding_dimension,
        )
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(
                size=self._settings.embedding_dimension,
                distance=Distance.COSINE,
            ),
        )

    def upsert_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        """Upsert chunks with their embedding vectors. Returns count upserted."""
        if len(chunks) != len(vectors):
            raise ValueError(f"chunks/vectors length mismatch: {len(chunks)} != {len(vectors)}")
        if not chunks:
            return 0

        from qdrant_client.models import PointStruct

        points = [
            PointStruct(id=chunk.id, vector=vector, payload=chunk.payload())
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(collection_name=self.collection, points=points)
        logger.info("Upserted %d points into '%s'", len(points), self.collection)
        return len(points)
