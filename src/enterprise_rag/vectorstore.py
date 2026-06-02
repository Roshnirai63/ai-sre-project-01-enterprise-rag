"""Qdrant vector store wrapper.

Owns collection lifecycle, upserts (Phase 1), and similarity search (Phase 2).
Search is exposed for the retriever; query/generation live in rag.py.
"""

from __future__ import annotations

import logging

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.models import Chunk, RetrievedChunk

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

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return the ``top_k`` most similar chunks to ``query_vector``."""
        hits = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        ).points

        results: list[RetrievedChunk] = []
        for hit in hits:
            payload = dict(hit.payload or {})
            text = payload.pop("text", "")
            source = payload.pop("source", "unknown")
            chunk_index = int(payload.pop("chunk_index", 0))
            results.append(
                RetrievedChunk(
                    id=str(hit.id),
                    score=float(hit.score),
                    source=source,
                    chunk_index=chunk_index,
                    text=text,
                    metadata={k: str(v) for k, v in payload.items()},
                )
            )
        return results
