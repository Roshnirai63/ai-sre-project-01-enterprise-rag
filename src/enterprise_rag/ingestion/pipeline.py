"""Ingestion orchestration: load → chunk → embed → upsert."""

from __future__ import annotations

import logging
from pathlib import Path

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.embeddings import VoyageEmbedder
from enterprise_rag.ingestion.chunker import chunk_document
from enterprise_rag.ingestion.loaders import iter_supported_files, load_document
from enterprise_rag.models import Chunk, IngestionResult
from enterprise_rag.vectorstore import QdrantVectorStore

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """End-to-end ingestion of files into the vector store."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: VoyageEmbedder | None = None,
        store: QdrantVectorStore | None = None,
    ):
        self._settings = settings or get_settings()
        self._embedder = embedder or VoyageEmbedder(self._settings)
        self._store = store or QdrantVectorStore(self._settings)

    def _embed_and_store(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        vectors = self._embedder.embed_documents([c.text for c in chunks])
        return self._store.upsert_chunks(chunks, vectors)

    def ingest_file(self, path: str | Path) -> IngestionResult:
        """Ingest a single file."""
        self._store.ensure_collection()
        document = load_document(path)
        chunks = chunk_document(
            document,
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
        )
        upserted = self._embed_and_store(chunks)
        logger.info("Ingested %s -> %d chunks", document.source, len(chunks))
        return IngestionResult(
            files_processed=1,
            chunks_created=len(chunks),
            chunks_upserted=upserted,
            sources=[document.source],
        )

    def ingest_directory(self, directory: str | Path) -> IngestionResult:
        """Ingest every supported file under ``directory`` (recursive)."""
        self._store.ensure_collection()
        result = IngestionResult()
        for path in iter_supported_files(directory):
            document = load_document(path)
            chunks = chunk_document(
                document,
                chunk_size=self._settings.chunk_size,
                chunk_overlap=self._settings.chunk_overlap,
            )
            upserted = self._embed_and_store(chunks)
            result.files_processed += 1
            result.chunks_created += len(chunks)
            result.chunks_upserted += upserted
            result.sources.append(document.source)
        logger.info(
            "Directory ingest complete: %d files, %d chunks",
            result.files_processed,
            result.chunks_created,
        )
        return result
