"""Shared data models for ingestion and retrieval."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, Field

# Stable namespace so re-ingesting the same (source, chunk_index) yields the
# same point ID — upserts become idempotent instead of duplicating.
_CHUNK_NAMESPACE = uuid.UUID("6f0d9c2e-6a1b-4d3e-9b7a-2c4e8f1a0b55")


class LoadedDocument(BaseModel):
    """Raw text extracted from a single source file."""

    source: str
    text: str
    metadata: dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A chunk of a document, ready to be embedded and stored."""

    id: str
    source: str
    chunk_index: int
    text: str
    metadata: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def make(
        cls,
        source: str,
        chunk_index: int,
        text: str,
        metadata: dict[str, str] | None = None,
    ) -> Chunk:
        """Build a chunk with a deterministic, idempotent ID."""
        chunk_id = str(uuid.uuid5(_CHUNK_NAMESPACE, f"{source}::{chunk_index}"))
        return cls(
            id=chunk_id,
            source=source,
            chunk_index=chunk_index,
            text=text,
            metadata=metadata or {},
        )

    def payload(self) -> dict[str, object]:
        """Qdrant payload representation."""
        return {
            "source": self.source,
            "chunk_index": self.chunk_index,
            "text": self.text,
            **self.metadata,
        }


class IngestionResult(BaseModel):
    """Summary returned after ingesting one or more files."""

    files_processed: int = 0
    chunks_created: int = 0
    chunks_upserted: int = 0
    sources: list[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    """A chunk returned from vector search, with its similarity score."""

    id: str
    score: float
    source: str
    chunk_index: int
    text: str
    metadata: dict[str, str] = Field(default_factory=dict)


class Citation(BaseModel):
    """A source reference attached to a generated answer."""

    marker: int  # the [n] used inline in the answer
    source: str
    chunk_index: int
    score: float


class RagAnswer(BaseModel):
    """A grounded answer plus the citations and context it was built from."""

    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    contexts: list[RetrievedChunk] = Field(default_factory=list)
    model: str = ""
