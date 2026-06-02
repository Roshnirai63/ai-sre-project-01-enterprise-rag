"""Text chunking.

Character-based sliding window with overlap, preferring to break on
whitespace so chunks don't split mid-word. Deterministic and dependency-free
so it is fully unit-testable without network access.
"""

from __future__ import annotations

from enterprise_rag.models import Chunk, LoadedDocument


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split ``text`` into overlapping chunks.

    Args:
        text: input text.
        chunk_size: max characters per chunk (> 0).
        chunk_overlap: characters shared between consecutive chunks
            (>= 0 and < chunk_size).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be < chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    n = len(text)
    start = 0

    while start < n:
        end = min(start + chunk_size, n)

        # Prefer breaking on whitespace near the window end (not when at EOF).
        if end < n:
            break_at = text.rfind(" ", start, end)
            if break_at > start:
                end = break_at

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= n:
            break

        # Advance, keeping the overlap; always make forward progress.
        start = max(end - chunk_overlap, start + 1)

    return chunks


def chunk_document(
    document: LoadedDocument,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Chunk a ``LoadedDocument`` into ``Chunk`` objects with metadata."""
    pieces = chunk_text(document.text, chunk_size, chunk_overlap)
    return [
        Chunk.make(
            source=document.source,
            chunk_index=i,
            text=piece,
            metadata=document.metadata,
        )
        for i, piece in enumerate(pieces)
    ]
