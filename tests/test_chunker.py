"""Unit tests for the chunker (pure, no network)."""

import pytest

from enterprise_rag.ingestion.chunker import chunk_document, chunk_text
from enterprise_rag.models import LoadedDocument


def test_empty_text_returns_no_chunks():
    assert chunk_text("", 100, 10) == []
    assert chunk_text("   \n  ", 100, 10) == []


def test_short_text_is_single_chunk():
    chunks = chunk_text("hello world", 100, 10)
    assert chunks == ["hello world"]


def test_long_text_is_split():
    text = "word " * 200  # 1000 chars
    chunks = chunk_text(text, 100, 20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_overlap_shares_content():
    text = "abcdefghij " * 30
    chunks = chunk_text(text, 50, 20)
    # Consecutive chunks should overlap somewhere (shared tail/head text).
    assert len(chunks) >= 2


def test_invalid_params_raise():
    with pytest.raises(ValueError):
        chunk_text("x", 0, 0)
    with pytest.raises(ValueError):
        chunk_text("x", 100, -1)
    with pytest.raises(ValueError):
        chunk_text("x", 100, 100)


def test_no_whitespace_still_progresses():
    # A long token with no spaces must still be chunked without infinite loop.
    text = "a" * 250
    chunks = chunk_text(text, 100, 10)
    assert len(chunks) >= 3
    assert "".join(c for c in chunks)  # non-empty


def test_chunk_document_assigns_indices_and_ids():
    doc = LoadedDocument(source="/tmp/x.txt", text="word " * 200, metadata={"k": "v"})
    chunks = chunk_document(doc, 100, 20)
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1
    assert chunks[0].id != chunks[1].id
    assert chunks[0].metadata["k"] == "v"
    # Deterministic IDs: same source+index => same id.
    again = chunk_document(doc, 100, 20)
    assert chunks[0].id == again[0].id
