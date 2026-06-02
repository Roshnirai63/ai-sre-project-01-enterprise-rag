"""Retriever and vector-store search tests (fakes, no network)."""

import pytest

from enterprise_rag.config import Settings
from enterprise_rag.models import RetrievedChunk
from enterprise_rag.retrieval import Retriever
from enterprise_rag.vectorstore import QdrantVectorStore


class _Hit:
    def __init__(self, id, score, payload):
        self.id = id
        self.score = score
        self.payload = payload


class _QueryResponse:
    def __init__(self, points):
        self.points = points


class FakeQdrantClient:
    def __init__(self, hits):
        self._hits = hits
        self.last_query = None
        self.last_limit = None

    def query_points(self, collection_name, query, limit, with_payload):
        self.last_query = query
        self.last_limit = limit
        return _QueryResponse(self._hits[:limit])


def test_search_maps_hits_to_retrieved_chunks():
    hits = [
        _Hit("id1", 0.92, {"text": "alpha", "source": "a.txt", "chunk_index": 0, "k": "v"}),
        _Hit("id2", 0.81, {"text": "beta", "source": "b.txt", "chunk_index": 3}),
    ]
    store = QdrantVectorStore(settings=Settings(), client=FakeQdrantClient(hits))
    results = store.search([0.1, 0.2, 0.3], top_k=5)

    assert len(results) == 2
    assert results[0].id == "id1"
    assert results[0].score == pytest.approx(0.92)
    assert results[0].source == "a.txt"
    assert results[0].text == "alpha"
    assert results[0].metadata["k"] == "v"
    # text/source/chunk_index are popped out of metadata
    assert "text" not in results[0].metadata


class FakeEmbedder:
    def __init__(self):
        self.last_query = None

    def embed_query(self, text):
        self.last_query = text
        return [0.1, 0.2, 0.3]


class FakeStore:
    def __init__(self, results):
        self._results = results
        self.last_top_k = None

    def search(self, query_vector, top_k):
        self.last_top_k = top_k
        return self._results


def test_retriever_uses_default_top_k():
    results = [RetrievedChunk(id="x", score=0.5, source="s", chunk_index=0, text="t")]
    store = FakeStore(results)
    retriever = Retriever(settings=Settings(top_k=7), embedder=FakeEmbedder(), store=store)

    out = retriever.retrieve("hello")
    assert out == results
    assert store.last_top_k == 7


def test_retriever_override_top_k_and_blank_query():
    store = FakeStore([])
    retriever = Retriever(settings=Settings(), embedder=FakeEmbedder(), store=store)

    assert retriever.retrieve("   ") == []  # blank short-circuits, no search
    assert store.last_top_k is None

    retriever.retrieve("q", top_k=2)
    assert store.last_top_k == 2
