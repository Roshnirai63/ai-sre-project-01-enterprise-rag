"""Tests for the Voyage embedder batching and Qdrant store logic (fakes)."""

import pytest

from enterprise_rag.config import Settings
from enterprise_rag.embeddings import VoyageEmbedder
from enterprise_rag.models import Chunk
from enterprise_rag.vectorstore import QdrantVectorStore


class _EmbedResult:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class FakeVoyageClient:
    """Echoes one vector per input; records batch sizes to verify batching."""

    def __init__(self):
        self.batch_sizes = []

    def embed(self, texts, model, input_type):
        self.batch_sizes.append(len(texts))
        return _EmbedResult([[0.1, 0.2, 0.3] for _ in texts])


def test_embed_documents_batches_over_128():
    client = FakeVoyageClient()
    embedder = VoyageEmbedder(settings=Settings(), client=client)
    vectors = embedder.embed_documents([f"t{i}" for i in range(300)])
    assert len(vectors) == 300
    # 300 inputs => batches of 128, 128, 44.
    assert client.batch_sizes == [128, 128, 44]


def test_embed_query_returns_single_vector():
    embedder = VoyageEmbedder(settings=Settings(), client=FakeVoyageClient())
    vec = embedder.embed_query("hello")
    assert vec == [0.1, 0.2, 0.3]


def test_embed_empty_returns_empty():
    embedder = VoyageEmbedder(settings=Settings(), client=FakeVoyageClient())
    assert embedder.embed_documents([]) == []


class FakeQdrantClient:
    def __init__(self, exists=False):
        self._exists = exists
        self.created = False
        self.upserts = []

    def collection_exists(self, collection_name):
        return self._exists

    def create_collection(self, collection_name, vectors_config):
        self.created = True
        self._exists = True

    def upsert(self, collection_name, points):
        self.upserts.append(points)


def test_ensure_collection_creates_when_missing():
    client = FakeQdrantClient(exists=False)
    store = QdrantVectorStore(settings=Settings(), client=client)
    store.ensure_collection()
    assert client.created is True


def test_ensure_collection_noop_when_present():
    client = FakeQdrantClient(exists=True)
    store = QdrantVectorStore(settings=Settings(), client=client)
    store.ensure_collection()
    assert client.created is False


def test_upsert_chunks_counts_and_builds_points():
    client = FakeQdrantClient(exists=True)
    store = QdrantVectorStore(settings=Settings(), client=client)
    chunks = [Chunk.make("s.txt", i, f"text {i}") for i in range(3)]
    vectors = [[0.1, 0.2, 0.3] for _ in chunks]
    n = store.upsert_chunks(chunks, vectors)
    assert n == 3
    assert len(client.upserts[0]) == 3


def test_upsert_length_mismatch_raises():
    store = QdrantVectorStore(settings=Settings(), client=FakeQdrantClient(exists=True))
    with pytest.raises(ValueError):
        store.upsert_chunks([Chunk.make("s", 0, "x")], [])


def test_upsert_empty_returns_zero():
    store = QdrantVectorStore(settings=Settings(), client=FakeQdrantClient(exists=True))
    assert store.upsert_chunks([], []) == 0
