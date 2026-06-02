"""Pipeline orchestration tests with fake embedder + store (no network)."""

from enterprise_rag.config import Settings
from enterprise_rag.ingestion.pipeline import IngestionPipeline
from enterprise_rag.models import Chunk


class FakeEmbedder:
    """Returns deterministic fixed-dimension vectors, records calls."""

    def __init__(self, dim=8):
        self.dim = dim
        self.embedded_batches = []

    def embed_documents(self, texts):
        self.embedded_batches.append(list(texts))
        return [[float(len(t))] * self.dim for t in texts]


class FakeStore:
    def __init__(self):
        self.ensured = False
        self.upserted = []

    def ensure_collection(self):
        self.ensured = True

    def upsert_chunks(self, chunks: list[Chunk], vectors):
        assert len(chunks) == len(vectors)
        self.upserted.extend(chunks)
        return len(chunks)


def _settings():
    return Settings(chunk_size=50, chunk_overlap=10)


def test_ingest_file(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("word " * 100, encoding="utf-8")

    embedder, store = FakeEmbedder(), FakeStore()
    pipeline = IngestionPipeline(settings=_settings(), embedder=embedder, store=store)

    result = pipeline.ingest_file(f)

    assert store.ensured is True
    assert result.files_processed == 1
    assert result.chunks_created > 1
    assert result.chunks_created == result.chunks_upserted
    assert result.chunks_upserted == len(store.upserted)
    assert result.sources == [str(f)]


def test_ingest_directory(tmp_path):
    (tmp_path / "a.txt").write_text("alpha " * 80, encoding="utf-8")
    (tmp_path / "b.md").write_text("# beta\n" + "beta " * 80, encoding="utf-8")
    (tmp_path / "ignore.xyz").write_text("nope", encoding="utf-8")

    embedder, store = FakeEmbedder(), FakeStore()
    pipeline = IngestionPipeline(settings=_settings(), embedder=embedder, store=store)

    result = pipeline.ingest_directory(tmp_path)

    assert result.files_processed == 2
    assert result.chunks_created == len(store.upserted)
    assert len(result.sources) == 2


def test_empty_file_creates_no_chunks(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("   ", encoding="utf-8")

    embedder, store = FakeEmbedder(), FakeStore()
    pipeline = IngestionPipeline(settings=_settings(), embedder=embedder, store=store)

    result = pipeline.ingest_file(f)
    assert result.chunks_created == 0
    assert result.chunks_upserted == 0
    assert store.upserted == []
