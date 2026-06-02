"""Document ingestion: load → chunk → embed → store."""

from enterprise_rag.ingestion.chunker import chunk_document, chunk_text
from enterprise_rag.ingestion.loaders import SUPPORTED_EXTENSIONS, load_document
from enterprise_rag.ingestion.pipeline import IngestionPipeline

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "IngestionPipeline",
    "chunk_document",
    "chunk_text",
    "load_document",
]
