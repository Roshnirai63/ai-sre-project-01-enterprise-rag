"""CLI for ingesting documents.

Usage:
    erag-ingest <path> [<path> ...]
    python -m enterprise_rag.ingestion <path>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterprise_rag.config import get_settings
from enterprise_rag.ingestion.pipeline import IngestionPipeline
from enterprise_rag.logging_config import configure_logging
from enterprise_rag.models import IngestionResult


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="erag-ingest", description="Ingest documents into Qdrant."
    )
    parser.add_argument("paths", nargs="+", help="Files or directories to ingest.")
    args = parser.parse_args(argv)

    configure_logging(get_settings().log_level)
    pipeline = IngestionPipeline()

    total = IngestionResult()
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            res = pipeline.ingest_directory(path)
        elif path.is_file():
            res = pipeline.ingest_file(path)
        else:
            print(f"skip: not found: {path}", file=sys.stderr)
            continue
        total.files_processed += res.files_processed
        total.chunks_created += res.chunks_created
        total.chunks_upserted += res.chunks_upserted
        total.sources.extend(res.sources)

    print(
        f"Done: {total.files_processed} file(s), "
        f"{total.chunks_created} chunk(s) created, "
        f"{total.chunks_upserted} upserted."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
