"""FastAPI application entrypoint.

Phase 0 exposes a runnable service with health/readiness/version endpoints.
Ingestion, retrieval, and generation routes are added in later phases.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from enterprise_rag import __version__
from enterprise_rag.config import get_settings
from enterprise_rag.logging_config import configure_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("Starting %s v%s (env=%s)", settings.app_name, __version__, settings.environment)
    yield
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title="Enterprise RAG",
    description="Retrieval-Augmented Generation service (Claude + Voyage + Qdrant).",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/", tags=["meta"])
async def root() -> dict[str, str]:
    """Service banner."""
    return {"service": "enterprise-rag", "version": __version__}


@app.get("/health", tags=["health"])
async def health() -> dict[str, str]:
    """Liveness probe — process is up and serving."""
    return {"status": "ok", "version": __version__}


@app.get("/ready", tags=["health"])
async def ready() -> dict[str, str]:
    """Readiness probe.

    Phase 0 reports ready unconditionally. Phase 1+ will verify Qdrant and
    downstream dependencies before reporting ready.
    """
    return {"status": "ready"}
