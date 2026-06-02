# Enterprise RAG

[![CI](https://github.com/Roshnirai63/ai-sre-project-01-enterprise-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Roshnirai63/ai-sre-project-01-enterprise-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-in--progress-yellow)

> Production-grade **Retrieval-Augmented Generation** service: ingest enterprise documents, retrieve relevant context from a vector store, and generate grounded, cited answers with Claude. Built with SRE practices — observability, containerization, and Kubernetes from day one.

**Project 01 of the [AI-SRE Portfolio](../MASTER_PROMPT.md).**

---

## Architecture

```mermaid
flowchart LR
    U[Client] -->|query| API[FastAPI service]
    subgraph Ingestion
      D[Documents] --> L[Loader + Chunker]
      L --> E1[Voyage Embeddings]
      E1 --> Q[(Qdrant)]
    end
    API -->|embed query| E2[Voyage Embeddings]
    E2 --> Q
    Q -->|top-k context| API
    API -->|prompt + context| C[Claude]
    C -->|grounded answer + citations| API
    API --> U
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API / service | Python 3.11+, FastAPI, Uvicorn |
| Generation LLM | Anthropic Claude (`claude-sonnet-4-6` default) |
| Embeddings | Voyage AI (`voyage-3`) |
| Vector store | Qdrant |
| Packaging | Hatchling, `pyproject.toml` |
| Quality | Ruff (lint + format), pytest + coverage, pre-commit |
| Container | Docker (multi-stage, non-root) |
| Orchestration | Kubernetes (manifests/Helm — Phase 5) |
| CI/CD | GitHub Actions |

## Quickstart (local)

```bash
# 1. Install (editable + dev tools)
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
pip install -e ".[dev]"

# 2. Configure
cp .env.example .env   # then fill in ANTHROPIC_API_KEY and VOYAGE_API_KEY

# 3. Run the service
uvicorn enterprise_rag.main:app --reload

# 4. Verify
curl http://localhost:8000/health
```

### Run with Docker Compose (app + Qdrant)

```bash
docker compose up --build -d
curl http://localhost:8000/health
docker compose down
```

## Document Ingestion

Ingest files or whole directories (`.txt`, `.md`, `.html`, `.pdf`) into Qdrant. Requires a running Qdrant and `VOYAGE_API_KEY` set.

```bash
# start Qdrant locally
docker compose up -d qdrant

# ingest a file or a directory (recursive)
erag-ingest ./docs/handbook.pdf
erag-ingest ./docs
# equivalent module form:
python -m enterprise_rag.ingestion ./docs
```

Pipeline: **load** (extension-dispatched loaders) → **chunk** (overlapping sliding window, whitespace-aware) → **embed** (Voyage, batched ≤128) → **upsert** (Qdrant, idempotent deterministic IDs).

## Configuration

All settings come from environment variables (or `.env`). See [`.env.example`](.env.example) for the full list (service, Anthropic, Voyage, Qdrant, ingestion/retrieval tuning).

## Testing

```bash
pytest          # unit tests + coverage
ruff check .    # lint
ruff format .   # format
```

## Project Structure

```
ai-sre-project-01-enterprise-rag/
├── src/enterprise_rag/      # application package
│   ├── config.py            # typed settings (pydantic-settings)
│   ├── logging_config.py    # structured JSON logging
│   ├── models.py            # shared data models (Document, Chunk, ...)
│   ├── embeddings.py        # Voyage embedding client (batched)
│   ├── vectorstore.py       # Qdrant wrapper (collection + upsert)
│   ├── ingestion/           # load → chunk → embed → store + CLI
│   └── main.py              # FastAPI app + health/readiness
├── tests/                   # pytest suite
├── docker/Dockerfile        # multi-stage, non-root image
├── docker-compose.yml       # app + Qdrant for local dev
├── .github/workflows/       # CI/CD
└── pyproject.toml
```

## Roadmap (phases)

- [x] **Phase 0** — Scaffold & foundations (runnable service, health probes, Docker, tooling)
- [x] **Phase 1** — Document ingestion (loaders → chunking → Voyage embeddings → Qdrant)
- [ ] **Phase 2** — Retrieval & RAG core (search → rerank → Claude generation with citations)
- [ ] **Phase 3** — API layer (ingest/query endpoints, auth, rate limiting)
- [ ] **Phase 4** — Observability & SRE (Prometheus metrics, OTel tracing, eval harness)
- [ ] **Phase 5** — Kubernetes (Helm/manifests, HPA, probes, Qdrant StatefulSet)
- [ ] **Phase 6** — CI/CD (security scan, Docker build/push, deploy, release automation)
- [ ] **Phase 7** — Docs, evaluation & `v1.0.0` release

## License

[MIT](LICENSE)
