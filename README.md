# ragbot

CLI-first RAG chatbot that answers grounded questions about your **PDFs**, running
fully **local**: [Ollama](https://ollama.com) for the LLM and embeddings, and
**Postgres + pgvector** for storage. Your documents never leave the machine.

Design source of truth: [`cli-architecture-design.md`](cli-architecture-design.md).
Requirements: [`requirements.md`](requirements.md).

## Status

Built in phases (see progress at the bottom). **Phase 1 (scaffolding & config) is done.**

## Stack (local-first)

| Concern | Choice |
|---|---|
| LLM | Ollama (`llama3.1` by default) |
| Embeddings | Ollama `nomic-embed-text` (768-dim) |
| Vector store | Postgres 16 + pgvector (native install) |
| Orchestration | LangGraph |
| PDF parsing | PyMuPDF |
| CLI | Typer + Rich |

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) running locally (`ollama serve`)
- PostgreSQL 16 with the `pgvector` extension

On this machine Postgres 16 is already running natively. Install pgvector once:

```bash
sudo apt install postgresql-16-pgvector
```

(Or, on a machine with Docker instead of native Postgres: `docker compose up -d postgres`.)

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .            # add ".[rerank]" for cross-encoder reranking, ".[dev]" for tests
cp .env.example .env        # adjust if needed
```

## Quickstart (filled in as phases land)

```bash
ragbot config               # Phase 1 — show effective configuration
ragbot init-db              # Phase 2 — create schema (needs Postgres + pgvector)
ragbot ingest path/to.pdf   # Phase 3 — index a PDF (needs `ollama pull nomic-embed-text`)
ragbot search "..."         # Phase 4 — retrieval only, no LLM
ragbot ask "..."            # Phase 5 — one-shot grounded answer (needs `ollama pull llama3.1`)
ragbot chat                 # Phase 6 — interactive REPL
```

## Configuration

All settings come from environment variables (prefix `RAGBOT_`) or `.env`.
Run `ragbot config` to see the effective values. See [`.env.example`](.env.example)
for the full list.

## Build progress

- [x] **Phase 1** — Scaffolding & config
- [ ] Phase 2 — DB & vector store (`init-db`)
- [ ] Phase 3 — Ingestion + embeddings (`ingest`)
- [ ] Phase 4 — Retrieval (`search`, `debug`)
- [ ] Phase 5 — LangGraph + generation (`ask`)
- [ ] Phase 6 — Chat REPL & sessions (`chat`)
- [ ] Phase 7 — Admin, observability, eval, tests
