# Architecture and Component Design Document — Company Website Support Chatbot
**Version:** 1.1  
**Status:** Draft  
**Phase:** v1 — Incremental Baseline  
**Depends On:** `requirements.md` v1.0  
**Last Updated:** 2026-05-18  
**Change from v1.0:** API framework changed from FastAPI to Django + Django REST Framework (DRF)

---

## Table of Contents

1. [Design Philosophy and Incremental Approach](#1-design-philosophy-and-incremental-approach)
2. [System Overview](#2-system-overview)
3. [Incremental Build Plan](#3-incremental-build-plan)
4. [Component Architecture](#4-component-architecture)
5. [Ingestion Pipeline Design](#5-ingestion-pipeline-design)
6. [Vector Store Schema](#6-vector-store-schema)
7. [LangGraph Runtime Design](#7-langgraph-runtime-design)
8. [Retrieval Strategy](#8-retrieval-strategy)
9. [API Specification](#9-api-specification)
10. [Session State Design](#10-session-state-design)
11. [Chat Widget Design](#11-chat-widget-design)
12. [Data Models](#12-data-models)
13. [Configuration Design](#13-configuration-design)
14. [Observability Design](#14-observability-design)
15. [Security Design](#15-security-design)
16. [Deployment Design](#16-deployment-design)
17. [Test Strategy](#17-test-strategy)
18. [Open Design Decisions](#18-open-design-decisions)

---

## 1. Design Philosophy and Incremental Approach

### 1.1 Core Principles

This design is deliberately **minimal and incremental**. The goal of v1 is to ship a working, grounded, observable chatbot on a single dev server — not to pre-build every feature or optimise for a scale that does not yet exist.

**Principles guiding every design decision:**

- **Working over complete.** A system that answers questions correctly and fails gracefully is more valuable than an elaborate system that is not yet running.
- **Replaceable over optimal.** Every integration point is abstracted. The LLM, embedding model, and vector store are behind interfaces. You will want to change them; make that cheap.
- **Explicit over magic.** Prompt logic, routing, and retrieval decisions should be readable and auditable — not buried in framework internals.
- **Observed from day one.** Structured logs and a trace ID are built in from the start, not added later.

### 1.2 Why Django + DRF

Django is chosen as the API framework for the following reasons:

- **Batteries included:** Django provides an ORM, admin interface, migrations, settings management, and auth out of the box — all of which reduce boilerplate for document tracking and admin operations.
- **DRF maturity:** Django REST Framework offers serialiser-based validation, permission classes, built-in throttling, and a browsable API — well-suited to this project's API surface.
- **Django Admin for free:** The built-in admin interface gives a usable panel for document tracking and unanswered query review at zero additional cost in v1, resolving OD-07 without building a custom UI.
- **Sync-first simplicity:** The LangGraph graph runs synchronously in v1. Django's sync request/response model is a natural fit; async views are available later if needed.
- **Cache framework:** Django's cache framework provides a clean abstraction over session storage, switching from database to Redis by changing one settings line.

**Trade-off acknowledged:** Django is heavier than a minimal API framework for a pure REST service. The overhead is justified here because the ORM, migrations, and Admin panel provide real value for document management without additional code.

### 1.3 Scope Adjustments (from Requirements Review)

The following requirements are **deferred** for this build phase:

| Deferred Item | Reason |
|---------------|--------|
| FR-A03: Dev/staging/production config profiles | Single dev server; one environment is sufficient |
| FR-H (7.6): Human handoff subsystem | Deferred to v2 |
| FR-I04: Content approval workflow | Unnecessary complexity at this stage |
| FR-I06: Document quarantine / malformed content handling | Basic validation only in v1 |
| VS-01: Horizontal scaling of vector store | Not relevant at current scale |
| ORC escalation_handler node | No handoff channel to escalate to |
| 11.4 Scalability requirements | Deferred; stateless design is sufficient for now |

---

## 2. System Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│  WEBSITE (Public)                                                    │
│  ┌──────────────────┐                                                │
│  │  Chat Widget     │  (lightweight JS, embeds via <script> tag)     │
│  │  (HTML/CSS/JS)   │                                                │
│  └────────┬─────────┘                                                │
│           │ HTTP                                                      │
└───────────┼──────────────────────────────────────────────────────────┘
            │
┌───────────▼──────────────────────────────────────────────────────────┐
│  BACKEND (Django + DRF — single dev server)                          │
│                                                                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  DRF Views                                                  │    │
│  │  ChatView       POST /api/v1/chat/                          │    │
│  │  IngestView     POST /api/v1/admin/ingest/                  │    │
│  │  DocumentView   DELETE /api/v1/admin/documents/{id}/        │    │
│  │  MetricsView    GET  /api/v1/metrics/                       │    │
│  │  HealthView     GET  /health/                               │    │
│  └────────────────────────┬────────────────────────────────────┘    │
│                           │                                          │
│  ┌────────────────────────▼────────────────────────────────────┐    │
│  │  LangGraph Orchestration (graph/graph.py)                   │    │
│  │  input_normaliser → intent_classifier → retriever           │    │
│  │  → reranker → answer_generator → confidence_evaluator       │    │
│  │  → fallback_handler → response_formatter                    │    │
│  └────────────────────────┬────────────────────────────────────┘    │
│                           │                                          │
│  ┌────────────────────────▼────────────────────────────────────┐    │
│  │  Retrieval Layer (LangChain + Qdrant)                       │    │
│  └────────────────────────┬────────────────────────────────────┘    │
│                           │                                          │
│  ┌────────────────────────▼────────────────────────────────────┐    │
│  │  Django ORM + SQLite                                        │    │
│  │  DocumentRecord, UnansweredQuery                            │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  Django Cache Framework (session state)                     │    │
│  │  Database backend (v1) → Redis (v2, settings-only change)   │    │
│  └─────────────────────────────────────────────────────────────┘    │
└───────────────────────────┬──────────────────────────────────────────┘
                            │
          ┌─────────────────┴──────────────────┐
          │                                    │
┌─────────▼────────┐                ┌──────────▼────────┐
│  Qdrant          │                │  LLM Provider     │
│  (vector DB)     │                │  (OpenAI / other) │
│  localhost:6333  │                │  (external API)   │
└──────────────────┘                └───────────────────┘

┌─────────────────────────────────────────────────────────┐
│  INGESTION PIPELINE (Django management command)         │
│  python manage.py ingest --source ./docs/               │
│  file/URL → loader → splitter → embedder → Qdrant       │
│                              → Django ORM (DocumentRecord)│
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│  DJANGO ADMIN  /admin/                                  │
│  DocumentRecord list, UnansweredQuery review            │
└─────────────────────────────────────────────────────────┘
```

**All components run on one server.** Qdrant runs as a Docker container alongside the Django app. SQLite serves as the database for v1 — sufficient for document metadata and session cache at this scale.

---

## 3. Incremental Build Plan

### Milestone 1 — Skeleton (Week 1)
> **Goal:** End-to-end path works with hardcoded/stub content.

- Django project scaffolded with DRF; `POST /api/v1/chat/` returns a stub string
- LangGraph graph wired up with all nodes present (most are stubs)
- Qdrant running locally with one test collection and a few manually inserted chunks
- Basic chat widget (HTML + JS) that calls the API and displays a response
- Django settings loaded via `django-environ`
- `RequestLoggingMiddleware` emits structured JSON logs on every request
- `DocumentRecord` model created, migrated, and registered in Django Admin

**Done when:** You can type a question in the browser and receive a response (even a stub one) traced through the graph.

---

### Milestone 2 — Working RAG Core (Week 2)
> **Goal:** Real retrieval and real answer generation from company documents.

- Ingestion pipeline callable as a Django management command (`manage.py ingest`)
- PDF, DOCX, Markdown, HTML loading via LangChain document loaders
- Text chunking with configurable size/overlap
- OpenAI embeddings stored in Qdrant
- Semantic retrieval via LangChain's Qdrant integration
- Answer generation from retrieved chunks using the system prompt
- Confidence threshold: fallback to safe response when no chunks retrieved
- Session history stored via Django cache framework (database backend)
- Source citations attached to answers
- `DocumentRecord` rows written to SQLite on each ingest run

**Done when:** Running `manage.py ingest` on a company FAQ PDF and asking questions about it returns grounded, cited answers.

---

### Milestone 3 — Polish and Safety (Week 3)
> **Goal:** Safe, observable, production-suitable behaviour on the dev server.

- Intent classification node (retrieval / out-of-scope / clarification)
- Reranker integrated (cross-encoder or Cohere)
- Prompt injection defences in `input_normaliser`
- `POST /api/v1/admin/ingest/` DRF view for file upload (complementing the CLI)
- `UnansweredQuery` model written on every fallback; visible in Django Admin
- DRF throttling applied to `ChatView`
- Widget improvements: loading state, error state, mobile layout
- Unit tests for each graph node; integration test for ingest → retrieve → answer

**Done when:** The bot handles trick questions and out-of-scope requests gracefully; all tests pass.

---

### Milestone 4 — Observability and Config (Week 4)
> **Goal:** System is inspectable, configurable, and ready for real content.

- LangSmith tracing connected for all graph runs
- `GET /api/v1/metrics/` view with latency, hit rate, fallback rate
- Full configuration via environment variables
- Re-indexing support: `manage.py ingest --force`
- Accessibility pass on the widget (WCAG 2.1 AA basics)
- End-to-end smoke test

**Done when:** You can watch a full trace in LangSmith, spot a content gap in Django Admin, upload a new document, and verify the bot answers correctly.

---

## 4. Component Architecture

```
chatbot/                          ← Django project root
├── manage.py
├── config/
│   ├── settings.py               # Django settings (env-driven via django-environ)
│   ├── urls.py                   # Root URL conf
│   └── wsgi.py
│
├── chat/                         ← Django app: chat API
│   ├── apps.py                   # ChatConfig.ready() — builds LangGraph singleton
│   ├── urls.py
│   ├── views.py                  # ChatView, MetricsView
│   ├── serialisers.py
│   ├── throttles.py              # ChatRateThrottle
│   ├── middleware.py             # RequestLoggingMiddleware
│   └── exceptions.py             # safe_exception_handler
│
├── admin_api/                    ← Django app: document management API
│   ├── apps.py
│   ├── urls.py
│   ├── views.py                  # IngestView, DocumentDeleteView
│   ├── serialisers.py
│   └── permissions.py            # AdminKeyPermission
│
├── documents/                    ← Django app: ORM models
│   ├── apps.py
│   ├── models.py                 # DocumentRecord, UnansweredQuery
│   ├── admin.py                  # Django Admin registration
│   └── migrations/
│
├── health/                       ← Django app: health check
│   ├── apps.py
│   ├── urls.py
│   └── views.py
│
├── graph/                        ← LangGraph (plain Python, no Django dependency)
│   ├── graph.py
│   ├── state.py
│   └── nodes/
│       ├── input_normaliser.py
│       ├── intent_classifier.py
│       ├── retriever.py
│       ├── reranker.py
│       ├── answer_generator.py
│       ├── confidence_evaluator.py
│       ├── fallback_handler.py
│       └── response_formatter.py
│
├── ingestion/                    ← Ingestion pipeline (plain Python, no Django dependency)
│   ├── pipeline.py
│   ├── loaders.py
│   ├── splitter.py
│   └── embedder.py
│
├── retrieval/                    ← Retrieval abstractions (plain Python)
│   ├── store.py
│   ├── retriever.py
│   └── reranker.py
│
├── session/
│   └── store.py                  # Thin wrapper over Django cache framework
│
├── management/
│   └── commands/
│       └── ingest.py             # python manage.py ingest --source ./docs/
│
├── prompts/
│   ├── system.txt
│   ├── intent.txt
│   └── fallback.txt
│
└── widget/
    ├── widget.js
    ├── widget.css
    └── demo.html

tests/
├── unit/
│   ├── graph/nodes/
│   └── api/
├── integration/
└── smoke/
```

> **Key separation:** `graph/`, `ingestion/`, and `retrieval/` are plain Python packages with no Django imports. Django apps call into them. This keeps LangGraph logic independently testable and portable.

---

## 5. Ingestion Pipeline Design

### 5.1 Pipeline Flow

```
Input (file path or URL)
        │
        ▼
[1] LOADER          ─── Detects file type, extracts raw text + metadata
        │
        ▼
[2] SPLITTER        ─── Chunks text into overlapping segments
        │
        ▼
[3] METADATA TAGGER ─── Attaches: title, source_type, source_path, chunk_index, indexed_at
        │
        ▼
[4] EMBEDDER        ─── Calls embedding API, returns vector per chunk
        │
        ▼
[5] STORE           ─── Upserts points into Qdrant with payload
        │
        ▼
[6] ORM RECORD      ─── Creates/updates DocumentRecord in Django ORM (SQLite)
        │
        ▼
[7] LOG             ─── Structured log: document ID, chunk count, source path, timestamp
```

### 5.2 Supported Loaders

| File Type | LangChain Loader | Notes |
|-----------|-----------------|-------|
| PDF | `PyPDFLoader` | Splits by page; post-process merges short pages |
| DOCX | `Docx2txtLoader` | Plain text extraction |
| HTML | `BSHTMLLoader` | Strips tags; preserves heading structure |
| Markdown | `UnstructuredMarkdownLoader` | Preserves section structure |
| Plain Text | `TextLoader` | UTF-8 only |
| JSON / FAQ | Custom loader | Structured Q&A pairs flattened to text |
| Web URL | `WebBaseLoader` | For live company pages |

### 5.3 Chunking Strategy

```
chunk_size:    512 tokens   (env: CHUNK_SIZE)
chunk_overlap: 64 tokens    (env: CHUNK_OVERLAP)
separators:    ["\n\n", "\n", ". ", " "]
```

FAQ-structured content is chunked at the Q&A pair level rather than by token count.

### 5.4 Deduplication

SHA-256 hash of chunk text. Chunks with an existing matching hash in Qdrant are skipped.

### 5.5 Management Command

```bash
python manage.py ingest --source ./docs/services.pdf
python manage.py ingest --source ./docs/
python manage.py ingest --source ./docs/ --force        # re-index all
python manage.py ingest --url https://yourcompany.com/services
```

---

## 6. Vector Store Schema

### 6.1 Qdrant Collection: `company_knowledge`

**Vector config:** size `1536`, distance `Cosine`  
*(1536 = OpenAI `text-embedding-3-small`. Adjust for other models.)*

**Payload fields per point:**

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | Raw chunk text |
| `source_title` | string | Human-readable document title |
| `source_type` | string | `pdf`, `docx`, `html`, `markdown`, `text`, `faq`, `url` |
| `source_path` | string | File path or URL |
| `chunk_index` | integer | Position within the source document |
| `content_hash` | string | SHA-256 of `text` |
| `indexed_at` | ISO 8601 | Last indexed timestamp |
| `is_active` | boolean | Eligible for retrieval (default: `true`) |

### 6.2 Point ID Strategy

Deterministic UUID derived from `source_path + chunk_index` ensures upserts always update the correct point:

```python
point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_path}::{chunk_index}"))
```

---

## 7. LangGraph Runtime Design

### 7.1 Chat State

```python
from typing import TypedDict

class ChatState(TypedDict):
    session_id: str
    trace_id: str
    raw_input: str
    normalised_input: str
    intent: str                   # "retrieval" | "out_of_scope" | "clarification" | "greeting"
    intent_confidence: float
    retrieved_chunks: list[dict]
    reranked_chunks: list[dict]
    answer: str
    answer_confidence: float
    sources: list[dict]
    history: list[dict]           # [{"role": "user"|"assistant", "content": str}]
    should_fallback: bool
    fallback_reason: str          # "no_retrieval" | "low_confidence" | "out_of_scope"
    final_response: str
    response_metadata: dict
```

### 7.2 Graph Definition

```
                    ┌─────────────────┐
                    │ input_normaliser│
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │intent_classifier│
                    └────────┬────────┘
                             │
             ┌───────────────┼───────────────┐
             │               │               │
    ┌────────▼───────┐  ┌────▼────┐  ┌──────▼──────┐
    │   retriever    │  │greeting │  │ out_of_scope │
    └────────┬───────┘  └────┬────┘  └──────┬──────┘
             │               │               │
    ┌────────▼───────┐       │               │
    │   reranker     │       │               │
    └────────┬───────┘       │               │
             │               │               │
    ┌────────▼───────┐       │               │
    │answer_generator│       │               │
    └────────┬───────┘       │               │
             │               │               │
    ┌────────▼───────┐       │               │
    │confidence_eval │       │               │
    └───┬────────┬───┘       │               │
   pass │   fail │           │               │
        │    ┌───▼──────┐    │               │
        │    │ fallback │    │               │
        │    └───┬──────┘    │               │
        └────────┴─────┬─────┘               │
                       │                     │
              ┌────────▼────────┐            │
              │response_formatter◄───────────┘
              └────────┬────────┘
                       │
                  Final Response
```

### 7.3 Node Responsibilities

| Node | Responsibility |
|------|---------------|
| `input_normaliser` | Sanitise, unicode-normalise, truncate, detect prompt injection, inject `trace_id` |
| `intent_classifier` | Lightweight LLM call → `retrieval / greeting / clarification_needed / out_of_scope` |
| `retriever` | Embed query + conversation context, semantic search in Qdrant (top-k) |
| `reranker` | Cross-encoder reorder → top `RERANK_TOP_N`; pass-through if disabled |
| `answer_generator` | Build context prompt, call LLM, extract answer and cited sources |
| `confidence_evaluator` | Score retrieval quality; set `should_fallback` flag |
| `fallback_handler` | Return safe response; write `UnansweredQuery` to Django ORM |
| `response_formatter` | Append citations, build `response_metadata`, update session history |

### 7.4 Graph Singleton in Django

The compiled graph is built once in `ChatConfig.ready()` and held as a module-level object. DRF views invoke it synchronously:

```python
# chat/apps.py
from django.apps import AppConfig

class ChatConfig(AppConfig):
    name = "chat"

    def ready(self):
        from graph.graph import build_graph
        from chat import graph_singleton
        graph_singleton.graph = build_graph()
```

```python
# chat/views.py
from rest_framework.views import APIView
from rest_framework.response import Response
from chat import graph_singleton
from chat.serialisers import ChatRequestSerialiser
from session.store import get_session, save_session
import uuid

class ChatView(APIView):
    throttle_classes = [ChatRateThrottle]

    def post(self, request):
        serialiser = ChatRequestSerialiser(data=request.data)
        serialiser.is_valid(raise_exception=True)

        session_id = serialiser.validated_data["session_id"]
        message = serialiser.validated_data["message"]
        trace_id = str(uuid.uuid4())
        history = get_session(session_id)

        result = graph_singleton.graph.invoke({
            "session_id": session_id,
            "trace_id": trace_id,
            "raw_input": message,
            "history": history,
        })

        save_session(session_id, result["history"])

        return Response({
            "response": result["final_response"],
            "session_id": session_id,
            "trace_id": trace_id,
            "sources": result["response_metadata"].get("sources", []),
            "intent": result["intent"],
            "fallback": result["should_fallback"],
        })
```

---

## 8. Retrieval Strategy

### 8.1 Context-Aware Query

```python
def build_retrieval_query(state: ChatState) -> str:
    history_context = " ".join([t["content"] for t in state["history"][-4:]])
    return f"{history_context} {state['normalised_input']}".strip()
```

### 8.2 Qdrant Search

```python
results = qdrant_client.search(
    collection_name="company_knowledge",
    query_vector=query_embedding,
    query_filter=Filter(must=[FieldCondition(key="is_active", match=MatchValue(value=True))]),
    limit=settings.RETRIEVAL_TOP_K,
    with_payload=True,
)
```

### 8.3 Reranker Options

| Option | Notes |
|--------|-------|
| `NullReranker` | Pass-through; use for Milestones 1–2 |
| `CrossEncoderReranker` | Local `sentence-transformers` model; free, no API key |
| `CohereReranker` | External API; requires `COHERE_API_KEY` |

### 8.4 Context Block Format

```
[1] Source: Services Overview (services.pdf)
Pricing for the Pro plan starts at $49/month...

[2] Source: FAQ (faq.md)
For billing questions contact billing@company.com...
```

---

## 9. API Specification

### 9.1 URL Configuration

```python
# config/urls.py
urlpatterns = [
    path("admin/", admin.site.urls),
    path("health/", include("health.urls")),
    path("api/v1/chat/", include("chat.urls")),
    path("api/v1/admin/", include("admin_api.urls")),
]
```

### 9.2 Chat Endpoint

**`POST /api/v1/chat/`**

Request:
```json
{ "session_id": "string", "message": "string (max 1000 chars)" }
```

Response `200`:
```json
{
  "response": "string",
  "session_id": "string",
  "trace_id": "string",
  "sources": [{"title": "string", "source_path": "string", "source_type": "string"}],
  "intent": "retrieval | greeting | out_of_scope | clarification_needed",
  "fallback": false
}
```

DRF handles `400` (validation), `429` (throttle), and `500` (safe exception handler).

### 9.3 Admin Ingest Endpoint

**`POST /api/v1/admin/ingest/`** — requires `X-Admin-Key` header

Request: `multipart/form-data` — `file` + optional `title`

Response `201`:
```json
{ "document_id": "string", "chunk_count": 42, "source_path": "string", "indexed_at": "ISO 8601" }
```

### 9.4 Admin Delete Endpoint

**`DELETE /api/v1/admin/documents/{document_id}/`** — requires `X-Admin-Key` header

Response `200`:
```json
{ "deleted_chunks": 42, "document_id": "string" }
```

Sets `DocumentRecord.is_active = False` in ORM and removes Qdrant points for that source.

### 9.5 Health Endpoint

**`GET /health/`**

Response `200`:
```json
{ "status": "ok", "qdrant": "ok | unreachable", "llm": "ok | unreachable", "db": "ok | unreachable" }
```

`db` check uses `django.db.connection.ensure_connection()`.

### 9.6 Metrics Endpoint

**`GET /api/v1/metrics/`** — requires `X-Admin-Key` header

Response `200`:
```json
{
  "total_conversations": 142,
  "total_messages": 893,
  "fallback_rate": 0.12,
  "avg_latency_ms": 1840,
  "unanswered_count": 23
}
```

---

## 10. Session State Design

### 10.1 Django Cache Framework

Conversation history is stored using Django's cache framework with the **database cache backend** in v1. Durable across restarts; no extra infrastructure.

```python
# config/settings.py
CACHES = {
    "default": {
        "BACKEND": "django.core.cache.backends.db.DatabaseCache",
        "LOCATION": "chat_session_cache",
    }
}
```

Create the table once:
```bash
python manage.py createcachetable
```

### 10.2 Session Store Interface

```python
# session/store.py
from django.core.cache import cache
from django.conf import settings
import json, time

def get_session(session_id: str) -> list[dict]:
    data = cache.get(f"session:{session_id}")
    return json.loads(data).get("history", []) if data else []

def save_session(session_id: str, history: list[dict]) -> None:
    payload = json.dumps({
        "history": history[-(settings.MAX_HISTORY_TURNS * 2):],
        "last_active": time.time(),
    })
    cache.set(f"session:{session_id}", payload, timeout=settings.SESSION_TTL_SECONDS)
```

### 10.3 Upgrade Path to Redis

Swap the cache backend in `settings.py` — no other code changes:

```python
CACHES = {
    "default": {
        "BACKEND": "django.core.cache.backends.redis.RedisCache",
        "LOCATION": "redis://redis:6379/1",
    }
}
```

### 10.4 Session ID

UUID v4, generated client-side by the widget. Stored in `sessionStorage`. Validated as present and non-empty by the DRF serialiser.

---

## 11. Chat Widget Design

### 11.1 Embed Pattern

```html
<script
  src="https://yourserver.com/static/widget/widget.js"
  data-api-url="https://yourserver.com/api/v1/chat/"
  data-title="Support Chat"
  data-primary-color="#0057FF"
></script>
```

The JS file is served from Django static files (`/static/widget/widget.js`). No CDN dependency.

### 11.2 Behaviour

- Floating button (bottom-right); opens chat panel on click
- Generates or retrieves `session_id` from `sessionStorage`
- Shows loading indicator during API calls; friendly error on failure
- Displays source citations as footnote links below assistant messages

### 11.3 Accessibility (v1 basics)

- `aria-label` on button and input; `aria-live` region for responses
- Keyboard-navigable (Tab, Enter, Escape to close)
- Minimum contrast ratio 4.5:1

---

## 12. Data Models

### 12.1 Django ORM Models

```python
# documents/models.py
from django.db import models

class DocumentRecord(models.Model):
    document_id = models.CharField(max_length=64, unique=True)
    source_title = models.CharField(max_length=255)
    source_type = models.CharField(max_length=32)
    source_path = models.TextField()
    chunk_count = models.IntegerField()
    indexed_at = models.DateTimeField(auto_now=True)
    is_active = models.BooleanField(default=True)

    class Meta:
        ordering = ["-indexed_at"]

    def __str__(self):
        return f"{self.source_title} ({self.source_type})"


class UnansweredQuery(models.Model):
    session_id = models.CharField(max_length=64)
    trace_id = models.CharField(max_length=64)
    normalised_input = models.TextField()
    fallback_reason = models.CharField(max_length=32)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name_plural = "Unanswered queries"

    def __str__(self):
        return f"{self.fallback_reason}: {self.normalised_input[:60]}"
```

### 12.2 Django Admin Registration

```python
# documents/admin.py
from django.contrib import admin
from .models import DocumentRecord, UnansweredQuery

@admin.register(DocumentRecord)
class DocumentRecordAdmin(admin.ModelAdmin):
    list_display = ["source_title", "source_type", "chunk_count", "indexed_at", "is_active"]
    list_filter = ["source_type", "is_active"]
    search_fields = ["source_title", "source_path"]
    actions = ["deactivate_documents"]

    @admin.action(description="Deactivate selected documents")
    def deactivate_documents(self, request, queryset):
        queryset.update(is_active=False)


@admin.register(UnansweredQuery)
class UnansweredQueryAdmin(admin.ModelAdmin):
    list_display = ["normalised_input", "fallback_reason", "created_at"]
    list_filter = ["fallback_reason"]
    search_fields = ["normalised_input"]
    readonly_fields = ["session_id", "trace_id", "normalised_input", "fallback_reason", "created_at"]
```

### 12.3 Structured Log Event Schema

```json
{
  "timestamp": "ISO 8601",
  "level": "INFO | WARNING | ERROR",
  "trace_id": "string",
  "session_id": "string",
  "event": "request_received | retrieval_completed | answer_generated | fallback_triggered | error",
  "data": {}
}
```

---

## 13. Configuration Design

Settings are loaded from environment variables via `django-environ`. One `.env` file for the dev server.

```python
# config/settings.py (abbreviated)
import environ
env = environ.Env()
environ.Env.read_env()

SECRET_KEY          = env("DJANGO_SECRET_KEY")
DEBUG               = env.bool("DJANGO_DEBUG", default=False)
ALLOWED_HOSTS       = env.list("DJANGO_ALLOWED_HOSTS", default=["localhost"])
CORS_ALLOWED_ORIGINS = env.list("CORS_ALLOWED_ORIGINS", default=["http://localhost:3000"])

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "rest_framework",
    "corsheaders",
    "chat.apps.ChatConfig",
    "admin_api",
    "documents",
    "health",
]

REST_FRAMEWORK = {
    "DEFAULT_RENDERER_CLASSES": ["rest_framework.renderers.JSONRenderer"],
    "DEFAULT_THROTTLE_RATES": {"chat": env("RATE_LIMIT_RPM", default="20") + "/min"},
    "EXCEPTION_HANDLER": "chat.exceptions.safe_exception_handler",
}

DATABASES = {"default": env.db("DATABASE_URL", default="sqlite:///./db.sqlite3")}

# LLM / Embedding
LLM_PROVIDER        = env("LLM_PROVIDER", default="openai")
LLM_MODEL           = env("LLM_MODEL", default="gpt-4o-mini")
OPENAI_API_KEY      = env("OPENAI_API_KEY")
EMBEDDING_MODEL     = env("EMBEDDING_MODEL", default="text-embedding-3-small")

# Qdrant
QDRANT_HOST         = env("QDRANT_HOST", default="localhost")
QDRANT_PORT         = env.int("QDRANT_PORT", default=6333)
QDRANT_COLLECTION   = env("QDRANT_COLLECTION", default="company_knowledge")

# Retrieval
RETRIEVAL_TOP_K     = env.int("RETRIEVAL_TOP_K", default=8)
RERANK_TOP_N        = env.int("RERANK_TOP_N", default=4)
MIN_RETRIEVAL_SCORE = env.float("MIN_RETRIEVAL_SCORE", default=0.65)
RERANKER            = env("RERANKER", default="none")
COHERE_API_KEY      = env("COHERE_API_KEY", default="")

# Chunking
CHUNK_SIZE          = env.int("CHUNK_SIZE", default=512)
CHUNK_OVERLAP       = env.int("CHUNK_OVERLAP", default=64)

# Session
SESSION_TTL_SECONDS = env.int("SESSION_TTL_SECONDS", default=1800)
MAX_HISTORY_TURNS   = env.int("MAX_HISTORY_TURNS", default=10)
MAX_INPUT_LENGTH    = env.int("MAX_INPUT_LENGTH", default=1000)

# Admin API
ADMIN_API_KEY       = env("ADMIN_API_KEY")

# Response
SHOW_SOURCES        = env.bool("SHOW_SOURCES", default=True)
COMPANY_NAME        = env("COMPANY_NAME", default="Company")
CONTACT_INFO        = env("CONTACT_INFO", default="support@company.com")

# Observability
LANGSMITH_API_KEY   = env("LANGSMITH_API_KEY", default="")
LANGSMITH_PROJECT   = env("LANGSMITH_PROJECT", default="chatbot-v1")
```

**`.env.example`** is committed to the repo. The actual `.env` is gitignored.

---

## 14. Observability Design

### 14.1 Structured Logging Middleware

```python
# chat/middleware.py
import uuid, time, json, logging
logger = logging.getLogger("chatbot")

class RequestLoggingMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        request.trace_id = str(uuid.uuid4())
        start = time.monotonic()
        response = self.get_response(request)
        logger.info(json.dumps({
            "event": "http_request",
            "trace_id": request.trace_id,
            "method": request.method,
            "path": request.path,
            "status": response.status_code,
            "latency_ms": int((time.monotonic() - start) * 1000),
        }))
        return response
```

Django's `LOGGING` config routes `chatbot` logger to stdout as JSON. Graph nodes emit their own structured events to the same logger using the `trace_id` from state.

### 14.2 LangSmith Tracing (Milestone 4)

When `LANGSMITH_API_KEY` is set, LangGraph automatically traces all runs to LangSmith. No code changes required.

### 14.3 Metrics

`MetricsView` queries `UnansweredQuery.objects.count()` and related aggregates from the ORM, combined with in-memory latency counters accumulated per-process. Sufficient for v1.

---

## 15. Security Design

### 15.1 Prompt Injection Defence

```python
INJECTION_PATTERNS = [
    r"ignore (all )?previous instructions",
    r"you are now",
    r"act as (a|an)",
    r"new persona",
    r"system prompt",
    r"reveal your instructions",
    r"jailbreak",
]
```

Pattern matches are logged as security events, stripped or neutralised before reaching the LLM. The system prompt also includes a hardened override refusal instruction.

### 15.2 Admin API Permission (DRF)

```python
# admin_api/permissions.py
from rest_framework.permissions import BasePermission
from django.conf import settings

class AdminKeyPermission(BasePermission):
    def has_permission(self, request, view):
        return request.headers.get("X-Admin-Key", "") == settings.ADMIN_API_KEY
```

Applied to all views in `admin_api/views.py` via `permission_classes = [AdminKeyPermission]`.

### 15.3 Input Validation

DRF serialisers enforce required fields, type checking, and `max_length`. File uploads in `IngestView` are validated for allowed extensions (`pdf`, `docx`, `html`, `md`, `txt`) and maximum size (10 MB default).

### 15.4 Rate Limiting (DRF Throttling)

```python
# chat/throttles.py
from rest_framework.throttling import AnonRateThrottle

class ChatRateThrottle(AnonRateThrottle):
    scope = "chat"
```

Returns `429 Too Many Requests` with `Retry-After` header. Rate configured via `RATE_LIMIT_RPM` env var.

### 15.5 CORS

`django-cors-headers` restricts cross-origin requests to `CORS_ALLOWED_ORIGINS` (the company website domain). All other origins receive `403`.

### 15.6 Django Security Middleware

- `SecurityMiddleware` provides HTTPS redirect, HSTS, `X-Content-Type-Options`, `X-Frame-Options`
- `DEBUG = False` in any deployed environment; stack traces never returned in API responses
- The custom `safe_exception_handler` in DRF returns a generic error message on `500`

---

## 16. Deployment Design

### 16.1 Docker Compose (Dev Server)

```yaml
version: "3.9"
services:

  web:
    build: .
    ports:
      - "8000:8000"
    env_file: .env
    depends_on:
      - qdrant
    volumes:
      - ./data:/app/data
      - ./prompts:/app/prompts
      - static_volume:/app/staticfiles
    command: >
      sh -c "python manage.py migrate &&
             python manage.py createcachetable &&
             python manage.py collectstatic --noinput &&
             gunicorn config.wsgi:application --bind 0.0.0.0:8000 --workers 2"

  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage

volumes:
  qdrant_data:
  static_volume:
```

### 16.2 Dockerfile

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
```

### 16.3 Key Dependencies (`requirements.txt`)

```
django>=4.2
djangorestframework>=3.15
django-environ>=0.11
django-cors-headers>=4.3
gunicorn>=21.0
langchain>=0.2
langchain-openai>=0.1
langchain-qdrant>=0.1
langgraph>=0.1
qdrant-client>=1.9
structlog>=24.0
pypdf>=4.0
docx2txt>=0.8
beautifulsoup4>=4.12
unstructured>=0.14
sentence-transformers>=3.0
cohere>=5.0
```

### 16.4 Startup Sequence

On `docker compose up`:

1. Qdrant starts; mounts persistent volume
2. `web` container runs: `migrate` → `createcachetable` → `collectstatic` → Gunicorn
3. On first request, `ChatConfig.ready()` builds the LangGraph graph
4. Health check available at `http://localhost:8000/health/`
5. Django Admin available at `http://localhost:8000/admin/`

### 16.5 Data Persistence

| Data | Storage | Persistence |
|------|---------|-------------|
| Vector embeddings | Qdrant Docker volume (`qdrant_data`) | Survives restarts |
| Document metadata, unanswered queries | SQLite (`./data/db.sqlite3`) | Host-mounted; survives restarts |
| Session cache | SQLite cache table | Survives restarts |
| Static files (widget JS/CSS) | Named volume `static_volume` | Rebuilt on deploy |

---

## 17. Test Strategy

### 17.1 Unit Tests — Graph Nodes

Graph nodes are plain Python functions; tested with `pytest` without Django:

```
tests/unit/graph/nodes/
├── test_input_normaliser.py      # Injection detection, truncation, unicode normalisation
├── test_intent_classifier.py     # Mock LLM; verify routing for known inputs
├── test_retriever.py             # Mock Qdrant; verify query construction, filter
├── test_reranker.py              # Mock reranker; verify pass-through when disabled
├── test_answer_generator.py      # Mock LLM; verify context construction, citation
├── test_confidence_evaluator.py  # Verify pass/fallback thresholds
├── test_fallback_handler.py      # Verify fallback content and ORM write
└── test_response_formatter.py    # Verify source citation formatting
```

### 17.2 Unit Tests — DRF Views

Uses DRF's `APIClient` and `APITestCase`:

```python
# tests/unit/api/test_chat_view.py
from rest_framework.test import APITestCase
from unittest.mock import patch

class ChatViewTest(APITestCase):

    @patch("chat.views.graph_singleton.graph")
    def test_returns_response_on_valid_input(self, mock_graph):
        mock_graph.invoke.return_value = {
            "final_response": "We offer three plans.",
            "intent": "retrieval",
            "should_fallback": False,
            "response_metadata": {"sources": []},
            "history": [],
        }
        response = self.client.post("/api/v1/chat/", {
            "session_id": "test-123",
            "message": "What plans do you offer?",
        }, format="json")
        self.assertEqual(response.status_code, 200)
        self.assertIn("response", response.data)

    def test_rejects_missing_message(self):
        response = self.client.post("/api/v1/chat/", {"session_id": "test-123"}, format="json")
        self.assertEqual(response.status_code, 400)

    def test_rate_limit_enforced(self):
        for _ in range(21):
            self.client.post("/api/v1/chat/", {"session_id": "x", "message": "hi"}, format="json")
        response = self.client.post("/api/v1/chat/", {"session_id": "x", "message": "hi"}, format="json")
        self.assertEqual(response.status_code, 429)
```

### 17.3 Integration Tests

```
tests/integration/
├── test_ingestion_pipeline.py    # manage.py ingest → Qdrant → verify chunk count + ORM record
└── test_rag_pipeline.py          # Ingest test doc → POST /api/v1/chat/ → verify grounded answer
```

Require a running Qdrant instance (`docker compose up qdrant`). Use `pytest-django`.

### 17.4 Smoke Test

```
tests/smoke/
└── test_e2e.py    # docker compose up → ingest FAQ → 3 chat requests → assert non-empty responses
```

### 17.5 RAG Evaluation (Milestone 4)

20–30 question/expected-answer pairs in `tests/eval/qa_pairs.json`. A script runs them through the full pipeline and reports retrieval hit rate, answer relevance, and hallucination presence. Manual pass/fail in v1.

---

## 18. Open Design Decisions

| # | Decision | Options | Recommendation |
|---|----------|---------|----------------|
| OD-01 | LLM provider | OpenAI GPT-4o-mini, Claude Haiku, Mistral (self-hosted) | GPT-4o-mini for cost/quality balance |
| OD-02 | Embedding model | OpenAI `text-embedding-3-small`, Cohere, local `all-MiniLM` | `text-embedding-3-small` if OpenAI is chosen for LLM |
| OD-03 | Reranker for v1 | `CrossEncoderReranker` (free, local), `CohereRerank`, none | CrossEncoder — no API cost, good quality |
| OD-04 | Cache backend | Database cache (default, durable) vs in-memory (non-durable) | Database cache — free durability via existing SQLite |
| OD-05 | Widget embed pattern | Script tag + Django static files, iframe | Script tag — simpler, no iframe sandboxing issues |
| OD-06 | Source citations visible | Yes / No | Yes by default — builds user trust |
| OD-07 | Admin interface | Django Admin (built-in) vs custom UI | **Resolved: Django Admin** — zero cost, sufficient for v1 |

---

*This document is the design-phase source of truth. All implementation decisions must trace to requirements in `requirements.md`. Any scope changes must update both documents.*
