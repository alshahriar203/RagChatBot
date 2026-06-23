-- ragbot initial schema.
-- __EMBEDDING_DIM__ is substituted at apply time from RAGBOT_EMBEDDING_DIM
-- (768 for nomic-embed-text). The vector dimension is fixed per-database because
-- pgvector indexes are dimension-specific; changing it requires recreate + reindex.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per ingested PDF.
CREATE TABLE IF NOT EXISTS documents (
    id              UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    source_path     TEXT        NOT NULL UNIQUE,
    source_title    TEXT        NOT NULL,
    file_hash       TEXT        NOT NULL,
    total_pages     INTEGER     NOT NULL,
    chunk_count     INTEGER     NOT NULL DEFAULT 0,
    indexed_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    is_active       BOOLEAN     NOT NULL DEFAULT TRUE,
    embedding_sig   TEXT        NOT NULL,
    metadata        JSONB       NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS documents_active_idx ON documents(is_active) WHERE is_active = TRUE;

-- One row per chunk.
CREATE TABLE IF NOT EXISTS chunks (
    id              UUID         PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     UUID         NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index     INTEGER      NOT NULL,
    page_number     INTEGER      NOT NULL,
    section_path    TEXT[]       NOT NULL DEFAULT '{}',
    content         TEXT         NOT NULL,
    content_hash    TEXT         NOT NULL,
    token_count     INTEGER      NOT NULL,
    embedding       vector(__EMBEDDING_DIM__) NOT NULL,
    metadata        JSONB        NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    UNIQUE (document_id, chunk_index),
    UNIQUE (content_hash)
);

CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks(document_id);
CREATE INDEX IF NOT EXISTS chunks_page_idx        ON chunks(document_id, page_number);

-- Main retrieval index. HNSW: incremental inserts, ~98% recall@10 at defaults.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx ON chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Append-only audit log of ingestion runs.
CREATE TABLE IF NOT EXISTS ingestion_runs (
    id              UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     UUID        REFERENCES documents(id) ON DELETE SET NULL,
    source_path     TEXT        NOT NULL,
    status          TEXT        NOT NULL,                -- ok | error | skipped
    chunk_count     INTEGER     NOT NULL DEFAULT 0,
    tokens_consumed INTEGER     NOT NULL DEFAULT 0,
    duration_ms     INTEGER     NOT NULL DEFAULT 0,
    error_message   TEXT,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Unanswered queries, for content-gap analysis.
CREATE TABLE IF NOT EXISTS unanswered_queries (
    id              UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id      TEXT,
    trace_id        TEXT        NOT NULL,
    query           TEXT        NOT NULL,
    fallback_reason TEXT        NOT NULL,                -- no_retrieval | low_similarity | out_of_scope | llm_refused
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
