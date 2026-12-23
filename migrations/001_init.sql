-- 001_init.sql
-- ClauseCheck core schema (PostgreSQL 17 + pgvector 0.8+)
--
-- Design notes:
--   * file_sha256 UNIQUE is the true PDF dedup key; UIN is non-unique & indexed.
--   * is_synthetic lives on policy_versions so filler chunks stay cleanly grouped.
--   * chunks.text is verbatim for quoting; chunks.embed_text = heading_path + text
--     and drives embedding, tsv, and text_hash.
--   * Vector HNSW index is intentionally omitted in Phase 1 (exact search within a
--     single policy is fast and gives 100% recall). Add & benchmark in Phase 2.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS insurers (
    id          BIGSERIAL PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS policies (
    id           BIGSERIAL PRIMARY KEY,
    insurer_id   BIGINT NOT NULL REFERENCES insurers(id),
    product_name TEXT NOT NULL,
    UNIQUE (insurer_id, product_name)
);

CREATE TABLE IF NOT EXISTS policy_versions (
    id           BIGSERIAL PRIMARY KEY,
    policy_id    BIGINT NOT NULL REFERENCES policies(id),
    uin          TEXT,
    filed_on     DATE,
    source_url   TEXT,
    file_sha256  TEXT NOT NULL UNIQUE,
    status       TEXT NOT NULL DEFAULT 'pending'
                 CHECK (status IN ('pending', 'processing', 'ready', 'scanned_skipped', 'failed')),
    is_synthetic BOOLEAN NOT NULL DEFAULT FALSE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_policy_versions_uin
    ON policy_versions(uin);
CREATE INDEX IF NOT EXISTS idx_policy_versions_policy_id
    ON policy_versions(policy_id);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    version_id   BIGINT NOT NULL REFERENCES policy_versions(id) ON DELETE CASCADE,
    clause_no    TEXT,
    section_type TEXT NOT NULL DEFAULT 'other'
                 CHECK (section_type IN ('benefit', 'exclusion', 'waiting_period', 'definition', 'condition', 'other')),
    heading_path TEXT NOT NULL DEFAULT '',
    page_start   INT NOT NULL CHECK (page_start >= 1),
    page_end     INT NOT NULL CHECK (page_end >= page_start),
    is_table     BOOLEAN NOT NULL DEFAULT FALSE,
    text         TEXT NOT NULL,
    embed_text   TEXT NOT NULL,
    text_hash    TEXT NOT NULL,
    embedding    vector(384),
    model_name   TEXT,
    -- When bulk loading with COPY, provide an explicit column list that omits `tsv`.
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(embed_text, ''))) STORED
);

CREATE INDEX IF NOT EXISTS idx_chunks_version_id
    ON chunks(version_id);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv
    ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_text_hash
    ON chunks(text_hash);

CREATE TABLE IF NOT EXISTS clause_links (
    from_chunk BIGINT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    to_chunk   BIGINT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    relation   TEXT NOT NULL
               CHECK (relation IN ('defines', 'excludes', 'waiting_period_for', 'modifies', 'references')),
    PRIMARY KEY (from_chunk, to_chunk, relation)
);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id         BIGSERIAL PRIMARY KEY,
    version_id BIGINT NOT NULL REFERENCES policy_versions(id) ON DELETE CASCADE,
    state      TEXT NOT NULL DEFAULT 'pending'
               CHECK (state IN ('pending', 'running', 'done', 'failed')),
    attempts   INT NOT NULL DEFAULT 0,
    locked_at  TIMESTAMPTZ,
    error      TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_claim
    ON ingestion_jobs(state, locked_at)
    WHERE state IN ('pending', 'running');

-- Wired in Phase 2. Key hashes (version, question, facts, model, prompt_version, retriever_config).
CREATE TABLE IF NOT EXISTS answer_cache (
    cache_key  TEXT PRIMARY KEY,
    version_id BIGINT NOT NULL REFERENCES policy_versions(id) ON DELETE CASCADE,
    answer     JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS query_logs (
    id             BIGSERIAL PRIMARY KEY,
    asked_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    version_id     BIGINT REFERENCES policy_versions(id) ON DELETE SET NULL,
    chunk_ids      BIGINT[] NOT NULL DEFAULT '{}',
    verdict        TEXT,
    ms_by_stage    JSONB NOT NULL DEFAULT '{}'::jsonb,
    cache_key      TEXT,
    cache_hit      BOOLEAN NOT NULL DEFAULT FALSE,
    model_name     TEXT,
    prompt_version TEXT
);

CREATE INDEX IF NOT EXISTS idx_query_logs_asked_at
    ON query_logs(asked_at DESC);
