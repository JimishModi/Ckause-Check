-- 002_ingest_generation.sql
-- Monotonic per-version generation counter to prevent stale answer_cache writes
-- racing against re-ingestion.
--
-- Flow:
--   * ask() reads policy_versions.ingest_gen BEFORE retrieval/LLM.
--   * Re-ingestion increments ingest_gen (holding the row lock) and deletes
--     answer_cache rows for that version inside the SAME transaction as chunk
--     replacement and clause_links rebuild.
--   * ask()'s cache write locks the policy_versions row FOR SHARE and checks
--     pv.ingest_gen = start_gen; if re-ingestion committed meanwhile, 0 rows
--     are written (stale IDs can never enter answer_cache).

ALTER TABLE policy_versions
    ADD COLUMN IF NOT EXISTS ingest_gen BIGINT NOT NULL DEFAULT 1;

ALTER TABLE answer_cache
    ADD COLUMN IF NOT EXISTS ingest_gen BIGINT NOT NULL DEFAULT 1;
