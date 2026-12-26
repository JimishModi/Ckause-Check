# ClauseCheck Learning Log

Every major bug, root cause, fix, and measured metric from building ClauseCheck.
*(Follows the Report Appendix template.)*

---

## Entry 01: Setup, Docker engine, and retired Groq model (2026-12-23)
**What I changed:** Installed Python 3.12 `.venv`, booted `pgvector/pgvector:pg17` (PostgreSQL 17.12 + pgvector 1.0.0) via Docker Compose, initialized Git, and updated `GROQ_MODEL` in `.env`, `.env.example`, and `src/config.py`.
**Why:** Ensure reproducible local environment, pgvector 0.8+/1.0 features (`halfvec`, iterative scans), and a working pinned LLM model ID.
**Concept, in my own words:** Named Docker volumes keep Postgres data alive across container restarts. Pinning both the embedding model and LLM model prevents silent drift in eval scores or stale cache hits.
**Data size:** 0 rows (schema only — 9 tables created via `migrations/001_init.sql`).
**Metric before -> after:** n/a (setup)
**p95 latency before -> after:** n/a
**What broke and how I fixed it:**
- *Bug 1:* `docker compose up -d` failed with `open //./pipe/dockerDes
ktopLinuxEngine: The system cannot find the file specified`. Root cause: Docker Desktop wasn't running yet. Fixed by starting `Docker Desktop.exe` and waiting for the engine.
- *Bug 2:* Only Python `3.13` was installed (`py -0p`). Fixed by installing Python `3.12` and creating `.venv`.
- *Bug 3:* `python -m src.db migrate\` failed because of a stray trailing backslash. Re-ran without `\`.
- *Bug 4:* Configured `llama-3.3-70b-versatile` returned `available=False` on this Groq account. Queried `client.models.list()` and pinned live `openai/gpt-oss-120b`; verified JSON mode returns `{"ok":true}`.
**Revision question:** Why should `GROQ_MODEL` and `PROMPT_VERSION` both be hashed into `answer_cache.cache_key`?

---

## Entry 02: Sourcing 5 real Policy Wordings & idempotent manifest loader (2026-12-23)
**What I changed:** Downloaded 5 text-selectable Policy Wording PDFs across 3 insurers (HDFC ERGO, The New India Assurance, Star Health — 184 pages total) into `data/raw/` (gitignored), recorded real resolved URLs & verified UINs in `data/manifest.csv`, and implemented streaming SHA-256 + idempotent upserts in `src/manifest.py`.
**Why:** Start with real, messy multi-insurer policy wordings before writing parser rules or automating downloads.
**Concept, in my own words:** `file_sha256 UNIQUE` is the real deduplication key for PDFs (UINs stay non-unique and indexed until checked across more filings). Using `ON CONFLICT ... DO UPDATE ... RETURNING id` returns existing IDs in one round-trip for `insurers`/`policies`, while `ON CONFLICT (file_sha256) DO NOTHING` lets `policy_versions` distinguish newly added vs duplicate rows.
**Data size:** 5 policy versions (`version_id` 1–5), 184 pages.
**Metric before -> after:** Run 1 `inserted=5, skipped=0` -> Run 2 `inserted=0, skipped=5`.
**p95 latency before -> after:** n/a
**What broke and how I fixed it:**
- *Bug 1:* `irdai.gov.in` and `policyholder.gov.in` homepages don't expose individual retail Policy Wordings directly, and insurer marketing menus bury download links. Fixed by locating direct PDF URLs from insurers' mandated public wording disclosures.
- *Bug 2:* ICICI Lombard returned `HTTP 403 Forbidden` to scripted download. Swapped in The New India Assurance so we still have 3 distinct insurers.
- *Bug 3:* Initial downloads accidentally included a marketing brochure (`my:health Suraksha`) and a short CIS (`Senior Citizens Red Carpet`). Inspected file names/sizes/page counts and removed both extras so all 5 files are genuine full Policy Wordings.
**Revision question:** Why stream PDFs in 64 KiB chunks into `hashlib.sha256()` instead of calling `path.read_bytes()`?

---

## Entry 03: Slow table extraction in PyMuPDF (`find_tables`) (2026-12-23)
**What I changed:** Changed `page.find_tables()` to `page.find_tables(strategy="lines_strict")` in `src/parser.py`.
**Why:** Default table detection stalled >60s inside `newindia_topup_mediclaim.pdf` / multi-page Star Health PDFs.
**Concept, in my own words:** `lines_strict` only extracts explicitly bordered grid tables using exact PDF ruling lines, skipping expensive heuristic text-grid inference on decorative vector graphics.
**Data size:** 5 PDFs (184 pages).
**Metric before -> after:** Table extraction + parse time: stalled >90s (cancelled) -> **~47s total** across all 184 pages (HDFC 7.97s, New India 6.75s, Star Arogya 7.16s, Star Comp 14.31s, Star Assure 10.90s).
**p95 latency before -> after:** n/a (offline ingestion).
**What broke and how I fixed it:**
- *Bug:* `python -m src.parser preview` hung past 90s during `find_tables()`. Wrote a per-page timing script (`bench_tables.py`) to isolate the bottleneck and switched to `strategy="lines_strict"`.
**Revision question:** Why exclude detected table bounding boxes from regular body-text extraction?

---

## Entry 04: Repeating headers/footers vs short Roman-numeral bullets (2026-12-23)
**What I changed:** Implemented automatic header/footer removal in `src/parser.py` requiring both `>= 40%` page frequency **and** `len(line) >= 12`.
**Why:** HDFC ERGO repeats company address/CIN/UIN on every page; blindly stripping any line appearing on `>= 40%` of pages would have deleted Star Health's `i.`, `ii.`, `iii.` bullet markers.
**Concept, in my own words:** Data inspection before writing rules catches false positives. Repeated legal boilerplate is long; list markers are short.
**Data size:** 184 pages across 3 insurers.
**Metric before -> after:** Zero repeated address/CIN/UIN headers in chunks while preserving sub-clause markers.
**p95 latency before -> after:** n/a
**What broke and how I fixed it:**
- *Bug found during layout survey:* `('ii.', 12)`, `('i.', 12)`, `('iii.', 10)` showed up in top repeated lines on Star Health PDFs. Adding `len(ln.strip()) >= 12` eliminated the risk immediately.
**Revision question:** What would break in retrieval/quoting if repeating company addresses stayed inside every chunk?

---

## Entry 05: Two-column PDF scrambling & IRDAI `Excl01–03` tagging (2026-12-23)
**What I changed:** Added center-gutter 2-column zone detection `(zone, y)` in `src/parser.py` and separated IRDAI `Excl01–03` (`waiting_period`) from `Excl04+` (`exclusion`) in `_classify_section()`.
**Why:** Auditing real ingested chunks (`topic_map.py`) showed all 3 Star Health PDFs had scrambled sentences across columns, and HDFC `2.5 Cosmetic Surgery (Code- Excl08)` / `2.15 Maternity (Code- Excl18)` were mis-tagged.
**Concept, in my own words:** PDFs store characters by `(x, y)` coordinates, not logical reading order. Sorting strictly by `y` interleaves left and right columns line-by-line. Partitioning lines into `(top full-width, left column, right column, bottom full-width)` restores human reading order.
**Data size:** 5 PDFs -> 637 clean chunks + 60 `clause_links` (after re-ingest).
**Metric before -> after:** Star Health text: scrambled/unreadable -> coherent verbatim clauses. HDFC `Excl08` & `Excl18`: `waiting_period`/`benefit` -> `exclusion`.
**p95 latency before -> after:** n/a
**What broke and how I fixed it:**
- *Bug 1:* Multi-column interleaving on Star Health (`v3`, `v4`, `v5`). Fixed with center-gutter `(zone, y)` sorting.
- *Bug 2:* Substring check matched `excl0` / exclusion-section headings wrongly. Fixed with regex separating `Excl01–03` (waiting periods) from `Excl04+` (exclusions).
- *Also note:* Token counting via `AutoTokenizer.encode(..., truncation=False)` emits a benign `> 512` warning when measuring oversized clauses *before* splitting them under 440 tokens.
**Revision question:** Why keep `chunks.text` verbatim and put `heading_path + "\n" + text` in `embed_text`?

---

## Entry 06: Postgres `SELECT DISTINCT` + `ORDER BY CASE` error (2026-12-23)
**What I changed:** Rewrote `expand_linked_clauses()` in `src/links.py` to use `SELECT DISTINCT ON (c.id) ... rel_rank` inside a subquery ordered by `rel_rank, id`.
**Why:** First end-to-end CLI test with `--expand-links` crashed in Postgres.
**Concept, in my own words:** In SQL, `SELECT DISTINCT` deduplicates the projected output rows, so Postgres forbids ordering by an expression that isn't part of the `SELECT` list. Computing `rel_rank` inside `DISTINCT ON (c.id)` solves both deduplication and priority sorting cleanly.
**Data size:** 637 chunks, 60 `clause_links`.
**Metric before -> after:** Crash (`InvalidColumnReference`) -> clean link expansion in **5.47 ms**.
**p95 latency before -> after:** n/a
**What broke and how I fixed it:**
- *Bug:* `psycopg.errors.InvalidColumnReference: for SELECT DISTINCT, ORDER BY expressions must appear in select list`. Wrapped in subquery with explicit `rel_rank`.
**Revision question:** Why order linked clauses `excludes -> waiting_period_for -> modifies -> defines`?

---

## Entry 07: `websearch_to_tsquery` killing FTS recall (`0.1143 -> 0.8857`) (2026-12-23)
**What I changed:** Replaced `websearch_to_tsquery('english', question)` with stopword-filtered OR `to_tsquery('english', 't1 | t2 | ...')` + `ts_rank_cd(tsv, q, 32)` in `src/retriever.py`, then ran the full dev ablation across all modes.
**Why:** Baseline `fts_v1` scored an abysmal `recall@5 = 0.1143` because Postgres ANDs every non-stopword in natural-language questions (one word like `"bought"` or `"2022"` eliminates every clause).
**Concept, in my own words:** Keyword search over natural-language questions needs OR-matching + ranking so rare exact terms (`Excl01`, `5,000`, `air ambulance`) boost relevance without zeroing out recall on extra conversational words. Combining FTS + vector via Reciprocal Rank Fusion (`1 / (60 + rank)`) merges incompatible score scales cleanly, and a cross-encoder reranks only the top 25 candidates to sharpen rank #1.
**Data size:** 637 real chunks, 40-question dev set (`eval/questions_dev.jsonl`).
**Metric before -> after (dev, top-5):**
- `fts_v1` (AND) `R@5 = 0.1143, MRR = 0.1143` -> `fts_v2` (OR) **`R@5 = 0.8857, MRR = 0.6057`** (+77.1 pts!)
- `vector_v1` `R@5 = 0.9143, MRR = 0.8119` -> `hybrid_v2` **`R@5 = 0.9714, MRR = 0.8286`** (+5.7 pts R@5, rescued `d34` & `d38`!)
- `hybrid_v2` `MRR = 0.8286` -> `hybrid_rerank_v2` **`R@5 = 0.9714, MRR = 0.8548`** (+2.6 pts MRR!)
- `hr_links_v2` (with link expansion) **`R@5 = 0.9714, MRR = 0.8548`**
**p95 latency before -> after (DB retrieval stage):** `vector_v1`: 9.48 ms | `fts_v2`: 5.19 ms | `hybrid_v2`: 13.70 ms | `hybrid_rerank_v2`: 15.74 ms | `hr_links_v2`: 18.99 ms.
**What broke and how I fixed it:**
- *Bug:* `websearch_to_tsquery` defaulted to AND across full sentences, making `hybrid_v1` identical to `vector_v1`. Fixed with `_to_or_tsquery()`.
- *Live QA check:* `version_id=1` with dates `2025-01-01` -> `2026-06-01` correctly returned `NOT_COVERED` (17m < 36m waiting period) with a `VERIFIED` verbatim quote from `chunk=803 clause=1.1 p9`.
**Revision question:** Why is a cross-encoder run only on the top 25 hybrid candidates instead of all chunks?

---

## Entry 08: Phase 2 worker queue kill test & 10k/100k scale benchmarks (2026-12-23)
**What I changed:** Built `src/worker.py` (`FOR UPDATE SKIP LOCKED`, 120s lease, max 3 attempts -> `'failed'`, immediate commit before parsing) and `src/bench.py` (synthetic filler under `is_synthetic=TRUE` dummy version, bulk `COPY`, HNSW & `halfvec` build/query benchmark).
**Why:** Prove crash safety (0 duplicate rows) and measure real Postgres + pgvector scaling tradeoffs.
**Concept, in my own words:** Never hold a DB row lock while doing slow PDF parsing; claim with `SKIP LOCKED`, stamp `locked_at`, and commit immediately. On HNSW, `ef_construction` and `ef_search` trade build/query time for recall; `halfvec` cuts vector storage roughly in half.
**Data size:** 161 chunks (kill test) | 10,637 chunks (10k test) | 100,637 chunks (100k test — *updating after run finishes*).
**Metric before -> after:**
- Worker crash + recovery: `before=161, after=161` -> **0 duplicate rows** (`state=done, attempts=2`).
- Retry exhaustion: missing PDF hit `state=failed` at `attempts=3`.
- 10k bulk `COPY`: **4.0s (2,479 rows/s)**; HNSW (`m=16, ef_construction=64`): built in **6.1s (`21 MB`)**; `EXACT 45.17/69.72 ms` -> `HNSW (ef_search=64) 2.07/6.18 ms`, `ANN recall@10 = 0.7920` (below 95% target — tuned next!).
- *100k `vector(384)` vs `halfvec(384)` results documented in Entry 09 below.*
**What broke and how I fixed it:**
- *Finding:* Default `ef_construction=64, ef_search=64` on 10k perturbed vectors only hit `0.7920` recall@10 (ef=100 -> `0.7880`, ef=200 -> `0.8680`) — tuning `ef_construction` and `ef_search` reveals the real speed-vs-recall curve.
**Revision question:** Why does `EXPLAIN ANALYZE` on a single-policy query (`WHERE version_id = 1`) not benefit much from a global HNSW index?

---

## Entry 09: Docker `/dev/shm` DiskFull on HNSW build, 100k `halfvec` wins & near-copy trap (2026-12-23)
**What I changed:** Added `shm_size: 1gb` to `docker-compose.yml`, set `max_parallel_maintenance_workers = 0` + `maintenance_work_mem = '512MB'` in `src/bench.py`, and ran the full 100k `vector(384)` vs `halfvec(384)` benchmark + `EXPLAIN ANALYZE` + `pg_dump`/`pg_restore` drill.
**Why:** Scale-test PostgreSQL + pgvector 1.0.0 honestly, verify backup/restore works, and catch container memory traps before production.
**Concept, in my own words:** Parallel index builds in Postgres allocate shared memory segments in `/dev/shm`, which defaults to only 64 MB inside Docker. `halfvec(384)` stores 16-bit floats instead of 32-bit floats, cutting HNSW index size by ~43% and keeping the graph hotter in CPU cache.
**Data size:** 100,637 chunks (`table+indexes = 435 MB`), cleaned back to 637 real chunks afterwards.
**Metric before -> after:**
- Bulk `COPY` (100k rows): **41.7s (2,156 rows/s)** with HNSW index dropped beforehand.
- `vector(384)` HNSW (`m=16, ef_construction=128`): build **126.7s**, size **196 MB**, `EXACT 204–219 ms p50` -> `HNSW 8.02/15.91 ms (ef=64)`, `12.95/25.39 ms (ef=250)`.
- `halfvec(384)` HNSW (`m=16, ef_construction=128`): build **121.0s**, size **112 MB (-42.9%!)**, `5.57/10.42 ms (ef=64)`, `7.72/10.91 ms (ef=250)` — **smaller AND faster**.
- Filtered single-policy query (`WHERE version_id = 1` out of 100,637 rows): `Index Scan using idx_chunks_version_id` -> `top-N heapsort (25 kB)` -> **0.696 ms exact recall**!
- `pg_dump` + `pg_restore` drill into scratch DB: exact match restored (`policy_versions=5, chunks=637, clause_links=60, embedded=637`).
**p95 latency before -> after:** Global 100k exact `252–260 ms` -> `halfvec` HNSW **`9.78–10.91 ms`** (~25× faster!); single-policy filtered exact **`0.696 ms`**.
**What broke and how I fixed it:**
- *Bug 1:* `psycopg.errors.DiskFull: could not resize shared memory segment ... to 1070632768 bytes: No space left on device`. Root cause: Docker default `/dev/shm` is 64 MB while `maintenance_work_mem = '1GB'` triggered parallel shared-memory allocation. Fixed permanently with `shm_size: 1gb` in `docker-compose.yml` and safely in `src/bench.py` via `max_parallel_maintenance_workers = 0` + `512MB`.
- *Diagnostic discovery:* Synthetic 100k `ANN recall@10` stayed around `0.42–0.53` even at `ef_search=250`. Why? Perturbing only **200 real seed vectors** into 100,000 rows created **~500 near-copies per cluster**, causing extreme top-10 tie-breaking — confirming the report's warning (p.2) that perturbed filler *cannot* measure real recall at scale.
**Revision question:** Why is a global `halfvec` HNSW index smaller *and* often faster than a full `vector(384)` HNSW index at 100k rows?

---

## Entry 10: First end-to-end `--with-llm` dev eval & error analysis (2026-12-23)
**What I changed:** Added HTTP `429` exponential backoff in `src/rag.py`, ran `python -m src.eval --split dev --mode hybrid_rerank --expand-links --with-llm --tag hr_links_llm_v1` across all 40 dev questions, and audited every mismatch.
**Why:** Measure real end-to-end accuracy (verdict, abstention, verbatim citations) — not just retrieval recall.
**Concept, in my own words:** High `recall@5` is necessary but not sufficient. Error analysis reveals whether misses come from retrieval (`d06`), schema/label mismatch (definition questions forced into `covered`/`cant_tell`), or LLM overconfidence (`d39`).
**Data size:** 637 real chunks, 40 dev questions (`eval/questions_dev.jsonl`), saved to `eval/results/dev_hr_links_llm_v1.json`.
**Metric before -> after:**
- `recall@5`: **97.14%** (target >= 85%)
- `MRR`: **0.8548**
- `verdict_accuracy`: **75.00%** (target >= 75%)
- `abstention_accuracy`: **71.43%** (target >= 80%)
- `citation_check_rate`: **85.00%** (verbatim quote check)
- Category wins: **6/6** exclusion traps, **4/4** dated waiting-period questions, **5/5** pure unanswerable questions!
**p95 latency before -> after (DB retrieval stage):** **24.67 / 39.03 ms** (target < 300 ms).
**What broke and how I fixed it (next iteration notes):**
- *Schema/label discovery:* 6 of the 10 verdict "misses" (`d07, d08, d12, d15, d16, d24`) were **definition** questions labeled `covered`, where the cautious LLM answered `cant_tell` because a definition isn't a coverage verdict. Fix for next pass: add an `informational` verdict class.
- *True misses (4):* `d06` (paraphrase missed retrieval -> guessed `covered`), `d28`/`d35` (answered `covered` when clinical/sub-limit facts were missing), `d39` (hernia without start date -> answered `not_covered` instead of `cant_tell`).
- *Citation check:* 6/40 quotes had minor punctuation/spacing drift (e.g., joined words from PDF line wraps like `36months`). Tighten prompt rule + consider checking whitespace-stripped match separately.
- *429 backoff:* Groq free tier throttled burst calls during the 40-question sweep; exponential backoff kept the run 100% green (`11m41s` wall-clock).
**Revision question:** Why should definition questions NOT share the same verdict label space as `covered` / `not_covered` / `cant_tell`?

---

## Entry 11: Final single-shot holdout evaluation (20 fresh questions) (2026-12-23)
**What I changed:** Added `eval/questions_holdout.jsonl` covering 20 fresh, non-overlapping clauses across all 5 policies (professional vs recreational `Excl09`, `Excl12` alcoholism, `Excl16` unproven treatments, domiciliary/OPD, free-look renewal/portability traps, Star Comprehensive OPD Markdown table limits, AYUSH, and missing-fact/unanswerable traps) and scored **once** with no further tuning.
**Why:** Honest generalization check against the report's targets on unseen clauses.
**Concept, in my own words:** Never tune on the holdout set; if you change prompts/chunking after reading holdout failures, that set becomes dev and you need a new unseen set. With 20 questions (5% per question), scores are indicative.
**Data size:** 637 real chunks, 20 holdout questions (`eval/results/holdout_final_holdout.json`).
**Metric before -> after (holdout vs report targets):**
- `recall@5`: **88.24%** (target >= 85%)
- `MRR`: **0.8137**
- `verdict_accuracy`: **80.00%** — 16/20 (target >= 75%)
- `abstention_accuracy`: **100.00%** — 6/6 (target >= 80%)
- `citation_check_rate`: **75.00%** — 15/20
**p95 latency:** DB retrieval `52.40 / 107.76 ms` (target < 300 ms).
**What broke (recorded honestly — NOT tuned on holdout):**
- `h02` (`R@5 = 0.00`): paraphrase *"inpatient rehab due to alcohol addiction"* missed the terse `Excl12` heading chunk — LLM safely abstained `cant_tell`.
- `h03`, `h07` (`R@5 = 1.00, MRR = 1.00`): retrieved the exact exclusion clause at rank #1, yet LLM still answered `covered` (classic heading/context polarity failure — e.g. `heading_path` should be passed even more clearly, or prompt should flag exclusion headings explicitly).
- `h15` (`R@5 = 1.00, MRR = 1.00`): Star Comprehensive OPD table lookup — LLM mis-answered `not_covered` for Rs. 2,000 vs Rs. 2,100 cap (numeric comparison in tables should be checked in code or double-checked by a stronger prompt).
- `citation_check_rate` (75%): 5/20 quotes had minor PDF spacing/word-wrap differences.
**Revision question:** Why did `h03` and `h07` fail *even though* retrieval placed the exact exclusion clause at rank #1?

---

## Entry 12: Phase 0 housekeeping — unit tests, lazy import, CI, cold vs cached timing (2026-12-26)
**What I changed:**
- Committed the existing `src/ui.py` `sys.path` fix separately (`9d16962`).
- Added `.agents/` and `.claude/` to `.gitignore`.
- Moved `SentenceTransformer` import inside `src/embed.py:get_model()` (with `from __future__ import annotations` + `TYPE_CHECKING`) so pure unit tests don't import `torch`.
- Added `requirements-dev.txt`, `pyproject.toml` (`pythonpath = ["."]`), `.github/workflows/tests.yml` (Python 3.12, `python -m pytest -v`, no LLM key / DB / `torch`), and 4 unit test files in `tests/` (`test_dates.py`, `test_retriever.py`, `test_citations.py`, `test_cache_key.py`).
- Verified `pytest -v` in a fresh venv with only `requirements-dev.txt` installed, timed one cold vs cached QA call (both models warmed first, pre-existing cache row deleted), and ran retrieval-only dev eval (`dev_phase0_check.json`).
**Why:** Establish CI-safe regression tests, verify `answer_cache` hit/miss speedup accurately, and prove the lazy import caused zero retrieval drift.
**Concept, in my own words:** 
**Data size:** 637 real chunks (5 policy versions), 40 dev questions (35 with `needed_terms`), 16 unit tests.
**Metric before -> after:**
- Fresh CI-only venv `pytest -v`: **0 tests -> 16/16 passed in 2.57s** (no `torch`, no DB, no LLM key).
- Cold vs cached timing (`mode=hybrid_rerank, expand_links=True, use_cache=True`, `version_id=1`, `cache_key=e3af6894b2ccb3f7...`, pre-deleted rows=`0`):
  - Cold (`cache_hit=False`): **wall `5300.07 ms`** (`embed=225.51`, `vector=28.44`, `fts=12.69`, `rerank=2895.5`, `links=10.52`, `llm=2056.82`), `verdict=not_covered`, `citation_ok=True`.
  - Cached (`cache_hit=True`): **wall `40.57 ms`** (`cache=3.88 ms`), `verdict=not_covered`, `citation_ok=True` -> **`130.6x` wall speedup**.
- Retrieval-only dev eval (`dev_phase0_check.json` vs `dev_hr_links_v2.json` and `dev_hr_links_llm_v1.json`):
  - `R@5`: `0.9714` -> **`0.9714`** (`34/35`, `0/40` metric diffs).
  - `MRR`: `0.8548` -> **`0.8548`**.
  - vs `dev_hr_links_llm_v1.json`: **`0/40` metric diffs, `0/40` `top_chunk_id` diffs**.
  - vs `dev_hr_links_v2.json`: `16/40` `top_chunk_id` diffs (all on `d01..d16`, exact `+10637` sequence ID shift on `version_id=1` after the earlier worker kill test re-inserted rows; `d17..d40` had `0` diffs).
**p95 latency before -> after:** DB retrieval stage: `18.99 ms` (`dev_hr_links_v2.json`) / `39.03 ms` (`dev_hr_links_llm_v1.json`) -> **`58.07 ms`** (`dev_phase0_check.json`, `p50=12.48 ms`). Cold QA wall `5300.07 ms` -> cached wall **`40.57 ms`** (`cache=3.88 ms`).
**What broke and how I fixed it:**
- First `pytest.exe` run in the fresh CI venv hit `ModuleNotFoundError: No module named 'src'` across all 4 test files because running the `pytest` console script doesn't add repo root to `sys.path`. Fixed with `pyproject.toml` (`pythonpath = ["."]`) and switched CI workflow to `python -m pytest -v`. Re-ran: `16/16` passed.
- Sandbox denied `.git/index.lock` on the separate `src/ui.py` commit; committed outside sandbox (`9d16962`).
- Note: `git remote -v` is empty, so push + GitHub Actions confirmation are waiting on a GitHub remote URL.
**Revision question:** Why did the cached run take `40.57 ms` wall-clock when the Postgres `answer_cache` query itself took only `3.88 ms`?

---

## Entry 13: Phase 1 freeze evaluation — merged dev set, latency relabeling, end-to-end baseline (2026-12-26)
**What I changed:**
- Left `eval/questions_dev.jsonl` and `eval/questions_holdout.jsonl` untouched.
- Created `eval/questions_dev_merged.jsonl` (60 rows: `old_dev=40`, `old_holdout=20`), applying only approved corrections:
  - `h15` question: `'Under Star Comprehensive, is an out-patient consultation (non-dental, non-ophthalmic) up to Rs. 2,000 covered if my Sum Insured is Rs. 10,00,000?'` -> `'Under Star Comprehensive with Sum Insured Rs. 10,00,000, are 7 non-dental, non-ophthalmic OP consultations of Rs. 285 each in one policy period covered?'` (expected stays `covered`; 7x285 = 1,995 <= 2,100 and 285 <= 300).
  - `d01` (`cant_tell`), `d07` (`covered`), `d19` (`covered`), `d28` (`cant_tell`): tagged `is_informational=True` (preserved `original_expected_verdict`; excluded from corrected verdict accuracy, kept in retrieval).
  - `d06` `needed_terms`: `[{'all': ['cataract', 'sub limits']}]` -> `[{'all': ['cataract', '40,000']}, {'all': ['excl02', 'cataract']}]`.
  - `h05` `facts`: `{'policy_start': '2026-01-01', 'event_date': '2026-01-20'}` -> `{'document_received': '2026-01-01', 'event_date': '2026-01-20'}`.
- Updated `src/rag.py:_extract_date_notes()` to accept `document_received` (alongside `policy_start`) and scan `condition` chunks (for free-look clauses).
- Created empty 20-row `eval/questions_holdout_v2.jsonl` + separate dummy `eval/questions_holdout_v2.example.jsonl`.
- Updated `src/eval.py` to support `dev_merged` / `holdout_v2`, explicitly label DB retrieval (`vector+fts+links; excl. embed, rerank, llm`), measure end-to-end latency (`embed -> llm`) + per-stage p50/p95, report `old_dev` and `old_holdout` subsets separately with counts, and report both original-label and corrected verdict accuracy.
- Ran `pytest -v` in fresh CI-only venv (`16/16` passed in `1.20s`) and ran `phase1_baseline --with-llm` on `dev_merged` (`eval/results/dev_merged_phase1_baseline.json`).
**Why:** Freeze a clean, honest 60-question dev baseline before Phase 2 quality fixes, expose true end-to-end latency instead of DB-only timing, and keep an empty holdout_v2 file for blind scoring at the end.
**Concept, in my own words:** 
**Data size:** 637 real chunks (5 policy versions), 60 merged dev questions (`old_dev=40`, `old_holdout=20`, `retrieval_scored=52`).
**Metric before -> after (`phase1_baseline`, `commit=65215c4`):**
- **OVERALL (n=60, retrieval_scored=52):** `R@5=0.9519`, `MRR=0.8606`, verdict (original)=`0.7333 (44/60)`, verdict (corrected, excl. info=4)=`0.7857 (44/56)`, abstention=`0.7778 (14/18)`, citation_check=`0.8500 (51/60)`.
- **SUBSET `old_dev` (n=40, retrieval_scored=35):** `R@5=0.9857`, `MRR=0.8833`, verdict (original)=`0.7250 (29/40)`, verdict (corrected, excl. info=4)=`0.8056 (29/36)`, abstention=`0.7500 (9/12)`, citation_check=`0.8500 (34/40)`.
- **SUBSET `old_holdout` (n=20, retrieval_scored=17):** `R@5=0.8824`, `MRR=0.8137`, verdict (original & corrected, excl. info=0)=`0.7500 (15/20)`, abstention=`0.8333 (5/6)`, citation_check=`0.8500 (17/20)`.
- Spot checks: `h15` (`7 x Rs.285`) = `covered/covered`; `h05` (`document_received`) = `covered/covered`; `d06` = `R@5=0.50` (found sub-limit `40,000`, missed `Excl02` cataract waiting period).
**p95 latency (`phase1_baseline`, overall):**
- DB retrieval only (`vector+fts+links; excl. embed, rerank, llm`): **`p50=24.67 ms / p95=45.30 ms`**.
- End-to-end (`embed -> llm`): **`p50=18,734.24 ms / p95=26,174.71 ms`**.
- Stage p50/p95 (ms): `embed=1778.94/2205.43`, `vector=10.74/21.45`, `fts=7.04/20.94`, `rerank=11946.96/14394.63`, `links=3.88/10.96`, `llm=6393.25/18643.46`.
**What broke and how I fixed it:**
- Hand-checking `h15` caught the Rs. 300 per-consultation cap row inside the Star Comprehensive OPD table, making the old wording ambiguous; fixed wording in `questions_dev_merged.jsonl`.
- Hand-checking `h03` caught a real parser bug: HDFC clause `3.3` (Domiciliary/OPD exclusion) was tagged `section=benefit` with heading `"part of hospitalization claim or day care procedure (Code- Excl14)"` (deferred to Phase 2).
- `d07` (`section=other`, bad heading) and `h18` (`section=other`, bad heading) also spotted for Phase 2.
- Measuring end-to-end latency exposed `rerank` spiking from `~3.1s` (first half) to `~13.2s` (second half) on CPU, plus Groq `llm` latency averaging `6–10s` under free-tier throttling.
**Revision question:** Why did `old_dev` `d06` drop from `R@5=1.00` to `0.50` without changing any retrieval code?

---

## Entry 14: Pre-Phase-2 diagnostics — nondeterminism, citation failures, RAM OOM & Groq TPD limit (2026-12-26)
**What I changed:**
- Marked 10 approved rows `is_informational=True` in `eval/questions_dev_merged.jsonl` only (`d08, d12, d15, d16, d17, d18, d23, d24, d33, d37`; total informational = `14/60`).
- Added pure observability only (zero prompt or retrieval changes): `LLM_TEMPERATURE = 0.0`, `llm_api` / `llm_wait` / `llm_retries` in `src/rag.py`; `git_dirty`, `temperature`, full `citations` list, and `llm_api`/`llm_wait` stats in `src/eval.py`.
- Audited old-holdout verdict flips (`holdout_final_holdout.json` vs `dev_merged_phase1_baseline.json`), power/RAM status, `phase1_baseline` citation failure IDs, and attempted two identical-code LLM evals (`diag_run1`, `diag_run2`).
**Why:** Separate true system errors from hosted-LLM nondeterminism, RAM/thread contention, Groq throttling, and quote-check formatting before touching prompts or retrieval in Phase 2.
**Concept, in my own words:** 
**Data size:** 637 real chunks (5 policy versions), 60 merged dev questions (`14` informational), `d01..d19` (`n=19`) completed in `diag_run1` before Groq TPD hit.
**Metric before -> after:**
- Old-holdout flips (`holdout_final_holdout` -> `phase1_baseline`): **`4/20`**:
  - `h03` (`covered -> cant_tell`), `h10` (`not_covered -> cant_tell`), `h20` (`cant_tell -> covered`): **identical `top_chunk_ids` and identical empty `date_notes`** -> pure LLM nondeterminism at `temperature=0.0`.
  - `h15` (`not_covered -> covered`): `top_chunk_ids` changed because question wording was intentionally corrected.
- `diag_run1` (`d01..d19` completed before TPD limit) vs `phase1_baseline`: **`3/19` verdict flips** at `temperature=0.0`:
  - `d07` (`cant_tell -> covered`), `d12` (`covered -> cant_tell`), `d19` (`cant_tell -> covered`) — all 3 informational; **`0/10`** non-informational rows flipped in `d01..d19` (`9` informational rows: `d01, d07, d08, d12, d15, d16, d17, d18, d19`, leaving `10` non-informational).
  - `diag_run2` NOT run (blocked by Groq 200k TPD limit).
- `phase1_baseline` citation failures (`9/60`): `d12, d27, d29, d31, d32, d37, h06, h12, h13` — `5/9` were `cant_tell` (`unanswerable`/`missing_facts`: `d27, d31, d32, h06, h12`), `4/9` were `covered`/`not_covered` (`d12, d29, d37, h13`). **Honest limit:** `dev_merged_phase1_baseline.json` stored only booleans, not quote text, so exact sub-classification (`formatting` / `altered_words` / `wrong_chunk_id` / `no_citation`) could not be reconstructed for those 9 rows. Full `citations` text is now persisted in `src/eval.py` for all future runs.
**p95 latency (`d01..d19`, `n=19`, `BatteryStatus=2` AC plugged in, `1.41 GB` free RAM, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`):**
- `embed`: `p50=40.51 / p95=91.37 ms` (down from `1778.94 / 2205.43 ms` in `phase1_baseline`).
- `vector`: `p50=7.19 / p95=32.21 ms` | `fts`: `p50=5.33 / p95=16.60 ms` | `links`: `p50=3.20 / p95=6.68 ms`.
- `rerank`: **`p50=2902.10 / p95=3283.69 ms`** (range `2125.91–3454.98 ms`; down from `11946.96 / 14394.63 ms` contention spike!).
- `llm_api`: **`p50=10646.04 / p95=15276.40 ms`** (range `894.98–17539.17 ms` — `d01..d04` were `0.89–1.45s`, then jumped to `6.27–17.54s`!).
- `llm_wait` (429 backoff sleep): **`0.00 / 0.00 ms`** (`retries=0` on all `19/19` calls) -> proves the `10–17s` LLM delay is server-side Groq latency, not client retry sleep.
**What broke and how I fixed it:**
- First `diag_run1` attempt crashed in `reranker.predict()` with `RuntimeError: DefaultCPUAllocator: not enough memory: you tried to allocate 60672000 bytes` (`1.18–1.41 GB` free out of `15.64 GB`; `Memory Compression` `2.6–3.3 GB` + Chrome tabs + IDE + WSL). Running with `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2` avoided the OOM without touching `src/retriever.py`.
- Second `diag_run1` attempt aborted cleanly at `d20` on Groq free-tier **Tokens Per Day (TPD)** limit: `Limit 200000, Used 198108, Requested 2915` (`~2.9k` tokens/question, so 1 full 60-question run uses `~175k` tokens). Needs a quota reset (or smaller subset / approved second model) to finish both full 60-question repeat runs.
- Note: `src/eval.py` now records `"git_dirty": bool` alongside `"commit"` and `"temperature"`.
**Revision question:** Why did `rerank` stay flat at `~2.9–3.3s` with `OMP_NUM_THREADS=2` while `llm_api` jumped 10x from `d01..d04` to `d05..d19` despite `llm_wait=0`?

---

## Entry 15: Phase 2 items 1–2 — atomic clause_links rebuild, race-free cache invalidation, CPU_THREADS & eval --ids (2026-12-26)
**What I changed:**
- Corrected Entry 14 count: `d01..d19` has `9` informational rows (`d01, d07, d08, d12, d15, d16, d17, d18, d19`), leaving **`10`** non-informational rows (`0/10` flipped, not `0/11`).
- Added `migrations/002_ingest_generation.sql` adding `ingest_gen BIGINT NOT NULL DEFAULT 1` to `policy_versions` and `answer_cache`.
- Added `commit: bool = True` to `src/links.py:build_links_for_version()` and extracted shared `replace_version_chunks()` in `src/ingest.py` (used by both CLI `ingest.py` and `worker.py`). Re-ingestion now atomically bumps `ingest_gen` (exclusive row lock), replaces chunks, rebuilds `clause_links`, deletes `answer_cache` rows for that version only, and sets `status='ready'` — rolling back everything on any failure.
- Added `get_ingest_gen()`, `read_answer_cache()`, and `write_answer_cache()` in `src/rag.py` using `FOR SHARE` row locking on `policy_versions` so a query started before re-ingestion cannot write stale chunk IDs after re-ingestion commits (and reads reject mismatched `ingest_gen`).
- Added `CPU_THREADS=2` (`settings.cpu_threads`) in `src/config.py` and `.env.example`, applied lazily via `torch.set_num_threads(...)` in `src/embed.py` and `src/retriever.py`.
- Added `--ids` option (cache forced off, `use_cache=False`) and Groq `token_usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`, `avg_total_per_q`) logging to `src/rag.py` and `src/eval.py`.
- Made `pymupdf` lazy in `src/parser.py` so CI can run Postgres integration tests using only `requirements-dev.txt`.
- Added `tests/test_ingest_tx.py` (5 real Postgres tests: success, forced rollback, sequential stale-cache race, concurrent `FOR SHARE` lock race, mismatched `ingest_gen` read) and added a `pgvector/pgvector:pg17` service container + migrate step to `.github/workflows/tests.yml`.
**Why:** Guarantee atomic ingestion with no dangling/missing links or stale cached chunk IDs under concurrency, keep CI lean with real Postgres testing, document thread limits, and enable budget-safe `--ids` LLM evals under Groq's 200k TPD cap.
**Concept, in my own words:** 
**Data size:** Real policy versions 1–5 untouched (637 chunks); tests run on isolated temporary `is_synthetic=TRUE` rows cleaned up on teardown.
**Metric before -> after:**
- Automated test suite in fresh `requirements-dev.txt`-only venv: `16/16` unit tests -> **`21/21` tests passed in `4.13s`** (`16` unit + `5` real Postgres integration tests).
- Migration `002_ingest_generation.sql` applied cleanly.
- Zero Groq calls executed in this step (`0` tokens used).
**p95 latency before -> after:** n/a (no LLM/retrieval eval change; `eval.py --ids` verified in retrieval-only `fts` mode with zero tokens).
**What broke and how I fixed it:**
- Caught before CI: `src/ingest.py` imported `src/parser.py`, which imported `pymupdf` at module top level (absent from `requirements-dev.txt`). Made `pymupdf` lazy inside `parse_pdf_to_chunks()` and `inspect_pdf()`.
- Corrected Entry 14's non-informational denominator from `0/11` to `0/10`.
**Revision question:** Why does `write_answer_cache()` lock `policy_versions` with `FOR SHARE` instead of only checking `ingest_gen` with a plain `SELECT`?
