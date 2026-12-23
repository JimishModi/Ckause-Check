# ClauseCheck

RAG over **versioned Indian health insurance policy wordings** built with PostgreSQL 17, `pgvector` 1.0.0, hybrid search (vector + full-text `GIN` + RRF), cross-encoder reranking, deterministic waiting-period date math, linked-clause expansion, and a Postgres `SKIP LOCKED` ingestion queue.

> **Disclaimer:** Decision support only — never a promise that a claim will be paid. Do not submit real personal names, IDs, or medical records.

---

## Architecture & Key Design Choices

- **Schema** ([migrations/001_init.sql](migrations/001_init.sql)):
  - `file_sha256 UNIQUE` deduplicates exact PDFs; `uin` is **non-unique & indexed** (revised filings can share a UIN).
  - `is_synthetic` lives on `policy_versions` so scale-test filler stays strictly isolated from quality evaluation.
  - `chunks.text` stays **verbatim** for quoting; `chunks.embed_text` (`heading_path + "\n" + text`) drives embeddings, generated `tsv`, and `text_hash`.
  - `answer_cache` hashes `(version_id, question, facts, llm_model, prompt_version, retriever_config)` so tuning never serves stale answers.
- **Stack**:
  - **Python 3.12** venv + **PostgreSQL 17.12 / pgvector 1.0.0** (Docker Compose with `shm_size: 1gb`)
  - **Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim, 512-token limit; chunks capped <= 440 tokens)
  - **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (top-25 hybrid candidates -> top-5)
  - **LLM:** Groq API (`openai/gpt-oss-120b`, structured JSON mode, temperature `0.0`, 429 exponential backoff)
  - **PDF parser:** PyMuPDF (`strategy="lines_strict"` tables, automatic repeating header/footer stripping `len >= 12`, center-gutter 2-column reading order, IRDAI `Excl01–03` waiting-period tagging)

## Corpus (5 Real Policy Wordings, 3 Insurers, 637 Chunks)

| Version ID | Insurer | Product | UIN | Pages | Chunks |
|---:|---|---|---|---:|---:|
| 1 | HDFC ERGO | Arogya Sanjeevani Policy | `HDFHLIP20175V011920` | 29 | 161 |
| 2 | The New India Assurance | New India Top-Up Mediclaim Policy | `NIAHLIP25050V032425` | 34 | 154 |
| 3 | Star Health | Arogya Sanjeevani Insurance Policy | `SHAHLIP26045V042526` | 26 | 64 |
| 4 | Star Health | Star Comprehensive Insurance Policy | `SHAHLIP26044V092526` | 48 | 127 |
| 5 | Star Health | Star Health Assure Insurance Policy | `SHAHLIP26048V032526` | 47 | 131 |

*(Raw PDFs stay in gitignored `data/raw/` and are never republished in this repo.)*

---

## Measured Results

### Retrieval Ablation (40-question dev set)

| Run | Mode | R@5 | MRR | Retrieval p50 / p95 ms |
|---|---|---:|---:|---:|
| `fts_v1` | FTS (`websearch_to_tsquery` AND) | 0.1143 | 0.1143 | 1.01 / 1.79 |
| `fts_v2` | FTS (OR `to_tsquery` + stopwords) | 0.8857 | 0.6057 | 2.33 / 5.19 |
| `vector_v1` | Exact cosine (`bge-small-en-v1.5`) | 0.9143 | 0.8119 | 3.75 / 9.48 |
| `hybrid_v2` | RRF (Vector + OR FTS) | 0.9714 | 0.8286 | 7.23 / 13.70 |
| `hybrid_rerank_v2` | RRF + Cross-Encoder Rerank | **0.9714** | **0.8548** | 7.34 / 15.74 |
| `hr_links_v2` | RRF + Rerank + Linked Clauses | **0.9714** | **0.8548** | 10.36 / 18.99 |

### End-to-End LLM Evaluation (40-question dev set, `hr_links_llm_v1`)

| Metric | Report Target | Measured | Notes |
|---|---:|---:|---|
| `recall@5` | >= 85% | **97.14%** | Hit across 3 insurers |
| `MRR` | — | **0.8548** | After RRF + cross-encoder rerank |
| `verdict_accuracy` | >= 75% | **75.00%** | 30/40 (6/10 misses were definition questions!) |
| `abstention_accuracy` | >= 80% | **71.43%** | 5/5 unanswerable passed; 4 misses on missing facts/sub-limits |
| `citation_check_rate` | — | **85.00%** | Exact normalized verbatim match |
| Retrieval p50 / p95 ms | < 300 ms | **24.67 / 39.03 ms** | DB stage (excl. rerank & LLM) |
| Kill-test duplicate rows | 0 | **0** | Passed crash + retry exhaustion |

*(Note: 6/6 exclusion traps, 4/4 dated waiting-period checks, and 5/5 pure unanswerable questions scored **100%**. Adding a 4th verdict `informational` for definition questions separates wording lookups from claim verdicts.)*

### Final Holdout Evaluation (20 fresh questions, single-shot, `final_holdout`)

| Metric | Report Target | Holdout Measured | Status |
|---|---:|---:|---|
| `recall@5` | >= 85% | **88.24%** | Beat (+3.2 pts) |
| `MRR` | — | **0.8137** | Strong |
| `verdict_accuracy` | >= 75% | **80.00%** (16/20) | Beat (+5.0 pts) |
| `abstention_accuracy` | >= 80% | **100.00%** (6/6) | Perfect |
| `citation_check_rate` | — | **75.00%** (15/20) | Exact verbatim check |
| Retrieval p50 / p95 ms | < 300 ms | **52.40 / 107.76 ms** | 2.8× under target |

*(Note: drafted from the PDFs without tuning — treat 20-question percentages as indicative, where 1 question = 5%. Spot-check a few labels against the raw PDFs before citing externally. Saved in `eval/results/holdout_final_holdout.json`.)*

### Phase 2 Reliability & Scale Benchmarks
- **Worker crash recovery (`FOR UPDATE SKIP LOCKED`)**: simulated expired lease mid-job -> reclaimed by second worker -> **0 duplicate rows** (`161 -> 161`), `state=done, attempts=2`.
- **Retry exhaustion**: missing PDF job transitioned cleanly to `state='failed'` at `attempts=3`.
- **Bulk `COPY` throughput**: 10,000 rows in `4.0s` (`2,479 rows/s`); 100,000 rows in `41.7s` (`2,156 rows/s`, HNSW dropped beforehand).
- **100,637-row HNSW benchmark** (`m=16, ef_construction=128`, synthetic filler under `is_synthetic=TRUE`):

| Index | Build Time | Index Size | p50 / p95 ms (`ef=64`) | p50 / p95 ms (`ef=250`) |
|---|---:|---:|---:|---:|
| Exact scan | — | — | 219.20 / 260.77 | 212.42 / 256.38 |
| `vector(384)` HNSW | 126.7s | 196 MB | 8.02 / 15.91 | 12.95 / 25.39 |
| `halfvec(384)` HNSW | 121.0s | **112 MB (-42.9%)** | **5.57 / 10.42** | **7.72 / 10.91** |

- **Filtered single-policy `EXPLAIN ANALYZE`** (`WHERE version_id = 1` out of 100,637 rows): Postgres chose `Index Scan using idx_chunks_version_id` -> `top-N heapsort (25 kB)` -> **`0.696 ms` exact recall**.
- **Backup & restore drill**: `pg_dump -Fc` -> `pg_restore` into scratch DB matched exact counts (`policy_versions=5, chunks=637, clause_links=60, embedded=637`).

*(See [LEARNING_LOG.md](LEARNING_LOG.md) for every bug found and fixed — including Docker `/dev/shm` `DiskFull`, 2-column Star Health PDF interleaving, `websearch_to_tsquery` AND recall collapse, and why perturbed synthetic filler cannot measure true ANN recall.)*

---

## Reproducing Locally

```powershell
# 1. Environment & database
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # add GROQ_API_KEY
docker compose up -d
python -m src.db migrate
python -m src.db check

# 2. Load PDFs (put your PDFs in data/raw/ and list them in data/manifest.csv)
python -m src.manifest data/manifest.csv
python -m src.ingest --reparse
python -m src.links build
python -m src.embed --batch-size 32

# 3. Query via CLI (add --dry-run to skip Groq)
python -m src.cli list
python -m src.cli ask --version 1 --question "Is elective cosmetic surgery covered?" --mode hybrid_rerank --expand-links

# 4. Evaluate
python -m src.eval --split dev --mode hybrid_rerank --expand-links --tag hr_links_v2
python -m src.eval --split dev --mode hybrid_rerank --expand-links --with-llm --tag hr_links_llm_v1

# 5. Phase 2 worker queue & scale benchmark
python -m src.worker enqueue --include-ready
python -m src.worker run --id w1
python -m src.bench load --rows 10000
python -m src.bench build-halfvec-hnsw --m 16 --ef-construction 128
python -m src.bench run --queries 50 --ef-search 64
python -m src.bench cleanup

# 6. Optional minimal Streamlit UI (install streamlit first)
# pip install streamlit
# streamlit run src/ui.py
```

## Holdout Evaluation
Write your own 20 untouched questions in `eval/questions_holdout.jsonl` (see [eval/questions_holdout.example.jsonl](eval/questions_holdout.example.jsonl)) and run once at the end:

```powershell
python -m src.eval --split holdout --mode hybrid_rerank --expand-links --with-llm --tag final_holdout
```
