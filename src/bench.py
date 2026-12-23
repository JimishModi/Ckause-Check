"""Phase 2 scale testing & index benchmarking (10k -> 100k -> 1M synthetic chunks).

All synthetic filler lives under a dedicated dummy `policy_versions` row with
`is_synthetic = TRUE`, so quality evaluation on real policies is never polluted.

Usage:
    python -m src.bench load --rows 10000
    python -m src.bench run --queries 50 --ef-search 64
    python -m src.bench build-hnsw --m 16 --ef-construction 64
    python -m src.bench build-halfvec-hnsw --m 16 --ef-construction 64
    python -m src.bench cleanup
"""

import argparse
import hashlib
import statistics
import time

import numpy as np

from src.config import settings
from src.db import get_conn

SYNTH_UIN = "SYNTH-FILLER-000"
SYNTH_SHA = hashlib.sha256(b"clausecheck-synthetic-filler").hexdigest()


def _ensure_synthetic_version(conn) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO insurers (name)
            VALUES ('__SYNTHETIC__')
            ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name
            RETURNING id
            """
        )
        ins_id = cur.fetchone()[0]
        cur.execute(
            """
            INSERT INTO policies (insurer_id, product_name)
            VALUES (%s, '__SYNTHETIC_FILLER__')
            ON CONFLICT (insurer_id, product_name)
            DO UPDATE SET product_name = EXCLUDED.product_name
            RETURNING id
            """,
            (ins_id,),
        )
        pol_id = cur.fetchone()[0]
        cur.execute(
            """
            INSERT INTO policy_versions
                (policy_id, uin, filed_on, source_url, file_sha256, status, is_synthetic)
            VALUES (%s, %s, NULL, NULL, %s, 'ready', TRUE)
            ON CONFLICT (file_sha256) DO UPDATE SET is_synthetic = TRUE
            RETURNING id
            """,
            (pol_id, SYNTH_UIN, SYNTH_SHA),
        )
        vid = cur.fetchone()[0]
    conn.commit()
    return vid


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def _fmt_vec(arr: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.4f}" for x in arr) + "]"


def cmd_load(target_rows: int, batch_size: int = 5000) -> None:
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()
    with get_conn() as conn:
        # Load real normalized vectors to perturb so cosine geometry isn't purely uniform noise.
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT embedding::text
                FROM chunks c
                JOIN policy_versions pv ON pv.id = c.version_id
                WHERE pv.is_synthetic = FALSE AND c.embedding IS NOT NULL
                LIMIT 200
                """
            )
            seeds = cur.fetchall()

        seed_mat = None
        if seeds:
            seed_mat = np.array(
                [[float(x) for x in s[0].strip("[]").split(",")] for s in seeds],
                dtype=np.float32,
            )

        vid = _ensure_synthetic_version(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks WHERE version_id = %s", (vid,))
            existing = cur.fetchone()[0]

        to_add = max(0, target_rows - existing)
        print(f"Synthetic version_id={vid}: existing={existing}, adding={to_add} (target={target_rows})")
        if to_add == 0:
            return

        inserted = 0
        while inserted < to_add:
            n = min(batch_size, to_add - inserted)
            if seed_mat is not None:
                base = seed_mat[rng.integers(0, len(seed_mat), size=n)]
                noise = rng.normal(0, 0.25, size=(n, settings.embed_dim)).astype(np.float32)
                vecs = base + noise
            else:
                vecs = rng.normal(0, 1.0, size=(n, settings.embed_dim)).astype(np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.maximum(norms, 1e-8)

            with conn.cursor() as cur:
                with cur.copy(
                    """
                    COPY chunks (
                        version_id, clause_no, section_type, heading_path,
                        page_start, page_end, is_table, text, embed_text,
                        text_hash, embedding, model_name
                    ) FROM STDIN
                    """
                ) as copy:
                    for i in range(n):
                        idx = existing + inserted + i
                        txt = f"Synthetic benchmark filler chunk #{idx}. Health insurance policy scale test."
                        h = hashlib.sha256(txt.encode()).hexdigest()
                        copy.write_row(
                            (
                                vid,
                                f"S.{idx}",
                                "other",
                                "Synthetic Filler",
                                1,
                                1,
                                False,
                                txt,
                                f"Synthetic Filler\n{txt}",
                                h,
                                _fmt_vec(vecs[i]),
                                settings.embed_model,
                            )
                        )
            conn.commit()
            inserted += n
            elapsed = time.perf_counter() - t0
            rate = inserted / max(elapsed, 0.001)
            print(f"  loaded {existing + inserted:,}/{target_rows:,} ({rate:,.0f} rows/s)")

    print(f"Done in {time.perf_counter() - t0:.1f}s.")


def cmd_build_hnsw(m: int, ef_construction: int, halfvec: bool = False) -> None:
    idx_name = "idx_chunks_emb_halfvec_hnsw" if halfvec else "idx_chunks_emb_hnsw"
    expr = "(embedding::halfvec(384)) halfvec_cosine_ops" if halfvec else "embedding vector_cosine_ops"
    print(f"Building {idx_name} (m={m}, ef_construction={ef_construction})...")
    t0 = time.perf_counter()
    with get_conn() as conn:
        with conn.cursor() as cur:
            # Avoid Docker's default 64MB /dev/shm DiskFull error on parallel HNSW builds.
            cur.execute("SET max_parallel_maintenance_workers = 0")
            cur.execute("SET maintenance_work_mem = '512MB'")
            cur.execute(f"DROP INDEX IF EXISTS {idx_name}")
            cur.execute(
                f"CREATE INDEX {idx_name} ON chunks USING hnsw ({expr}) WITH (m = {m}, ef_construction = {ef_construction})"
            )
            cur.execute("SELECT pg_size_pretty(pg_relation_size(%s))", (idx_name,))
            size = cur.fetchone()[0]
        conn.commit()
    print(f"Built {idx_name} in {time.perf_counter() - t0:.1f}s | index_size={size}")


def cmd_run(n_queries: int, ef_search: int, k: int = 10) -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*), pg_size_pretty(pg_total_relation_size('chunks')) FROM chunks")
            total_rows, tbl_size = cur.fetchone()
            cur.execute(
                """
                SELECT embedding::text FROM chunks
                WHERE embedding IS NOT NULL
                ORDER BY random()
                LIMIT %s
                """,
                (n_queries,),
            )
            q_vecs = [r[0] for r in cur.fetchall()]
            if not q_vecs:
                print("No embeddings found.")
                return

            # 1. Exact baseline (force sequential scan)
            cur.execute("SET enable_indexscan = off")
            cur.execute("SET enable_bitmapscan = off")
            exact_ms: list[float] = []
            exact_ids: list[set[int]] = []
            for qv in q_vecs:
                t0 = time.perf_counter()
                cur.execute(
                    "SELECT id FROM chunks WHERE embedding IS NOT NULL ORDER BY embedding <=> %s::vector LIMIT %s",
                    (qv, k),
                )
                ids = {r[0] for r in cur.fetchall()}
                exact_ms.append((time.perf_counter() - t0) * 1000)
                exact_ids.append(ids)

            # 2. Index scan (HNSW) with iterative_scan enabled (pgvector 0.8+/1.0)
            cur.execute("SET enable_indexscan = on")
            cur.execute("SET enable_bitmapscan = on")
            cur.execute("SET enable_seqscan = off")
            cur.execute(f"SET hnsw.ef_search = {int(ef_search)}")
            try:
                cur.execute("SET hnsw.iterative_scan = relaxed_order")
            except Exception:
                pass

            ann_ms: list[float] = []
            recalls: list[float] = []
            for qv, gt in zip(q_vecs, exact_ids):
                t0 = time.perf_counter()
                cur.execute(
                    "SELECT id FROM chunks WHERE embedding IS NOT NULL ORDER BY embedding <=> %s::vector LIMIT %s",
                    (qv, k),
                )
                ids = {r[0] for r in cur.fetchall()}
                ann_ms.append((time.perf_counter() - t0) * 1000)
                recalls.append(len(ids & gt) / max(len(gt), 1))

            cur.execute("RESET ALL")

    print(f"Rows={total_rows:,} | table+indexes={tbl_size} | k={k} | queries={len(q_vecs)} | ef_search={ef_search}")
    print(f"  EXACT p50/p95: {_pct(exact_ms, 50):7.2f} / {_pct(exact_ms, 95):7.2f} ms")
    print(f"  HNSW  p50/p95: {_pct(ann_ms, 50):7.2f} / {_pct(ann_ms, 95):7.2f} ms")
    print(f"  ANN recall@{k}: {statistics.mean(recalls):.4f}")


def cmd_cleanup() -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM policy_versions WHERE is_synthetic = TRUE")
            removed = cur.rowcount
            cur.execute("DROP INDEX IF EXISTS idx_chunks_emb_hnsw")
            cur.execute("DROP INDEX IF EXISTS idx_chunks_emb_halfvec_hnsw")
        conn.commit()
    print(f"Removed {removed} synthetic policy_version(s) (chunks cascaded) and dropped HNSW indexes.")


def main() -> None:
    p = argparse.ArgumentParser(prog="bench")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_load = sub.add_parser("load")
    p_load.add_argument("--rows", type=int, default=10000)
    p_load.add_argument("--batch-size", type=int, default=5000)

    p_hnsw = sub.add_parser("build-hnsw")
    p_hnsw.add_argument("--m", type=int, default=16)
    p_hnsw.add_argument("--ef-construction", type=int, default=64)

    p_hv = sub.add_parser("build-halfvec-hnsw")
    p_hv.add_argument("--m", type=int, default=16)
    p_hv.add_argument("--ef-construction", type=int, default=64)

    p_run = sub.add_parser("run")
    p_run.add_argument("--queries", type=int, default=50)
    p_run.add_argument("--ef-search", type=int, default=64)
    p_run.add_argument("--k", type=int, default=10)

    sub.add_parser("cleanup")

    args = p.parse_args()
    if args.cmd == "load":
        cmd_load(args.rows, batch_size=args.batch_size)
    elif args.cmd == "build-hnsw":
        cmd_build_hnsw(args.m, args.ef_construction, halfvec=False)
    elif args.cmd == "build-halfvec-hnsw":
        cmd_build_hnsw(args.m, args.ef_construction, halfvec=True)
    elif args.cmd == "run":
        cmd_run(args.queries, args.ef_search, k=args.k)
    elif args.cmd == "cleanup":
        cmd_cleanup()


if __name__ == "__main__":
    main()
