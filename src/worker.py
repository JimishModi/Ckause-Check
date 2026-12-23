"""Phase 2 ingestion queue & worker using Postgres FOR UPDATE SKIP LOCKED.

Key concurrency & idempotency guarantees:
  * Claim a job with `FOR UPDATE SKIP LOCKED`, record `locked_at = now()`,
    increment `attempts`, and COMMIT IMMEDIATELY (never hold DB locks while parsing).
  * Expired leases (`state='running' AND locked_at < now() - lease`) are reclaimed.
  * After MAX_ATTEMPTS (3), a job transitions to terminal state `'failed'`.
  * Writing chunks + status='ready' happens atomically in `ingest_version(...)`,
    so killing a worker mid-job leaves 0 duplicate rows.

Usage:
    python -m src.worker enqueue
    python -m src.worker run --id w1
    python -m src.worker status
"""

import argparse
import sys
import time
import traceback

from src.db import get_conn
from src.ingest import _url_to_local_path, ingest_version

MAX_ATTEMPTS = 3
DEFAULT_LEASE_SECONDS = 120


def enqueue_versions(include_ready: bool = False) -> int:
    status_filter = "('pending', 'failed', 'ready')" if include_ready else "('pending')"
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO ingestion_jobs (version_id, state)
                SELECT pv.id, 'pending'
                FROM policy_versions pv
                WHERE pv.is_synthetic = FALSE
                  AND pv.status IN {status_filter}
                  AND NOT EXISTS (
                      SELECT 1 FROM ingestion_jobs j
                      WHERE j.version_id = pv.id
                        AND j.state IN ('pending', 'running')
                  )
                RETURNING id, version_id
                """
            )
            created = cur.fetchall()
        conn.commit()
    print(f"Enqueued {len(created)} job(s): {created}")
    return len(created)


def claim_next_job(conn, lease_seconds: int = DEFAULT_LEASE_SECONDS) -> tuple[int, int, int] | None:
    """Atomically claim one pending or expired-lease job, then COMMIT immediately.

    Returns: (job_id, version_id, attempts) or None.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            WITH candidate AS (
                SELECT id
                FROM ingestion_jobs
                WHERE attempts < %s
                  AND (
                      state = 'pending'
                      OR (
                          state = 'running'
                          AND locked_at < now() - make_interval(secs => %s)
                      )
                  )
                ORDER BY id
                LIMIT 1
                FOR UPDATE SKIP LOCKED
            )
            UPDATE ingestion_jobs j
            SET state = 'running',
                attempts = j.attempts + 1,
                locked_at = now(),
                updated_at = now()
            FROM candidate
            WHERE j.id = candidate.id
            RETURNING j.id, j.version_id, j.attempts
            """,
            (MAX_ATTEMPTS, lease_seconds),
        )
        row = cur.fetchone()
    # Critical: release the row lock BEFORE doing slow PDF parsing.
    conn.commit()
    return (row[0], row[1], row[2]) if row else None


def _finish_job(conn, job_id: int, attempts: int, error: str | None = None) -> None:
    with conn.cursor() as cur:
        if error is None:
            cur.execute(
                """
                UPDATE ingestion_jobs
                SET state = 'done', locked_at = NULL, error = NULL, updated_at = now()
                WHERE id = %s
                """,
                (job_id,),
            )
        else:
            next_state = "failed" if attempts >= MAX_ATTEMPTS else "pending"
            cur.execute(
                """
                UPDATE ingestion_jobs
                SET state = %s, locked_at = NULL, error = %s, updated_at = now()
                WHERE id = %s
                """,
                (next_state, error[:2000], job_id),
            )
    conn.commit()


def run_worker(worker_id: str, lease_seconds: int = DEFAULT_LEASE_SECONDS, exit_when_empty: bool = True) -> None:
    print(f"[{worker_id}] started (lease={lease_seconds}s, max_attempts={MAX_ATTEMPTS})")
    with get_conn() as conn:
        while True:
            job = claim_next_job(conn, lease_seconds=lease_seconds)
            if job is None:
                if exit_when_empty:
                    print(f"[{worker_id}] queue empty; exiting.")
                    return
                time.sleep(1.0)
                continue

            job_id, version_id, attempts = job
            print(f"[{worker_id}] claimed job={job_id} version_id={version_id} attempt={attempts}")
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT uin, source_url FROM policy_versions WHERE id = %s",
                        (version_id,),
                    )
                    row = cur.fetchone()
                if not row:
                    raise RuntimeError(f"version_id={version_id} not found")
                pdf_path = _url_to_local_path(row[1], row[0])
                if not pdf_path or not pdf_path.exists():
                    raise FileNotFoundError(f"PDF missing for version_id={version_id}: {pdf_path}")

                status, count = ingest_version(conn, version_id, pdf_path)
                _finish_job(conn, job_id, attempts, error=None)
                print(f"[{worker_id}] done job={job_id} status={status} chunks={count}")
            except Exception as exc:
                conn.rollback()
                err = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                _finish_job(conn, job_id, attempts, error=err)
                print(f"[{worker_id}] error job={job_id} attempt={attempts}: {exc}")


def show_status() -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT state, COUNT(*)
                FROM ingestion_jobs
                GROUP BY state
                ORDER BY state
                """
            )
            print("Jobs by state:", cur.fetchall())
            cur.execute(
                """
                SELECT id, version_id, state, attempts, locked_at, left(coalesce(error, ''), 80)
                FROM ingestion_jobs
                ORDER BY id DESC
                LIMIT 15
                """
            )
            for r in cur.fetchall():
                print(" ", r)


def main() -> None:
    p = argparse.ArgumentParser(prog="worker")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_enq = sub.add_parser("enqueue")
    p_enq.add_argument("--include-ready", action="store_true")

    p_run = sub.add_parser("run")
    p_run.add_argument("--id", default="w1")
    p_run.add_argument("--lease", type=int, default=DEFAULT_LEASE_SECONDS)
    p_run.add_argument("--stay", action="store_true", help="Keep polling when empty")

    sub.add_parser("status")

    args = p.parse_args()
    if args.cmd == "enqueue":
        enqueue_versions(include_ready=args.include_ready)
    elif args.cmd == "run":
        run_worker(args.id, lease_seconds=args.lease, exit_when_empty=not args.stay)
    elif args.cmd == "status":
        show_status()
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
