"""Synchronous Block-1 ingestion: parse pending policy_versions and store chunks in Postgres.

Each PDF is written atomically in ONE transaction:
  delete old chunks for version_id -> insert all new chunks -> set status = 'ready'
(Phase 2 wraps this same core logic inside FOR UPDATE SKIP LOCKED workers.)

Usage:
    python -m src.ingest
    python -m src.ingest --reparse
"""

from pathlib import Path
import sys

from src.config import ROOT_DIR
from src.db import get_conn
from src.links import build_links_for_version
from src.parser import ChunkDraft, parse_pdf_to_chunks


def _url_to_local_path(source_url: str | None, uin: str | None) -> Path | None:
    """Resolve the local PDF path inside data/raw/ by matching manifest.csv or filename."""
    import csv

    manifest_path = ROOT_DIR / "data" / "manifest.csv"
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if (source_url and row.get("source_url", "").strip() == source_url) or (
                    uin and row.get("uin", "").strip() == uin
                ):
                    p = Path(row["local_path"].strip())
                    return p if p.is_absolute() else ROOT_DIR / p
    return None


def replace_version_chunks(
    conn,
    version_id: int,
    drafts: list[ChunkDraft],
    *,
    is_scanned: bool = False,
) -> tuple[str, int]:
    """Atomically replace chunks, rebuild clause_links, bump ingest_gen, and clear answer_cache.

    Shared by CLI ingest and worker.py. Any failure (including link rebuild failure)
    rolls back the entire transaction so old chunks, links, cache, and status remain.
    """
    try:
        with conn.cursor() as cur:
            if is_scanned:
                cur.execute(
                    """
                    UPDATE policy_versions
                    SET status = 'scanned_skipped', ingest_gen = ingest_gen + 1
                    WHERE id = %s
                    """,
                    (version_id,),
                )
                cur.execute("DELETE FROM answer_cache WHERE version_id = %s", (version_id,))
                conn.commit()
                return "scanned_skipped", 0

            if not drafts:
                cur.execute(
                    "UPDATE policy_versions SET status = 'failed' WHERE id = %s",
                    (version_id,),
                )
                conn.commit()
                return "failed", 0

            # Acquire exclusive row lock on policy_versions first so concurrent cache
            # writes checking `ingest_gen FOR SHARE` serialize and abort if stale.
            cur.execute(
                "UPDATE policy_versions SET ingest_gen = ingest_gen + 1 WHERE id = %s",
                (version_id,),
            )

            # Idempotent replace: cascades old clause_links for this version.
            cur.execute("DELETE FROM chunks WHERE version_id = %s", (version_id,))

            with cur.copy(
                """
                COPY chunks (
                    version_id, clause_no, section_type, heading_path,
                    page_start, page_end, is_table, text, embed_text, text_hash
                ) FROM STDIN
                """
            ) as copy:
                for d in drafts:
                    copy.write_row(
                        (
                            version_id,
                            d.clause_no,
                            d.section_type,
                            d.heading_path,
                            d.page_start,
                            d.page_end,
                            d.is_table,
                            d.text,
                            d.embed_text,
                            d.text_hash,
                        )
                    )

            # Rebuild clause_links inside the SAME transaction (no internal commit).
            build_links_for_version(conn, version_id, commit=False)

            # Invalidate this version's cached answers in the SAME transaction.
            cur.execute("DELETE FROM answer_cache WHERE version_id = %s", (version_id,))

            cur.execute(
                "UPDATE policy_versions SET status = 'ready' WHERE id = %s",
                (version_id,),
            )
        conn.commit()
        return "ready", len(drafts)
    except Exception:
        conn.rollback()
        raise


def ingest_version(conn, version_id: int, pdf_path: Path) -> tuple[str, int]:
    """Parse one PDF (outside DB locks), then commit chunks + links + cache invalidation atomically."""
    drafts, is_scanned = parse_pdf_to_chunks(pdf_path)
    return replace_version_chunks(conn, version_id, drafts, is_scanned=is_scanned)


def run_ingest(reparse: bool = False) -> None:
    where = "" if reparse else "WHERE status = 'pending'"
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT pv.id, p.product_name, pv.uin, pv.source_url
                FROM policy_versions pv
                JOIN policies p ON p.id = pv.policy_id
                {where}
                ORDER BY pv.id
                """
            )
            rows = cur.fetchall()

        if not rows:
            print("No policy versions to ingest.")
            return

        for version_id, product_name, uin, source_url in rows:
            pdf_path = _url_to_local_path(source_url, uin)
            if not pdf_path or not pdf_path.exists():
                print(f"MISSING version_id={version_id} ({product_name}): {pdf_path}")
                continue
            status, count = ingest_version(conn, version_id, pdf_path)
            print(f"{status:15s} version_id={version_id}  chunks={count:4d}  {pdf_path.name}")


if __name__ == "__main__":
    run_ingest(reparse="--reparse" in sys.argv)
