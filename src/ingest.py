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
from src.parser import parse_pdf_to_chunks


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


def ingest_version(conn, version_id: int, pdf_path: Path) -> tuple[str, int]:
    """Parse one PDF and atomically replace its chunks inside a single DB transaction."""
    drafts, is_scanned = parse_pdf_to_chunks(pdf_path)

    with conn.cursor() as cur:
        if is_scanned:
            cur.execute(
                "UPDATE policy_versions SET status = 'scanned_skipped' WHERE id = %s",
                (version_id,),
            )
            conn.commit()
            return "scanned_skipped", 0

        if not drafts:
            cur.execute(
                "UPDATE policy_versions SET status = 'failed' WHERE id = %s",
                (version_id,),
            )
            conn.commit()
            return "failed", 0

        # Idempotent replace: wipe any partial chunks from an earlier attempt.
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

        cur.execute(
            "UPDATE policy_versions SET status = 'ready' WHERE id = %s",
            (version_id,),
        )
    conn.commit()
    return "ready", len(drafts)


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
