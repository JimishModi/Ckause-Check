"""CSV manifest loader ("Collector: Must" for Phase 1).

Reads data/manifest.csv and registers insurers, policies, and policy_versions
idempotently using file_sha256 as the deduplication key.

Usage:
    python -m src.manifest data/manifest.csv
"""

import csv
from dataclasses import dataclass
from datetime import date
import hashlib
from pathlib import Path
import sys

from src.config import ROOT_DIR
from src.db import get_conn


@dataclass(frozen=True)
class ManifestRow:
    insurer: str
    product_name: str
    uin: str | None
    filed_on: date | None
    source_url: str | None
    local_path: Path


def compute_sha256(path: Path) -> str:
    """Return the lowercase hex SHA-256 digest of a file, streaming in 64 KiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_manifest(csv_path: Path) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            filed_str = (raw.get("filed_on") or "").strip()
            local_raw = (raw["local_path"] or "").strip()
            local_path = Path(local_raw)
            if not local_path.is_absolute():
                local_path = ROOT_DIR / local_path

            rows.append(
                ManifestRow(
                    insurer=raw["insurer"].strip(),
                    product_name=raw["product_name"].strip(),
                    uin=(raw.get("uin") or "").strip() or None,
                    filed_on=date.fromisoformat(filed_str) if filed_str else None,
                    source_url=(raw.get("source_url") or "").strip() or None,
                    local_path=local_path,
                )
            )
    return rows


def register_row(conn, row: ManifestRow) -> tuple[int, bool]:
    """Insert insurer/policy/policy_version inside the caller's transaction.

    Returns: (version_id, inserted_new)
    """
    if not row.local_path.exists():
        raise FileNotFoundError(f"PDF not found: {row.local_path}")

    file_hash = compute_sha256(row.local_path)

    with conn.cursor() as cur:
        # 1. Upsert insurer: no-op DO UPDATE always returns id in one round-trip.
        cur.execute(
            """
            INSERT INTO insurers (name)
            VALUES (%s)
            ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name
            RETURNING id
            """,
            (row.insurer,),
        )
        insurer_id = cur.fetchone()[0]

        # 2. Upsert policy under that insurer.
        cur.execute(
            """
            INSERT INTO policies (insurer_id, product_name)
            VALUES (%s, %s)
            ON CONFLICT (insurer_id, product_name)
            DO UPDATE SET product_name = EXCLUDED.product_name
            RETURNING id
            """,
            (insurer_id, row.product_name),
        )
        policy_id = cur.fetchone()[0]

        # 3. Insert policy_version: DO NOTHING distinguishes new vs duplicate file_sha256.
        cur.execute(
            """
            INSERT INTO policy_versions
                (policy_id, uin, filed_on, source_url, file_sha256, status, is_synthetic)
            VALUES (%s, %s, %s, %s, %s, 'pending', FALSE)
            ON CONFLICT (file_sha256) DO NOTHING
            RETURNING id
            """,
            (policy_id, row.uin, row.filed_on, row.source_url, file_hash),
        )
        inserted_row = cur.fetchone()
        if inserted_row is not None:
            return inserted_row[0], True

        cur.execute(
            "SELECT id FROM policy_versions WHERE file_sha256 = %s",
            (file_hash,),
        )
        return cur.fetchone()[0], False


def load_manifest(csv_path: Path) -> None:
    rows = parse_manifest(csv_path)
    inserted = 0
    skipped = 0

    with get_conn() as conn:
        for row in rows:
            version_id, is_new = register_row(conn, row)
            if is_new:
                inserted += 1
                print(f"added   version_id={version_id}  {row.insurer} / {row.product_name}")
            else:
                skipped += 1
                print(f"skipped version_id={version_id}  (duplicate sha256: {row.local_path.name})")
        conn.commit()

    print(f"Done. inserted={inserted}, skipped={skipped}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m src.manifest data/manifest.csv")
        sys.exit(1)
    load_manifest(Path(sys.argv[1]))
