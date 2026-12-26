"""Deterministic clause link builder and expansion (Block 5).

Builds `clause_links(from_chunk, to_chunk, relation)` inside each policy_version:
  * 'references'        : chunk explicitly cites another clause_no or Code- ExclXX
  * 'excludes'          : links a benefit/condition chunk that mentions an exclusion code
  * 'waiting_period_for': links a chunk mentioning waiting period terms to waiting_period chunks
  * 'defines'           : links capitalized/defined key terms in a chunk back to definition chunks

Usage:
    python -m src.links build
"""

import re
import sys

from src.db import get_conn
from src.rag import RetrievedChunk

_RE_CODE_REF = re.compile(r"\b(?:Code\s*[-–—:]\s*)?(Excl\s*\d{2})\b", re.IGNORECASE)
_RE_CLAUSE_REF = re.compile(r"\b(?:clause|section)\s+(\d+(?:\.\d+){0,2})\b", re.IGNORECASE)
_KEY_TERMS = (
    "pre-existing disease",
    "day care treatment",
    "room rent",
    "co-payment",
    "deductible",
    "cataract",
    "ayush",
    "hospitalisation",
    "hospitalization",
    "waiting period",
    "medically necessary",
)


def _norm_code(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def build_links_for_version(conn, version_id: int, *, commit: bool = True) -> int:
    """Rebuild clause_links for one version.

    Pass commit=False when calling inside a larger atomic ingestion transaction.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, clause_no, section_type, heading_path, text
            FROM chunks
            WHERE version_id = %s
            ORDER BY id
            """,
            (version_id,),
        )
        rows = cur.fetchall()

        if not rows:
            return 0

        # Clear old links for this version so rebuilding is idempotent.
        chunk_ids = [r[0] for r in rows]
        cur.execute(
            "DELETE FROM clause_links WHERE from_chunk = ANY(%s) OR to_chunk = ANY(%s)",
            (chunk_ids, chunk_ids),
        )

        # Build lookup maps inside this version only.
        by_clause_no: dict[str, int] = {}
        by_excl_code: dict[str, int] = {}
        def_by_term: dict[str, int] = {}
        waiting_chunks: list[int] = []

        for cid, clause_no, sec_type, heading_path, text in rows:
            if clause_no:
                by_clause_no.setdefault(_norm_code(clause_no), cid)
                m = _RE_CODE_REF.search(clause_no)
                if m:
                    by_excl_code.setdefault(_norm_code(m.group(1)), cid)
            m_text = _RE_CODE_REF.search((heading_path or "") + " " + text[:80])
            if m_text and sec_type in ("exclusion", "waiting_period"):
                by_excl_code.setdefault(_norm_code(m_text.group(1)), cid)

            if sec_type == "definition":
                lead = text[:80].lower()
                for term in _KEY_TERMS:
                    if lead.startswith(term) or f" {term} " in lead:
                        def_by_term.setdefault(term, cid)
            if sec_type == "waiting_period":
                waiting_chunks.append(cid)

        edges: set[tuple[int, int, str]] = set()
        for cid, _, sec_type, _, text in rows:
            low = text.lower()
            # 1. Explicit exclusion code references (e.g., Excl01, Excl02)
            for m in _RE_CODE_REF.finditer(text):
                target = by_excl_code.get(_norm_code(m.group(1)))
                if target and target != cid:
                    edges.add((cid, target, "excludes"))

            # 2. Explicit clause number references
            for m in _RE_CLAUSE_REF.finditer(text):
                target = by_clause_no.get(_norm_code(m.group(1)))
                if target and target != cid:
                    edges.add((cid, target, "references"))

            # 3. Term -> Definition links
            if sec_type != "definition":
                for term, target in def_by_term.items():
                    if term in low and target != cid:
                        edges.add((cid, target, "defines"))

            # 4. Benefit mentioning waiting period -> primary waiting period clause (if any)
            if sec_type == "benefit" and "waiting period" in low and waiting_chunks:
                target = waiting_chunks[0]
                if target != cid:
                    edges.add((cid, target, "waiting_period_for"))

        if edges:
            cur.executemany(
                """
                INSERT INTO clause_links (from_chunk, to_chunk, relation)
                VALUES (%s, %s, %s)
                ON CONFLICT DO NOTHING
                """,
                list(edges),
            )
    if commit:
        conn.commit()
    return len(edges)


def build_all_links() -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM policy_versions WHERE is_synthetic = FALSE AND status = 'ready' ORDER BY id"
            )
            versions = [r[0] for r in cur.fetchall()]
        total = 0
        for vid in versions:
            n = build_links_for_version(conn, vid)
            total += n
            print(f"version_id={vid}: {n} clause_links built")
        print(f"Done. total_links={total}")


def expand_linked_clauses(
    conn,
    chunks: list[RetrievedChunk],
    max_extra: int = 3,
) -> list[RetrievedChunk]:
    """Fetch linked definitions/exclusions/waiting periods not already in `chunks`."""
    if not chunks or max_extra <= 0:
        return []
    seen_ids = [c.id for c in chunks]
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, clause_no, section_type, heading_path,
                   page_start, page_end, is_table, text, relation
            FROM (
                SELECT DISTINCT ON (c.id)
                       c.id, c.clause_no, c.section_type, c.heading_path,
                       c.page_start, c.page_end, c.is_table, c.text,
                       cl.relation,
                       CASE cl.relation
                           WHEN 'excludes' THEN 1
                           WHEN 'waiting_period_for' THEN 2
                           WHEN 'modifies' THEN 3
                           ELSE 4
                       END AS rel_rank
                FROM clause_links cl
                JOIN chunks c ON c.id = cl.to_chunk
                WHERE cl.from_chunk = ANY(%s)
                  AND NOT (c.id = ANY(%s))
                  AND cl.relation IN ('excludes', 'waiting_period_for', 'defines', 'modifies')
                ORDER BY c.id, rel_rank
            ) ranked
            ORDER BY rel_rank, id
            LIMIT %s
            """,
            (seen_ids, seen_ids, max_extra),
        )
        rows = cur.fetchall()
    return [
        RetrievedChunk(
            id=r[0],
            clause_no=r[1],
            section_type=r[2],
            heading_path=f"{r[3]} [linked:{r[8]}]" if r[3] else f"[linked:{r[8]}]",
            page_start=r[4],
            page_end=r[5],
            is_table=r[6],
            text=r[7],
            score=0.0,
        )
        for r in rows
    ]


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        build_all_links()
    else:
        print("Usage: python -m src.links build")
        sys.exit(1)
