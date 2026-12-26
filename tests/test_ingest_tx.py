"""Integration tests against real Postgres + pgvector (no LLM key, no torch).

Tests:
  1. Atomic re-ingestion rebuilds clause_links, bumps ingest_gen, deletes only that
     version's answer_cache rows, and leaves other versions untouched.
  2. Forced failure inside clause_links rebuild rolls back the ENTIRE transaction:
     old chunks (exact IDs), old links, old cache row, old status, and old ingest_gen remain.
  3. Race test A (sequential): query reads ingest_gen before re-ingestion; write after
     re-ingestion returns False and writes 0 stale rows.
  4. Race test B (concurrent lock serialization): in-flight re-ingestion holds exclusive
     row lock on policy_versions; concurrent cache writer blocks on FOR SHARE, then
     re-checks ingest_gen after commit and returns False (0 stale rows written).
  5. read_answer_cache refuses to serve a row whose ingest_gen != policy_versions.ingest_gen.
"""

import threading
import time
import uuid

import pytest

from src.db import get_conn
from src.ingest import replace_version_chunks
import src.ingest as ingest_mod
from src.parser import make_chunk_draft
from src.rag import get_ingest_gen, read_answer_cache, write_answer_cache


def _sample_drafts(tag: str) -> list:
    return [
        make_chunk_draft(
            clause_no="1.1",
            section_type="waiting_period",
            heading_path="WAITING PERIODS",
            page_start=1,
            page_end=1,
            is_table=False,
            text=f"1.1 Pre-Existing Diseases (Code- Excl01) {tag}: 36 months waiting period.",
        ),
        make_chunk_draft(
            clause_no="2.1",
            section_type="benefit",
            heading_path="BENEFITS",
            page_start=2,
            page_end=2,
            is_table=False,
            text=f"2.1 Hospitalisation cover {tag} subject to Code- Excl01 exclusions.",
        ),
    ]


@pytest.fixture()
def temp_versions():
    """Create two isolated synthetic policy_versions and clean them up after each test."""
    suffix = uuid.uuid4().hex[:10]
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO insurers (name) VALUES (%s) RETURNING id",
                (f"__TEST_INSURER_{suffix}__",),
            )
            ins_id = cur.fetchone()[0]
            cur.execute(
                "INSERT INTO policies (insurer_id, product_name) VALUES (%s, %s) RETURNING id",
                (ins_id, f"__TEST_POLICY_{suffix}__"),
            )
            pol_id = cur.fetchone()[0]
            cur.execute(
                """
                INSERT INTO policy_versions (policy_id, uin, file_sha256, status, is_synthetic)
                VALUES (%s, %s, %s, 'pending', TRUE)
                RETURNING id
                """,
                (pol_id, f"TEST-{suffix}-1", f"sha1_{suffix}"),
            )
            v1 = cur.fetchone()[0]
            cur.execute(
                """
                INSERT INTO policy_versions (policy_id, uin, file_sha256, status, is_synthetic)
                VALUES (%s, %s, %s, 'pending', TRUE)
                RETURNING id
                """,
                (pol_id, f"TEST-{suffix}-2", f"sha2_{suffix}"),
            )
            v2 = cur.fetchone()[0]
        conn.commit()

    yield v1, v2, suffix

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM policy_versions WHERE id = ANY(%s)", ([v1, v2],))
            cur.execute("DELETE FROM policies WHERE id = %s", (pol_id,))
            cur.execute("DELETE FROM insurers WHERE id = %s", (ins_id,))
        conn.commit()


def _snapshot(conn, vid: int) -> dict:
    with conn.cursor() as cur:
        cur.execute("SELECT status, ingest_gen FROM policy_versions WHERE id = %s", (vid,))
        status, gen = cur.fetchone()
        cur.execute("SELECT id, text FROM chunks WHERE version_id = %s ORDER BY id", (vid,))
        chunks = cur.fetchall()
        cids = [r[0] for r in chunks]
        if cids:
            cur.execute(
                """
                SELECT from_chunk, to_chunk, relation
                FROM clause_links
                WHERE from_chunk = ANY(%s) OR to_chunk = ANY(%s)
                ORDER BY from_chunk, to_chunk, relation
                """,
                (cids, cids),
            )
            links = cur.fetchall()
        else:
            links = []
        cur.execute("SELECT cache_key, ingest_gen FROM answer_cache WHERE version_id = %s ORDER BY cache_key", (vid,))
        cache = cur.fetchall()
    return {"status": status, "gen": gen, "chunks": chunks, "links": links, "cache": cache}


def test_ingest_rebuilds_links_bumps_gen_and_clears_only_target_cache(temp_versions):
    v1, v2, suffix = temp_versions
    k1 = f"cache_{suffix}_v1"
    k2 = f"cache_{suffix}_v2"

    with get_conn() as conn:
        status1, count1 = replace_version_chunks(conn, v1, _sample_drafts("genA"))
        assert status1 == "ready" and count1 == 2
        g1 = get_ingest_gen(conn, v1)
        assert g1 == 2

        status2, count2 = replace_version_chunks(conn, v2, _sample_drafts("v2A"))
        assert status2 == "ready" and count2 == 2
        g2 = get_ingest_gen(conn, v2)

        assert write_answer_cache(conn, cache_key=k1, version_id=v1, expected_gen=g1, answer_json='{"verdict":"covered"}')
        assert write_answer_cache(conn, cache_key=k2, version_id=v2, expected_gen=g2, answer_json='{"verdict":"covered"}')
        conn.commit()

        # Re-ingest v1: links rebuilt, gen bumped, v1 cache deleted, v2 cache intact.
        status_re, count_re = replace_version_chunks(conn, v1, _sample_drafts("genB"))
        assert status_re == "ready" and count_re == 2

        s1 = _snapshot(conn, v1)
        s2 = _snapshot(conn, v2)
        assert s1["gen"] == g1 + 1
        assert len(s1["chunks"]) == 2
        assert all("genB" in txt for _, txt in s1["chunks"])
        assert len(s1["links"]) == 1
        assert s1["links"][0][2] == "excludes"
        assert s1["cache"] == []
        assert s2["cache"] == [(k2, g2)]


def test_forced_link_failure_rolls_back_chunks_links_cache_and_gen(temp_versions, monkeypatch):
    v1, _, suffix = temp_versions
    k1 = f"cache_rollback_{suffix}"

    with get_conn() as conn:
        replace_version_chunks(conn, v1, _sample_drafts("original"))
        g1 = get_ingest_gen(conn, v1)
        assert write_answer_cache(conn, cache_key=k1, version_id=v1, expected_gen=g1, answer_json='{"verdict":"not_covered"}')
        conn.commit()
        before = _snapshot(conn, v1)
        assert len(before["chunks"]) == 2
        assert len(before["links"]) == 1
        assert len(before["cache"]) == 1

    def boom(*args, **kwargs):
        raise RuntimeError("forced link failure")

    monkeypatch.setattr(ingest_mod, "build_links_for_version", boom)

    with get_conn() as conn:
        with pytest.raises(RuntimeError, match="forced link failure"):
            replace_version_chunks(conn, v1, _sample_drafts("should_rollback"))
        after = _snapshot(conn, v1)

    assert after == before


def test_stale_cache_write_blocked_after_reingest_sequential(temp_versions):
    v1, _, suffix = temp_versions
    stale_key = f"cache_stale_seq_{suffix}"

    with get_conn() as conn:
        replace_version_chunks(conn, v1, _sample_drafts("initial"))
        start_gen = get_ingest_gen(conn, v1)

        # Re-ingestion runs while query was in flight.
        replace_version_chunks(conn, v1, _sample_drafts("updated"))

        wrote = write_answer_cache(
            conn,
            cache_key=stale_key,
            version_id=v1,
            expected_gen=start_gen,
            answer_json='{"verdict":"covered","retrieved_chunk_ids":[1]}',
        )
        conn.commit()

        assert wrote is False
        assert read_answer_cache(conn, stale_key) is None
        assert _snapshot(conn, v1)["cache"] == []


def test_stale_cache_write_blocked_in_concurrent_row_lock_race(temp_versions):
    v1, _, suffix = temp_versions
    stale_key = f"cache_stale_race_{suffix}"

    with get_conn() as conn:
        replace_version_chunks(conn, v1, _sample_drafts("initial"))
        start_gen = get_ingest_gen(conn, v1)

    ingest_locked = threading.Event()
    writer_result: dict[str, object] = {}

    def in_flight_reingest():
        with get_conn() as c_ing:
            with c_ing.cursor() as cur:
                # Hold exclusive row lock on policy_versions (simulating mid-tx ingest).
                cur.execute("UPDATE policy_versions SET ingest_gen = ingest_gen + 1 WHERE id = %s", (v1,))
                cur.execute("DELETE FROM answer_cache WHERE version_id = %s", (v1,))
                ingest_locked.set()
                time.sleep(0.35)
            c_ing.commit()

    def late_cache_writer():
        assert ingest_locked.wait(timeout=5)
        with get_conn() as c_wr:
            # Must block on FOR SHARE until ingest commits, then abort on bumped ingest_gen.
            writer_result["wrote"] = write_answer_cache(
                c_wr,
                cache_key=stale_key,
                version_id=v1,
                expected_gen=start_gen,
                answer_json='{"verdict":"covered","retrieved_chunk_ids":[999]}',
            )
            c_wr.commit()

    t_ing = threading.Thread(target=in_flight_reingest)
    t_wr = threading.Thread(target=late_cache_writer)
    t_ing.start()
    t_wr.start()
    t_ing.join(timeout=10)
    t_wr.join(timeout=10)

    assert writer_result["wrote"] is False
    with get_conn() as conn:
        assert read_answer_cache(conn, stale_key) is None
        assert _snapshot(conn, v1)["cache"] == []
        assert get_ingest_gen(conn, v1) == start_gen + 1


def test_read_answer_cache_rejects_mismatched_ingest_gen(temp_versions):
    v1, _, suffix = temp_versions
    old_key = f"cache_mismatch_{suffix}"

    with get_conn() as conn:
        cur_gen = get_ingest_gen(conn, v1)
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO answer_cache (cache_key, version_id, ingest_gen, answer) VALUES (%s, %s, %s, %s::jsonb)",
                (old_key, v1, cur_gen - 1, '{"verdict":"covered"}'),
            )
        conn.commit()
        assert read_answer_cache(conn, old_key) is None
