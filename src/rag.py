"""ClauseCheck QA pipeline (Blocks 2, 4, and 5).

Supports:
  * Retrieval modes: vector | fts | hybrid | hybrid_rerank
  * Linked-clause expansion (`clause_links`)
  * Deterministic waiting-period date math (`src/dates.py`) when facts contain dates
  * Version- & config-safe `answer_cache` (key hashes version, question, facts,
    model, prompt_version, and retriever_config)
  * Automatic verbatim citation verification against retrieved `chunks.text`
  * Stage-by-stage latency logging to `query_logs`
"""

from dataclasses import dataclass
from datetime import date
import hashlib
import json
import re
import time
from typing import Literal

from groq import Groq
from pydantic import BaseModel, Field

from src.config import settings
from src.dates import check_waiting_period
from src.db import get_conn

LLM_TEMPERATURE = 0.0

SYSTEM_PROMPT = """You are ClauseCheck, a cautious health insurance policy wording analyst.
Rules:
1. Answer ONLY from the provided retrieved clauses and any pre-computed DATE CHECK results.
   Do NOT use outside knowledge or invent limits or waiting periods.
2. Trust any pre-computed DATE CHECK block for calendar math instead of doing date arithmetic yourself.
3. This is decision support, never a promise that a claim will be paid.
4. If the clauses do not contain enough evidence OR required facts (e.g. policy start date,
   condition/admission date, sum insured, policy schedule/add-on/rider/portability) are missing,
   set verdict="cant_tell" and list exactly what is missing in `confirm_with_insurer`.
5. Every citation MUST include a short, EXACT VERBATIM quote copied from that chunk's text
   (do NOT paraphrase quotes).
6. Always respond with valid JSON matching this schema:
{
  "verdict": "covered" | "not_covered" | "cant_tell",
  "reasoning": "concise explanation citing clause numbers and page numbers",
  "citations": [
    {"chunk_id": <int>, "clause_no": "<str|null>", "page_start": <int>, "quote": "<exact verbatim substring>"}
  ],
  "confirm_with_insurer": ["item 1", "item 2"]
}
"""


class Citation(BaseModel):
    chunk_id: int
    clause_no: str | None = None
    page_start: int
    quote: str
    verified: bool = False


class AnswerResult(BaseModel):
    verdict: Literal["covered", "not_covered", "cant_tell"]
    reasoning: str
    citations: list[Citation] = Field(default_factory=list)
    confirm_with_insurer: list[str] = Field(default_factory=list)
    citation_check_passed: bool = True
    cache_hit: bool = False
    cache_key: str | None = None
    ms_by_stage: dict[str, float] = Field(default_factory=dict)
    token_usage: dict[str, int] = Field(default_factory=dict)
    retrieved_chunk_ids: list[int] = Field(default_factory=list)


@dataclass(frozen=True)
class RetrievedChunk:
    id: int
    clause_no: str | None
    section_type: str
    heading_path: str
    page_start: int
    page_end: int
    is_table: bool
    text: str
    score: float


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def verify_citations(citations: list[Citation], chunks: list[RetrievedChunk]) -> tuple[list[Citation], bool]:
    """Deterministically verify every quote exists verbatim in its retrieved chunk's text."""
    by_id = {c.id: _norm(c.text) for c in chunks}
    all_ok = True
    checked: list[Citation] = []
    for cit in citations:
        norm_quote = _norm(cit.quote)
        source_text = by_id.get(cit.chunk_id, "")
        ok = bool(source_text) and len(norm_quote) >= 8 and norm_quote in source_text
        if not ok:
            all_ok = False
        checked.append(cit.model_copy(update={"verified": ok}))
    return checked, all_ok


def compute_cache_key(
    *,
    version_id: int,
    question: str,
    facts: dict | str | None,
    retriever_config: dict,
) -> str:
    """Hash version, question, normalized facts (incl. as_of date), LLM model, prompt, and retriever config."""
    payload = {
        "version_id": version_id,
        "question": _norm(question),
        "facts": facts if facts is not None else "",
        "llm_model": settings.groq_model,
        "prompt_version": settings.prompt_version,
        "retriever_config": retriever_config,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _extract_date_notes(facts: dict | str | None, chunks: list[RetrievedChunk]) -> str:
    """Run deterministic date-window checks when `policy_start` or `document_received` & `event_date` are provided."""
    if not facts or not isinstance(facts, dict):
        return ""
    start_key = "document_received" if facts.get("document_received") else "policy_start"
    start_s = facts.get(start_key)
    event_s = facts.get("event_date") or facts.get("as_of_date")
    if not start_s or not event_s:
        return ""
    try:
        p_start = date.fromisoformat(str(start_s))
        ev_date = date.fromisoformat(str(event_s))
    except ValueError:
        return ""

    # Scan retrieved clauses for explicit month/day durations.
    notes: list[str] = []
    seen_durations: set[tuple[str, int]] = set()
    for c in chunks:
        if c.section_type not in ("waiting_period", "benefit", "exclusion", "condition"):
            continue
        for m in re.finditer(r"\b(\d{1,2})\s*(months?|days?)\b", c.text, re.IGNORECASE):
            val = int(m.group(1))
            unit = m.group(2).lower()
            key = ("days" if unit.startswith("day") else "months", val)
            if key in seen_durations or (key[0] == "months" and val not in (12, 24, 36, 48)) or (key[0] == "days" and val not in (30, 90)):
                continue
            seen_durations.add(key)
            chk = (
                check_waiting_period(p_start, ev_date, waiting_days=val)
                if key[0] == "days"
                else check_waiting_period(p_start, ev_date, waiting_months=val)
            )
            notes.append(
                f"- {val} {key[0]} window (from {start_key}={p_start} to {ev_date}, elapsed={chk.elapsed_days}d): "
                f"clearance_date={chk.clearance_date}, cleared={chk.cleared}, remaining_days={chk.remaining_days}"
            )
    return "\n".join(notes)


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for c in chunks:
        label = (
            f"[chunk_id={c.id} | section={c.section_type} | clause={c.clause_no or 'n/a'} "
            f"| pages={c.page_start}-{c.page_end} | heading={c.heading_path}]"
        )
        blocks.append(f"{label}\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def get_ingest_gen(conn, version_id: int) -> int | None:
    with conn.cursor() as cur:
        cur.execute("SELECT ingest_gen FROM policy_versions WHERE id = %s", (version_id,))
        row = cur.fetchone()
    return int(row[0]) if row else None


def read_answer_cache(conn, cache_key: str) -> dict | None:
    """Return cached answer only if its ingest_gen still matches policy_versions.ingest_gen."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT ac.answer
            FROM answer_cache ac
            JOIN policy_versions pv ON pv.id = ac.version_id
            WHERE ac.cache_key = %s
              AND ac.ingest_gen = pv.ingest_gen
            """,
            (cache_key,),
        )
        row = cur.fetchone()
    return row[0] if row else None


def write_answer_cache(
    conn,
    *,
    cache_key: str,
    version_id: int,
    expected_gen: int,
    answer_json: str,
) -> bool:
    """Store cached answer ONLY if policy_versions.ingest_gen still equals expected_gen.

    Uses `FOR SHARE` so a concurrent re-ingestion holding the exclusive row lock
    on policy_versions serializes first; if it commits and increments ingest_gen,
    Postgres re-evaluates the predicate and inserts 0 rows (no stale chunk IDs).
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            WITH locked AS (
                SELECT id, ingest_gen
                FROM policy_versions
                WHERE id = %s
                  AND ingest_gen = %s
                FOR SHARE
            )
            INSERT INTO answer_cache (cache_key, version_id, ingest_gen, answer)
            SELECT %s, locked.id, locked.ingest_gen, %s::jsonb
            FROM locked
            ON CONFLICT (cache_key) DO UPDATE
                SET ingest_gen = EXCLUDED.ingest_gen,
                    answer = EXCLUDED.answer,
                    created_at = now()
                WHERE answer_cache.ingest_gen <= EXCLUDED.ingest_gen
            RETURNING cache_key
            """,
            (version_id, expected_gen, cache_key, answer_json),
        )
        wrote = cur.fetchone() is not None
    return wrote


def _call_groq(question: str, facts: dict | str | None, date_notes: str, chunks: list[RetrievedChunk]) -> tuple[dict, dict[str, float], dict[str, int]]:
    if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
        raise RuntimeError("Set GROQ_API_KEY in .env before calling the LLM (or pass --dry-run).")

    client = Groq(api_key=settings.groq_api_key)
    facts_str = json.dumps(facts, ensure_ascii=False) if isinstance(facts, dict) else (facts or "None provided.")
    date_block = f"\n\nPRE-COMPUTED DATE CHECK (TRUST THIS):\n{date_notes}" if date_notes else ""
    user_msg = (
        f"USER FACTS (synthetic/anonymized):\n{facts_str}{date_block}\n\n"
        f"QUESTION:\n{question}\n\n"
        f"RETRIEVED CLAUSES:\n{_format_context(chunks)}"
    )
    last_exc: Exception | None = None
    api_ms_total = 0.0
    wait_ms_total = 0.0
    retries = 0
    for attempt in range(4):
        t_api = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=settings.groq_model,
                temperature=LLM_TEMPERATURE,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
            )
            api_ms_total += (time.perf_counter() - t_api) * 1000
            raw = resp.choices[0].message.content or "{}"
            usage_obj = getattr(resp, "usage", None)
            token_usage = {
                "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
            }
            return json.loads(raw), {
                "llm_api": round(api_ms_total, 2),
                "llm_wait": round(wait_ms_total, 2),
                "llm_retries": retries,
            }, token_usage
        except Exception as exc:
            api_ms_total += (time.perf_counter() - t_api) * 1000
            last_exc = exc
            if "429" in str(exc) or "rate_limit" in str(exc).lower():
                retries += 1
                sleep_s = 2 ** (attempt + 1)
                wait_ms_total += sleep_s * 1000
                time.sleep(sleep_s)
                continue
            raise
    raise last_exc  # type: ignore[misc]


def _log_query(
    conn,
    *,
    version_id: int,
    chunk_ids: list[int],
    verdict: str,
    ms_by_stage: dict[str, float],
    cache_key: str | None,
    cache_hit: bool,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO query_logs
                (version_id, chunk_ids, verdict, ms_by_stage, cache_key, cache_hit, model_name, prompt_version)
            VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s, %s)
            """,
            (
                version_id,
                chunk_ids,
                verdict,
                json.dumps(ms_by_stage),
                cache_key,
                cache_hit,
                settings.groq_model,
                settings.prompt_version,
            ),
        )
    conn.commit()


def ask(
    version_id: int,
    question: str,
    *,
    facts: dict | str | None = None,
    mode: str = "vector",
    top_k: int = 5,
    candidates_k: int = 25,
    expand_links: bool = False,
    use_cache: bool = False,
    dry_run: bool = False,
) -> tuple[AnswerResult, list[RetrievedChunk]]:
    from src.retriever import retrieve, retriever_config_dict

    cfg = retriever_config_dict(mode, top_k, candidates_k, expand_links)
    cache_key = compute_cache_key(
        version_id=version_id,
        question=question,
        facts=facts,
        retriever_config=cfg,
    )

    with get_conn() as conn:
        # Phase 2 answer cache lookup (off by default during Phase 1 unless --use-cache).
        if use_cache and not dry_run:
            t_c = time.perf_counter()
            cached_payload = read_answer_cache(conn, cache_key)
            if cached_payload:
                ms = {"cache": round((time.perf_counter() - t_c) * 1000, 2)}
                res = AnswerResult(**cached_payload).model_copy(
                    update={"cache_hit": True, "cache_key": cache_key, "ms_by_stage": ms}
                )
                _log_query(
                    conn,
                    version_id=version_id,
                    chunk_ids=res.retrieved_chunk_ids,
                    verdict=res.verdict,
                    ms_by_stage=ms,
                    cache_key=cache_key,
                    cache_hit=True,
                )
                return res, []

        # Capture ingest_gen BEFORE retrieval/LLM so a concurrent re-ingestion
        # prevents stale chunk IDs from being written to answer_cache afterwards.
        start_gen = get_ingest_gen(conn, version_id)

        chunks, ms = retrieve(
            conn,
            version_id,
            question,
            mode=mode,
            top_k=top_k,
            candidates_k=candidates_k,
            expand_links=expand_links,
        )
        chunk_ids = [c.id for c in chunks]

        if dry_run or not chunks:
            return (
                AnswerResult(
                    verdict="cant_tell",
                    reasoning="Dry run (LLM skipped)." if dry_run else "No matching chunks found for this version.",
                    cache_key=cache_key,
                    ms_by_stage=ms,
                    retrieved_chunk_ids=chunk_ids,
                ),
                chunks,
            )

        date_notes = _extract_date_notes(facts, chunks)
        t_llm = time.perf_counter()
        payload, llm_meta, token_usage = _call_groq(question, facts, date_notes, chunks)
        ms["llm"] = round((time.perf_counter() - t_llm) * 1000, 2)
        ms.update(llm_meta)

        raw_citations = [Citation(**c) for c in payload.get("citations", [])]
        verified_cits, all_ok = verify_citations(raw_citations, chunks)

        verdict = payload.get("verdict", "cant_tell")
        if verdict not in ("covered", "not_covered", "cant_tell"):
            verdict = "cant_tell"

        result = AnswerResult(
            verdict=verdict,
            reasoning=payload.get("reasoning", ""),
            citations=verified_cits,
            confirm_with_insurer=payload.get("confirm_with_insurer", []),
            citation_check_passed=all_ok,
            cache_hit=False,
            cache_key=cache_key,
            ms_by_stage=ms,
            token_usage=token_usage,
            retrieved_chunk_ids=chunk_ids,
        )

        if use_cache and start_gen is not None:
            write_answer_cache(
                conn,
                cache_key=cache_key,
                version_id=version_id,
                expected_gen=start_gen,
                answer_json=result.model_dump_json(),
            )

        _log_query(
            conn,
            version_id=version_id,
            chunk_ids=chunk_ids,
            verdict=verdict,
            ms_by_stage=ms,
            cache_key=cache_key,
            cache_hit=False,
        )
        return result, chunks
