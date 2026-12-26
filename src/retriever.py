"""Block 4 retriever: vector, FTS (keyword), RRF hybrid fusion, cross-encoder rerank.

Modes:
  * vector        : exact cosine search filtered by version_id (Block 2 baseline)
  * fts           : Postgres tsvector + GIN keyword search (exact terms, codes, UINs)
  * hybrid        : Reciprocal Rank Fusion (RRF) combining vector + FTS
  * hybrid_rerank : hybrid top-N -> cross-encoder rerank down to top-k
"""

import re
import time

from src.config import settings
from src.embed import encode_query, vec_literal
from src.links import expand_linked_clauses
from src.rag import RetrievedChunk

_RERANKER = None
RRF_K = 60
_FTS_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
    "for", "from", "get", "has", "have", "how", "i", "if", "in", "into", "is",
    "it", "its", "many", "me", "my", "no", "not", "of", "on", "or", "our", "past",
    "policy", "plan", "per", "shall", "that", "the", "their", "them", "there",
    "this", "to", "under", "up", "was", "were", "what", "when", "where", "which",
    "who", "will", "with", "would", "you", "your", "covered", "cover", "expenses",
    "treatment", "claim", "insurance",
}


def _to_or_tsquery(question: str) -> str:
    """Convert natural-language question into an OR tsquery so one missing word doesn't kill recall."""
    # Extract alphanumeric tokens, keep hyphenated codes like Excl01 intact.
    tokens = re.findall(r"[A-Za-z0-9]+", question.lower())
    # Drop pure dates/short stopwords so ts_rank_cd rewards domain terms.
    kept = [t for t in tokens if len(t) >= 2 and t not in _FTS_STOPWORDS and not re.fullmatch(r"20\d{2}", t)]
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq = [t for t in kept if not (t in seen or seen.add(t))]
    if not uniq:
        uniq = [t for t in tokens if len(t) >= 2][:6]
    return " | ".join(uniq)


def get_reranker():
    global _RERANKER
    if _RERANKER is None:
        import torch
        from sentence_transformers import CrossEncoder

        if settings.cpu_threads > 0:
            torch.set_num_threads(settings.cpu_threads)
        print(f"Loading reranker model: {settings.rerank_model} (cpu_threads={settings.cpu_threads}) ...")
        _RERANKER = CrossEncoder(settings.rerank_model, max_length=512)
    return _RERANKER


def vector_search(conn, version_id: int, query_vec: list[float], top_k: int = 30) -> list[RetrievedChunk]:
    lit = vec_literal(query_vec)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, clause_no, section_type, heading_path,
                   page_start, page_end, is_table, text,
                   1 - (embedding <=> %s::vector) AS cosine_sim
            FROM chunks
            WHERE version_id = %s
              AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (lit, version_id, lit, top_k),
        )
        rows = cur.fetchall()
    return [
        RetrievedChunk(
            id=r[0], clause_no=r[1], section_type=r[2], heading_path=r[3],
            page_start=r[4], page_end=r[5], is_table=r[6], text=r[7], score=float(r[8]),
        )
        for r in rows
    ]


def fts_search(conn, version_id: int, question: str, top_k: int = 30) -> list[RetrievedChunk]:
    """Postgres full-text search using GIN index on `tsv` (OR tsquery + cover density rank)."""
    or_query = _to_or_tsquery(question)
    if not or_query:
        return []
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, clause_no, section_type, heading_path,
                   page_start, page_end, is_table, text,
                   ts_rank_cd(tsv, q, 32) AS rank_score
            FROM chunks, to_tsquery('english', %s) q
            WHERE version_id = %s
              AND tsv @@ q
            ORDER BY rank_score DESC
            LIMIT %s
            """,
            (or_query, version_id, top_k),
        )
        rows = cur.fetchall()
    return [
        RetrievedChunk(
            id=r[0], clause_no=r[1], section_type=r[2], heading_path=r[3],
            page_start=r[4], page_end=r[5], is_table=r[6], text=r[7], score=float(r[8]),
        )
        for r in rows
    ]


def rrf_fuse(ranked_lists: list[list[RetrievedChunk]], k: int = RRF_K, top_k: int = 25) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion: score(d) = sum(1 / (k + rank_r(d)))."""
    scores: dict[int, float] = {}
    by_id: dict[int, RetrievedChunk] = {}
    for lst in ranked_lists:
        for rank, chunk in enumerate(lst, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(chunk.id, chunk)

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [
        RetrievedChunk(
            id=by_id[cid].id,
            clause_no=by_id[cid].clause_no,
            section_type=by_id[cid].section_type,
            heading_path=by_id[cid].heading_path,
            page_start=by_id[cid].page_start,
            page_end=by_id[cid].page_end,
            is_table=by_id[cid].is_table,
            text=by_id[cid].text,
            score=round(sc, 6),
        )
        for cid, sc in ordered
    ]


def rerank_cross_encoder(
    question: str,
    candidates: list[RetrievedChunk],
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Score (question, heading + text) pairs jointly with a cross-encoder.

    Cross-encoder's 512-token limit covers question AND chunk together, so trim
    chunk text conservatively to ~1600 chars so the pair fits cleanly.
    """
    if not candidates:
        return []
    reranker = get_reranker()
    pairs = [
        (question, f"{c.heading_path}\n{c.text}"[:1600])
        for c in candidates
    ]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)[:top_k]
    return [
        RetrievedChunk(
            id=c.id, clause_no=c.clause_no, section_type=c.section_type,
            heading_path=c.heading_path, page_start=c.page_start, page_end=c.page_end,
            is_table=c.is_table, text=c.text, score=float(s),
        )
        for c, s in ranked
    ]


def retrieve(
    conn,
    version_id: int,
    question: str,
    *,
    mode: str = "hybrid_rerank",
    top_k: int = 5,
    candidates_k: int = 25,
    expand_links: bool = False,
    query_vec: list[float] | None = None,
) -> tuple[list[RetrievedChunk], dict[str, float]]:
    """Run the selected retrieval pipeline and return (chunks, ms_by_stage)."""
    ms: dict[str, float] = {}

    if mode == "fts":
        t0 = time.perf_counter()
        chunks = fts_search(conn, version_id, question, top_k=top_k)
        ms["fts"] = round((time.perf_counter() - t0) * 1000, 2)
    elif mode == "vector":
        if query_vec is None:
            te = time.perf_counter()
            query_vec = encode_query(question)
            ms["embed"] = round((time.perf_counter() - te) * 1000, 2)
        t0 = time.perf_counter()
        chunks = vector_search(conn, version_id, query_vec, top_k=top_k)
        ms["vector"] = round((time.perf_counter() - t0) * 1000, 2)
    elif mode in ("hybrid", "hybrid_rerank"):
        if query_vec is None:
            te = time.perf_counter()
            query_vec = encode_query(question)
            ms["embed"] = round((time.perf_counter() - te) * 1000, 2)
        t0 = time.perf_counter()
        v_hits = vector_search(conn, version_id, query_vec, top_k=candidates_k)
        ms["vector"] = round((time.perf_counter() - t0) * 1000, 2)

        t1 = time.perf_counter()
        f_hits = fts_search(conn, version_id, question, top_k=candidates_k)
        ms["fts"] = round((time.perf_counter() - t1) * 1000, 2)

        fused = rrf_fuse([v_hits, f_hits], k=RRF_K, top_k=candidates_k if mode == "hybrid_rerank" else top_k)
        if mode == "hybrid_rerank":
            t2 = time.perf_counter()
            chunks = rerank_cross_encoder(question, fused, top_k=top_k)
            ms["rerank"] = round((time.perf_counter() - t2) * 1000, 2)
        else:
            chunks = fused
    else:
        raise ValueError(f"Unknown retrieval mode: {mode}")

    if expand_links and chunks:
        t3 = time.perf_counter()
        extra = expand_linked_clauses(conn, chunks, max_extra=3)
        ms["links"] = round((time.perf_counter() - t3) * 1000, 2)
        chunks = chunks + extra

    return chunks, ms


def retriever_config_dict(mode: str, top_k: int, candidates_k: int, expand_links: bool) -> dict:
    """Included in answer_cache.cache_key so tuning never serves stale answers."""
    return {
        "mode": mode,
        "top_k": top_k,
        "candidates_k": candidates_k,
        "expand_links": expand_links,
        "rrf_k": RRF_K,
        "embed_model": settings.embed_model,
        "rerank_model": settings.rerank_model if mode == "hybrid_rerank" else None,
    }
