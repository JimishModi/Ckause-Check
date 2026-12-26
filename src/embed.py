"""Batch embedding pipeline using BAAI/bge-small-en-v1.5 (384-dim, 512-token limit).

Key efficiency & correctness details:
  * Normalizes embeddings (cosine distance <=> matches dot product on unit vectors).
  * Documents are embedded RAW (`embed_text`). Queries use BGE's retrieval prefix
    in `encode_query(...)`. Same model must embed both!
  * Skips chunks already embedded by the same model, and reuses existing vectors
    when another chunk has the exact same (text_hash, model_name).

Usage:
    python -m src.embed
    python -m src.embed --batch-size 64
"""

from __future__ import annotations

import sys
import time
from typing import TYPE_CHECKING

from src.config import settings
from src.db import get_conn

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_MODEL: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        import torch
        from sentence_transformers import SentenceTransformer

        if settings.cpu_threads > 0:
            torch.set_num_threads(settings.cpu_threads)
        print(f"Loading embedding model: {settings.embed_model} (cpu_threads={settings.cpu_threads}) ...")
        _MODEL = SentenceTransformer(settings.embed_model)
        _MODEL.max_seq_length = 512
    return _MODEL


def vec_literal(vec) -> str:
    """Format a 1D float sequence as a pgvector literal '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def encode_query(question: str) -> list[float]:
    model = get_model()
    text = BGE_QUERY_PREFIX + question.strip()
    emb = model.encode(text, normalize_embeddings=True)
    return emb.tolist()


def backfill_embeddings(batch_size: int = 32) -> None:
    t0 = time.perf_counter()
    model_name = settings.embed_model

    with get_conn() as conn:
        # 1. Reuse embeddings for identical (text_hash, model_name) before running CPU inference.
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE chunks c
                SET embedding = src.embedding, model_name = %s
                FROM (
                    SELECT DISTINCT ON (text_hash) text_hash, embedding
                    FROM chunks
                    WHERE embedding IS NOT NULL AND model_name = %s
                ) src
                WHERE c.text_hash = src.text_hash
                  AND (c.embedding IS NULL OR c.model_name IS DISTINCT FROM %s)
                """,
                (model_name, model_name, model_name),
            )
            reused = cur.rowcount
        conn.commit()
        if reused:
            print(f"Reused {reused} existing embeddings via text_hash.")

        # 2. Fetch remaining chunks needing embedding (deduped by text_hash in memory too).
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, text_hash, embed_text
                FROM chunks
                WHERE embedding IS NULL OR model_name IS DISTINCT FROM %s
                ORDER BY version_id, id
                """,
                (model_name,),
            )
            pending = cur.fetchall()

    if not pending:
        print("All chunks are already embedded for", model_name)
        return

    # Deduplicate texts so repeated boilerplate clauses are only encoded once.
    unique_texts: dict[str, str] = {}
    for _, text_hash, embed_text in pending:
        unique_texts.setdefault(text_hash, embed_text)

    hashes = list(unique_texts.keys())
    texts = [unique_texts[h] for h in hashes]
    print(f"Embedding {len(texts)} unique texts covering {len(pending)} chunks (batch_size={batch_size})...")

    model = get_model()
    hash_to_vec: dict[str, str] = {}
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        batch_hashes = hashes[i : i + batch_size]
        embs = model.encode(
            batch_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        for h, emb in zip(batch_hashes, embs):
            hash_to_vec[h] = vec_literal(emb)
        done = min(i + batch_size, len(texts))
        print(f"  encoded {done}/{len(texts)}")

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                UPDATE chunks
                SET embedding = %s::vector, model_name = %s
                WHERE id = %s
                """,
                [(hash_to_vec[h], model_name, cid) for cid, h, _ in pending],
            )
        conn.commit()

    elapsed = time.perf_counter() - t0
    print(f"Done. Embedded {len(pending)} chunks ({len(texts)} unique) in {elapsed:.1f}s.")


if __name__ == "__main__":
    bs = 32
    if "--batch-size" in sys.argv:
        idx = sys.argv.index("--batch-size")
        bs = int(sys.argv[idx + 1])
    backfill_embeddings(batch_size=bs)
