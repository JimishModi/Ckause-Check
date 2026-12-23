"""One-command evaluation harness for ClauseCheck (Blocks 3–5).

Measures retrieval (recall@k, MRR, p50/p95 ms) without calling the LLM by default,
and optionally measures verdict accuracy, abstention accuracy, and citation check rate
with `--with-llm`.

Usage:
    python -m src.eval --split dev --mode vector --tag vector_v1
    python -m src.eval --split dev --mode hybrid --tag hybrid_v1
    python -m src.eval --split dev --mode hybrid_rerank --expand-links --tag hr_links_v1
    python -m src.eval --split holdout --mode hybrid_rerank --expand-links --tag final_v1 --with-llm
"""

import argparse
from datetime import datetime, timezone
import json
import statistics
import subprocess
import sys

from src.config import ROOT_DIR
from src.db import get_conn
from src.embed import encode_query
from src.rag import RetrievedChunk, ask
from src.retriever import retrieve

EVAL_DIR = ROOT_DIR / "eval"
RESULTS_DIR = EVAL_DIR / "results"


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT_DIR,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "uncommitted"


def _chunk_matches_spec(chunk: RetrievedChunk, spec: dict) -> bool:
    hay = f"{chunk.clause_no or ''} {chunk.heading_path} {chunk.text}".lower()
    if "page" in spec and not (chunk.page_start <= spec["page"] <= chunk.page_end):
        return False
    must_have = spec.get("all", [])
    return bool(must_have) and all(term.lower() in hay for term in must_have)


def score_retrieval(chunks: list[RetrievedChunk], q: dict) -> tuple[float, float]:
    needed_ids = q.get("needed_chunk_ids") or []
    needed_specs = q.get("needed_terms") or []
    if not needed_ids and not needed_specs:
        return float("nan"), float("nan")

    total = len(needed_ids) + len(needed_specs)
    hits = 0
    first_rank: int | None = None

    for cid in needed_ids:
        for rank, ch in enumerate(chunks, start=1):
            if ch.id == cid:
                hits += 1
                if first_rank is None or rank < first_rank:
                    first_rank = rank
                break

    for spec in needed_specs:
        for rank, ch in enumerate(chunks, start=1):
            if _chunk_matches_spec(ch, spec):
                hits += 1
                if first_rank is None or rank < first_rank:
                    first_rank = rank
                break

    return hits / total, (1.0 / first_rank) if first_rank is not None else 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def run_eval(
    split: str,
    tag: str,
    *,
    mode: str = "vector",
    top_k: int = 5,
    candidates_k: int = 25,
    expand_links: bool = False,
    with_llm: bool = False,
) -> None:
    qpath = EVAL_DIR / f"questions_{split}.jsonl"
    if not qpath.exists():
        print(f"Question file not found: {qpath}")
        sys.exit(1)

    questions = [
        json.loads(line)
        for line in qpath.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not questions:
        print(f"No questions found in {qpath}")
        sys.exit(1)

    recalls: list[float] = []
    mrrs: list[float] = []
    retrieval_ms: list[float] = []
    verdict_hits = 0
    verdict_total = 0
    abstain_hits = 0
    abstain_total = 0
    cit_ok = 0
    cit_total = 0
    details: list[dict] = []

    with get_conn() as conn:
        for q in questions:
            qid = q["id"]
            vid = q["version_id"]
            if with_llm:
                ans, chunks = ask(
                    version_id=vid,
                    question=q["question"],
                    facts=q.get("facts"),
                    mode=mode,
                    top_k=top_k,
                    candidates_k=candidates_k,
                    expand_links=expand_links,
                )
                ret_ms = sum(v for k, v in ans.ms_by_stage.items() if k in ("vector", "fts", "links"))
                cit_total += 1
                if ans.citation_check_passed:
                    cit_ok += 1
                if "expected_verdict" in q:
                    verdict_total += 1
                    if ans.verdict == q["expected_verdict"]:
                        verdict_hits += 1
                    if q["expected_verdict"] == "cant_tell":
                        abstain_total += 1
                        if ans.verdict == "cant_tell":
                            abstain_hits += 1
                pred_verdict = ans.verdict
            else:
                q_vec = None if mode == "fts" else encode_query(q["question"])
                chunks, ms = retrieve(
                    conn,
                    vid,
                    q["question"],
                    mode=mode,
                    top_k=top_k,
                    candidates_k=candidates_k,
                    expand_links=expand_links,
                    query_vec=q_vec,
                )
                ret_ms = sum(v for k, v in ms.items() if k in ("vector", "fts", "links"))
                pred_verdict = None

            retrieval_ms.append(ret_ms)
            rec, rr = score_retrieval(chunks, q)
            if rec == rec:
                recalls.append(rec)
                mrrs.append(rr)

            details.append(
                {
                    "id": qid,
                    "category": q.get("category", "general"),
                    "recall": None if rec != rec else round(rec, 3),
                    "mrr": None if rr != rr else round(rr, 3),
                    "retrieval_ms": round(ret_ms, 2),
                    "expected_verdict": q.get("expected_verdict"),
                    "predicted_verdict": pred_verdict,
                    "top_chunk_ids": [c.id for c in chunks],
                }
            )
            print(
                f"{qid:5s} cat={q.get('category','general'):14s} "
                f"R@{top_k}={('-' if rec!=rec else f'{rec:.2f}'):>4s} "
                f"MRR={('-' if rr!=rr else f'{rr:.2f}'):>4s} "
                f"ret={ret_ms:6.2f}ms"
                + (f"  verdict={pred_verdict}/{q.get('expected_verdict')}" if with_llm else "")
            )

    summary = {
        "tag": tag,
        "split": split,
        "mode": mode,
        "expand_links": expand_links,
        "commit": _git_commit(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "top_k": top_k,
        "with_llm": with_llm,
        "n_questions": len(questions),
        "recall_at_k": round(statistics.mean(recalls), 4) if recalls else None,
        "mrr": round(statistics.mean(mrrs), 4) if mrrs else None,
        "retrieval_p50_ms": _percentile(retrieval_ms, 50),
        "retrieval_p95_ms": _percentile(retrieval_ms, 95),
        "verdict_accuracy": round(verdict_hits / verdict_total, 4) if verdict_total else None,
        "abstention_accuracy": round(abstain_hits / abstain_total, 4) if abstain_total else None,
        "citation_check_rate": round(cit_ok / cit_total, 4) if cit_total else None,
        "details": details,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{split}_{tag}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"SUMMARY  split={split}  tag={tag}  mode={mode}  links={expand_links}  commit={summary['commit']}")
    print(f"  recall@{top_k}:           {summary['recall_at_k']}")
    print(f"  MRR:                {summary['mrr']}")
    print(f"  retrieval p50/p95:  {summary['retrieval_p50_ms']} / {summary['retrieval_p95_ms']} ms")
    if with_llm:
        print(f"  verdict accuracy:   {summary['verdict_accuracy']}")
        print(f"  abstention acc:     {summary['abstention_accuracy']}")
        print(f"  citation check:     {summary['citation_check_rate']}")
    print(f"  saved -> {out.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "holdout"], default="dev")
    p.add_argument("--tag", required=True)
    p.add_argument("--mode", choices=["vector", "fts", "hybrid", "hybrid_rerank"], default="vector")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--candidates-k", type=int, default=25)
    p.add_argument("--expand-links", action="store_true")
    p.add_argument("--with-llm", action="store_true")
    args = p.parse_args()
    run_eval(
        args.split,
        args.tag,
        mode=args.mode,
        top_k=args.top_k,
        candidates_k=args.candidates_k,
        expand_links=args.expand_links,
        with_llm=args.with_llm,
    )
