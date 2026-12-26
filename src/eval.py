"""One-command evaluation harness for ClauseCheck.

Latency labels:
  * `db_retrieval` = vector + fts + links ONLY (excludes embed, rerank, llm)
  * `e2e`          = full wall-clock `ask()` latency (embed -> db -> rerank -> links -> llm)

Reports:
  * Overall recall@k, MRR, DB retrieval p50/p95, end-to-end p50/p95, stage p50/p95
  * Verdict accuracy on BOTH original labels and corrected labels (excluding
    `is_informational=True` rows from verdict accuracy while keeping them in retrieval)
  * Separate subset breakdowns when rows contain a `subset` field (e.g. old_dev, old_holdout)

Usage:
    python -m src.eval --split dev_merged --mode hybrid_rerank --expand-links --with-llm --tag phase1_baseline
"""

import argparse
from datetime import datetime, timezone
import json
import statistics
import subprocess
import sys
import time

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


def _git_dirty() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT_DIR,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return bool(out)
    except Exception:
        return True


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


def _ratio(hits: int, total: int) -> tuple[float | None, str]:
    if total == 0:
        return None, "0/0"
    return round(hits / total, 4), f"{hits}/{total}"


def _aggregate(rows: list[dict], *, with_llm: bool) -> dict:
    recalls = [r["recall"] for r in rows if r["recall"] is not None]
    mrrs = [r["mrr"] for r in rows if r["mrr"] is not None]
    db_ms = [r["db_retrieval_ms"] for r in rows]
    e2e_ms = [r["e2e_ms"] for r in rows if r["e2e_ms"] is not None]

    # Per-stage latency summary
    stage_names = ("embed", "vector", "fts", "rerank", "links", "llm", "llm_api", "llm_wait")
    stage_stats = {}
    for s in stage_names:
        vals = [r["ms_by_stage"][s] for r in rows if s in r.get("ms_by_stage", {})]
        if vals:
            stage_stats[s] = {"p50_ms": _percentile(vals, 50), "p95_ms": _percentile(vals, 95)}
    retry_vals = [r["ms_by_stage"].get("llm_retries", 0) for r in rows if "llm_retries" in r.get("ms_by_stage", {})]
    if retry_vals:
        stage_stats["llm_retries_total"] = int(sum(retry_vals))

    out = {
        "n_questions": len(rows),
        "n_retrieval_scored": len(recalls),
        "recall_at_k": round(statistics.mean(recalls), 4) if recalls else None,
        "mrr": round(statistics.mean(mrrs), 4) if mrrs else None,
        "db_retrieval_p50_ms": _percentile(db_ms, 50),
        "db_retrieval_p95_ms": _percentile(db_ms, 95),
        "e2e_p50_ms": _percentile(e2e_ms, 50) if e2e_ms else None,
        "e2e_p95_ms": _percentile(e2e_ms, 95) if e2e_ms else None,
        "stage_p50_p95_ms": stage_stats,
    }

    if with_llm:
        orig_rows = [r for r in rows if r.get("original_expected_verdict") is not None]
        orig_hits = sum(1 for r in orig_rows if r["predicted_verdict"] == r["original_expected_verdict"])

        corr_rows = [
            r for r in rows
            if r.get("expected_verdict") is not None and not r.get("is_informational", False)
        ]
        corr_hits = sum(1 for r in corr_rows if r["predicted_verdict"] == r["expected_verdict"])

        abst_rows = [r for r in corr_rows if r["expected_verdict"] == "cant_tell"]
        abst_hits = sum(1 for r in abst_rows if r["predicted_verdict"] == "cant_tell")

        cit_rows = [r for r in rows if r.get("citation_check_passed") is not None]
        cit_hits = sum(1 for r in cit_rows if r["citation_check_passed"])

        out["verdict_original"], out["verdict_original_count"] = _ratio(orig_hits, len(orig_rows))
        out["verdict_corrected"], out["verdict_corrected_count"] = _ratio(corr_hits, len(corr_rows))
        out["n_informational_excluded"] = sum(1 for r in rows if r.get("is_informational", False))
        out["abstention_accuracy"], out["abstention_count"] = _ratio(abst_hits, len(abst_rows))
        out["citation_check_rate"], out["citation_count"] = _ratio(cit_hits, len(cit_rows))
        tok_rows = [r["token_usage"] for r in rows if r.get("token_usage")]
        if tok_rows:
            p_tok = sum(t.get("prompt_tokens", 0) for t in tok_rows)
            c_tok = sum(t.get("completion_tokens", 0) for t in tok_rows)
            t_tok = sum(t.get("total_tokens", 0) for t in tok_rows)
            out["token_usage"] = {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
                "avg_total_per_q": round(t_tok / len(tok_rows), 1),
            }

    return out


def run_eval(
    split: str,
    tag: str,
    *,
    mode: str = "vector",
    top_k: int = 5,
    candidates_k: int = 25,
    expand_links: bool = False,
    with_llm: bool = False,
    ids: list[str] | None = None,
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
    if ids:
        want = set(ids)
        found = {q["id"] for q in questions}
        missing = sorted(want - found)
        if missing:
            print(f"Unknown question ID(s) for split={split}: {missing}")
            sys.exit(1)
        questions = [q for q in questions if q["id"] in want]
    if not questions:
        print(f"No questions found in {qpath}")
        sys.exit(1)

    # Warm models before timing so question 1 isn't penalized by cold HF load.
    if mode != "fts":
        from src.embed import get_model
        get_model()
    if mode == "hybrid_rerank":
        from src.retriever import get_reranker
        get_reranker()

    details: list[dict] = []

    with get_conn() as conn:
        for q in questions:
            qid = q["id"]
            vid = q["version_id"]
            orig_exp = q.get("original_expected_verdict", q.get("expected_verdict"))
            is_info = bool(q.get("is_informational", False))

            if with_llm:
                t_start = time.perf_counter()
                ans, chunks = ask(
                    version_id=vid,
                    question=q["question"],
                    facts=q.get("facts"),
                    mode=mode,
                    top_k=top_k,
                    candidates_k=candidates_k,
                    expand_links=expand_links,
                    use_cache=False,
                )
                e2e_ms = round((time.perf_counter() - t_start) * 1000, 2)
                ms = ans.ms_by_stage
                db_ret_ms = sum(v for k, v in ms.items() if k in ("vector", "fts", "links"))
                pred_verdict = ans.verdict
                cit_ok = ans.citation_check_passed
                cits_dump = [c.model_dump() for c in ans.citations]
                tok_dump = ans.token_usage
            else:
                t_start = time.perf_counter()
                te = time.perf_counter()
                q_vec = None if mode == "fts" else encode_query(q["question"])
                embed_ms = round((time.perf_counter() - te) * 1000, 2) if mode != "fts" else 0.0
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
                if mode != "fts":
                    ms = {"embed": embed_ms, **ms}
                e2e_ms = round((time.perf_counter() - t_start) * 1000, 2)
                db_ret_ms = sum(v for k, v in ms.items() if k in ("vector", "fts", "links"))
                pred_verdict = None
                cit_ok = None
                cits_dump = None
                tok_dump = None

            rec, rr = score_retrieval(chunks, q)
            row = {
                "id": qid,
                "subset": q.get("subset"),
                "category": q.get("category", "general"),
                "is_informational": is_info,
                "recall": None if rec != rec else round(rec, 3),
                "mrr": None if rr != rr else round(rr, 3),
                "db_retrieval_ms": round(db_ret_ms, 2),
                "e2e_ms": e2e_ms,
                "ms_by_stage": ms,
                "token_usage": tok_dump,
                "original_expected_verdict": orig_exp,
                "expected_verdict": q.get("expected_verdict"),
                "predicted_verdict": pred_verdict,
                "citation_check_passed": cit_ok,
                "citations": cits_dump,
                "top_chunk_ids": [c.id for c in chunks],
            }
            details.append(row)

            v_label = ""
            if with_llm:
                tag_info = " [info]" if is_info else ""
                v_label = f"  verdict={pred_verdict}/{q.get('expected_verdict')}{tag_info}"
            print(
                f"{qid:5s} cat={row['category']:14s} "
                f"R@{top_k}={('-' if rec!=rec else f'{rec:.2f}'):>4s} "
                f"MRR={('-' if rr!=rr else f'{rr:.2f}'):>4s} "
                f"db={db_ret_ms:6.2f}ms e2e={e2e_ms:7.1f}ms{v_label}"
            )

    overall = _aggregate(details, with_llm=with_llm)
    subset_names = sorted({d["subset"] for d in details if d["subset"]})
    subsets = {
        name: _aggregate([d for d in details if d["subset"] == name], with_llm=with_llm)
        for name in subset_names
    }

    from src.rag import LLM_TEMPERATURE

    summary = {
        "tag": tag,
        "split": split,
        "mode": mode,
        "expand_links": expand_links,
        "temperature": LLM_TEMPERATURE if with_llm else None,
        "commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "top_k": top_k,
        "with_llm": with_llm,
        "use_cache": False,
        "selected_ids": ids,
        "latency_note": "db_retrieval = vector+fts+links only (excl. embed, rerank, llm); e2e = full wall-clock embed->llm",
        **overall,
        "subsets": subsets,
        "details": details,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{split}_{tag}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def _print_block(title: str, s: dict) -> None:
        print(f"\n{title} (n={s['n_questions']}, retrieval_scored={s['n_retrieval_scored']})")
        print(f"  recall@{top_k}:                           {s['recall_at_k']}")
        print(f"  MRR:                                {s['mrr']}")
        print(f"  DB retrieval p50/p95 (v+f+links):   {s['db_retrieval_p50_ms']} / {s['db_retrieval_p95_ms']} ms")
        print(f"  End-to-end p50/p95 (embed->llm):    {s['e2e_p50_ms']} / {s['e2e_p95_ms']} ms")
        if s["stage_p50_p95_ms"]:
            parts = ", ".join(
                f"{k}={v['p50_ms']}/{v['p95_ms']}" if isinstance(v, dict) else f"{k}={v}"
                for k, v in s["stage_p50_p95_ms"].items()
            )
            print(f"  Stages p50/p95 (ms):                {parts}")
        if with_llm:
            print(f"  verdict (original labels):          {s['verdict_original']} ({s['verdict_original_count']})")
            print(f"  verdict (corrected, excl. info={s['n_informational_excluded']}): {s['verdict_corrected']} ({s['verdict_corrected_count']})")
            print(f"  abstention accuracy:                {s['abstention_accuracy']} ({s['abstention_count']})")
            print(f"  citation check rate:                {s['citation_check_rate']} ({s['citation_count']})")
            if s.get("token_usage"):
                tu = s["token_usage"]
                print(
                    f"  tokens (total/prompt/compl/avg):    "
                    f"{tu['total_tokens']}/{tu['prompt_tokens']}/{tu['completion_tokens']}/{tu['avg_total_per_q']}"
                )

    print("\n" + "=" * 68)
    print(f"SUMMARY  split={split}  tag={tag}  mode={mode}  links={expand_links}  commit={summary['commit']}")
    _print_block("OVERALL", overall)
    for name in subset_names:
        _print_block(f"SUBSET: {name}", subsets[name])
    print(f"\n  saved -> {out.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "holdout", "dev_merged", "holdout_v2"], default="dev")
    p.add_argument("--tag", required=True)
    p.add_argument("--mode", choices=["vector", "fts", "hybrid", "hybrid_rerank"], default="vector")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--candidates-k", type=int, default=25)
    p.add_argument("--expand-links", action="store_true")
    p.add_argument("--with-llm", action="store_true")
    p.add_argument("--ids", default=None, help="Comma-separated question IDs to run (cache always off)")
    args = p.parse_args()
    id_list = [x.strip() for x in args.ids.split(",") if x.strip()] if args.ids else None
    run_eval(
        args.split,
        args.tag,
        mode=args.mode,
        top_k=args.top_k,
        candidates_k=args.candidates_k,
        expand_links=args.expand_links,
        with_llm=args.with_llm,
        ids=id_list,
    )
