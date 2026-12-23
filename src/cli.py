"""Simple CLI for ClauseCheck (no FastAPI needed).

Usage:
    python -m src.cli list
    python -m src.cli ask --version 1 --question "Is cataract surgery covered?" --mode hybrid_rerank --expand-links --dry-run
    python -m src.cli ask --version 1 --question "Is cataract surgery covered?" --facts '{"policy_start":"2025-01-01","event_date":"2025-06-01"}'
"""

import argparse
import json
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.db import get_conn
from src.rag import ask

console = Console()


def cmd_list() -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT pv.id, i.name, p.product_name, pv.uin, pv.status,
                       COUNT(c.id) AS total_chunks,
                       COUNT(c.embedding) AS embedded_chunks
                FROM policy_versions pv
                JOIN policies p ON p.id = pv.policy_id
                JOIN insurers i ON i.id = p.insurer_id
                LEFT JOIN chunks c ON c.version_id = pv.id
                WHERE pv.is_synthetic = FALSE
                GROUP BY pv.id, i.name, p.product_name, pv.uin, pv.status
                ORDER BY pv.id
                """
            )
            rows = cur.fetchall()

    table = Table(title="ClauseCheck Policy Versions")
    for col in ("ID", "Insurer", "Product", "UIN", "Status", "Chunks", "Embedded"):
        table.add_column(col)
    for r in rows:
        table.add_row(*(str(x or "") for x in r))
    console.print(table)


def _parse_facts(raw: str | None) -> dict | str | None:
    if not raw:
        return None
    s = raw.strip()
    if s.startswith("{"):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s
    return s


def cmd_ask(args: argparse.Namespace) -> None:
    result, chunks = ask(
        version_id=args.version,
        question=args.question,
        facts=_parse_facts(args.facts),
        mode=args.mode,
        top_k=args.top_k,
        expand_links=args.expand_links,
        use_cache=args.use_cache,
        dry_run=args.dry_run,
    )

    color = {"covered": "green", "not_covered": "red", "cant_tell": "yellow"}[result.verdict]
    console.print(
        Panel(
            f"[bold {color}]{result.verdict.upper()}[/bold {color}]\n\n"
            f"{result.reasoning}\n\n"
            f"[dim]mode={args.mode} | expand_links={args.expand_links} | "
            f"cache_hit={result.cache_hit} | citation_ok={result.citation_check_passed} | "
            f"ms={result.ms_by_stage}[/dim]",
            title="ClauseCheck Verdict (Decision support only — never a claim guarantee)",
        )
    )

    if result.citations:
        console.print("\n[bold]Citations:[/bold]")
        for cit in result.citations:
            mark = "[green]VERIFIED[/green]" if cit.verified else "[red]UNVERIFIED[/red]"
            console.print(f"  {mark} chunk={cit.chunk_id} clause={cit.clause_no} p{cit.page_start}: \"{cit.quote}\"")

    if result.confirm_with_insurer:
        console.print("\n[bold]Confirm with insurer / Missing info:[/bold]")
        for item in result.confirm_with_insurer:
            console.print(f"  - {item}")

    if args.dry_run or args.show_chunks:
        console.print("\n[bold]Retrieved chunks:[/bold]")
        for c in chunks:
            console.print(
                f"  [cyan]#{c.id}[/cyan] score={c.score:.4f} [{c.section_type}] "
                f"p{c.page_start}-{c.page_end} clause={c.clause_no} | {c.heading_path}"
            )
            console.print(f"    {c.text[:220].replace(chr(10), ' ')}...")


def main() -> None:
    parser = argparse.ArgumentParser(prog="clausecheck")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List loaded policy versions")

    p_ask = sub.add_parser("ask", help="Ask a question about one policy version")
    p_ask.add_argument("--version", type=int, required=True)
    p_ask.add_argument("--question", required=True)
    p_ask.add_argument("--facts", default=None, help="Free text or JSON dict (e.g. policy_start, event_date)")
    p_ask.add_argument("--mode", choices=["vector", "fts", "hybrid", "hybrid_rerank"], default="hybrid_rerank")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--expand-links", action="store_true")
    p_ask.add_argument("--use-cache", action="store_true")
    p_ask.add_argument("--dry-run", action="store_true", help="Skip Groq call, inspect retrieved chunks")
    p_ask.add_argument("--show-chunks", action="store_true")

    args = parser.parse_args()
    if args.cmd == "list":
        cmd_list()
    elif args.cmd == "ask":
        cmd_ask(args)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
