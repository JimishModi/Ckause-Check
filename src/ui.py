"""Minimal Streamlit UI for ClauseCheck (Phase 1, last — max 2 hours polish).

Install streamlit separately if needed:
    pip install streamlit
Run:
    streamlit run src/ui.py
"""

from datetime import date
from pathlib import Path
import sys

import streamlit as st

# `streamlit run src/ui.py` adds `src/` to sys.path instead of the repo root.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.db import get_conn
from src.rag import ask

st.set_page_config(page_title="ClauseCheck", layout="wide")
st.title("ClauseCheck — Versioned Health Insurance Policy QA")
st.warning(
    "Decision support only — never a promise that a claim will be paid. "
    "Do NOT enter real personal names, IDs, or medical records."
)

with get_conn() as conn:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT pv.id, i.name, p.product_name, pv.uin
            FROM policy_versions pv
            JOIN policies p ON p.id = pv.policy_id
            JOIN insurers i ON i.id = p.insurer_id
            WHERE pv.is_synthetic = FALSE AND pv.status = 'ready'
            ORDER BY pv.id
            """
        )
        versions = cur.fetchall()

if not versions:
    st.error("No ready policy versions found in Postgres.")
    st.stop()

options = {f"[{r[0]}] {r[1]} — {r[2]} ({r[3] or 'no UIN'})": r[0] for r in versions}
selected_label = st.selectbox("Policy Version", list(options.keys()))
version_id = options[selected_label]

col1, col2 = st.columns([2, 1])
with col1:
    question = st.text_area(
        "Question (use made-up scenarios only)",
        placeholder="e.g., Is cataract surgery covered after 18 months of continuous coverage?",
        height=90,
    )
with col2:
    mode = st.selectbox("Retrieval mode", ["hybrid_rerank", "hybrid", "vector", "fts"])
    expand_links = st.checkbox("Expand linked clauses", value=True)
    use_cache = st.checkbox("Use Phase-2 answer cache", value=True)

with st.expander("Optional synthetic facts (for waiting-period date math)"):
    fc1, fc2, fc3 = st.columns(3)
    use_dates = fc1.checkbox("Include dates", value=False)
    policy_start = fc2.date_input("Policy start date", value=date(2025, 1, 1), disabled=not use_dates)
    event_date = fc3.date_input("Treatment / as-of date", value=date(2026, 6, 1), disabled=not use_dates)
    extra_facts = st.text_input("Other synthetic facts (e.g. condition, sum insured)")

if st.button("Check Clause", type="primary") and question.strip():
    facts = {}
    if use_dates:
        facts["policy_start"] = policy_start.isoformat()
        facts["event_date"] = event_date.isoformat()
    if extra_facts.strip():
        facts["notes"] = extra_facts.strip()

    with st.spinner("Retrieving clauses and verifying citations..."):
        res, chunks = ask(
            version_id=version_id,
            question=question.strip(),
            facts=facts or None,
            mode=mode,
            expand_links=expand_links,
            use_cache=use_cache,
        )

    badge = {"covered": st.success, "not_covered": st.error, "cant_tell": st.warning}[res.verdict]
    badge(f"Verdict: **{res.verdict.upper()}**  |  cache_hit={res.cache_hit}  |  citations_verified={res.citation_check_passed}")
    st.markdown(res.reasoning)
    st.caption(f"Stage latency (ms): {res.ms_by_stage}")

    if res.citations:
        st.subheader("Quoted Clauses")
        for cit in res.citations:
            icon = "✅" if cit.verified else "⚠️ UNVERIFIED"
            st.markdown(f"- {icon} **Clause {cit.clause_no or 'n/a'} (p. {cit.page_start}, chunk #{cit.chunk_id}):** > {cit.quote}")

    if res.confirm_with_insurer:
        st.subheader("What to confirm with the insurer")
        for item in res.confirm_with_insurer:
            st.markdown(f"- {item}")

    if chunks:
        with st.expander(f"Retrieved context ({len(chunks)} chunks)"):
            for c in chunks:
                st.markdown(f"**#{c.id}** | score={c.score:.4f} | `{c.section_type}` | p.{c.page_start}-{c.page_end} | {c.heading_path}")
                st.text(c.text)
