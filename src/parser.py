"""Layout-aware PDF parser & clause-boundary chunker for Indian health insurance policies.

Built from inspecting HDFC ERGO, New India Assurance, and Star Health PDFs:
  * Strips repeating headers/footers (lines on >=40% of pages with len >= 12) + page numbers.
  * Extracts tables separately as Markdown (`is_table=True`) and skips their bboxes in body text.
  * Splits on major sections + numbered/definition clause boundaries while keeping `text` verbatim.
  * Puts `heading_path + "\\n" + text` into `embed_text` (drives embedding, tsv, text_hash).
  * Enforces <= 440 tokens on `embed_text` (safe buffer below BGE-small's 512-token limit).

Usage:
    python -m src.parser inspect data/raw/some_policy.pdf [sample_pages]
    python -m src.parser preview data/raw/some_policy.pdf
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pymupdf  # PyMuPDF

MAX_EMBED_TOKENS = 440
# Conservative approximation (~1.35 tokens/word or ~4 chars/token) used if tokenizer isn't cached yet
OVERLAP_CHARS = 180

_RE_PAGE_NUM = re.compile(r"^(?:page\s*\d+(?:\s*of\s*\d+)?|\d+\s*/\s*\d+|\d+)$", re.IGNORECASE)
_RE_MAJOR_SECTION = re.compile(
    r"^(?:(?:SECTION|PART|SCHEDULE|ANNEXURE)\s+[A-Z0-9IVX]+[\.\:\-\s]+.+|"
    r"(?:[IVX]+|[A-Z]|\d+)\s*[\.\-]\s*(?:PREAMBLE|OPERATIVE CLAUSE|DEFINITIONS?|BENEFITS?|COVER(?:AGE|S)?|"
    r"EXCLUSIONS?|WAITING PERIODS?|GENERAL CONDITIONS?|CONDITIONS?|CLAIMS?|GRIEVANCE|STANDARD DEFINITIONS?|"
    r"SPECIFIC DEFINITIONS?|SALIENT FEATURES?|TABLE OF BENEFITS?|PORTABILITY|MIGRATION|RENEWAL).*|"
    r"(?:PREAMBLE|OPERATIVE CLAUSE|STANDARD DEFINITIONS?|SPECIFIC DEFINITIONS?|"
    r"EXCLUSIONS?|WAITING PERIODS?|GENERAL TERMS AND CONDITIONS|CLAIMS? PROCEDURE|GRIEVANCE REDRESSAL))$",
    re.IGNORECASE,
)
_RE_CLAUSE_START = re.compile(
    r"^(?:Def\.?\s*\d+\.?|"
    r"Code\s*[-–—:]\s*(?:Excl|Spec|Wait)\s*\d+|"
    r"(?:[A-Z]\.)?\d+(?:\.\d+){1,3}\.?\s+[A-Z]|"
    r"\d+\.\s+[A-Z][A-Z\s,/&()-]{2,}|"
    r"(?:[ivx]+|\([a-z0-9]+\))\.\s+.{15,})",
)
_RE_DEF_LEAD = re.compile(r"^([A-Z][A-Za-z0-9\s/()'-]{2,48}):\s+[A-Z]")
_RE_CLAUSE_NO = re.compile(
    r"^(Def\.?\s*\d+|Code\s*[-–—:]\s*(?:Excl|Spec|Wait)\s*\d+|[A-Z]?\d+(?:\.\d+){1,3}|\d+(?=\.\s)|\b[A-Z]\.\d+)",
    re.IGNORECASE,
)
_RE_SPACED_BANNER = re.compile(r"^(?:[A-Z]\s){4,}[A-Z](?:\s{2,}(?:[A-Z]\s)*[A-Z])*$")


@dataclass(frozen=True)
class ChunkDraft:
    clause_no: str | None
    section_type: str  # benefit | exclusion | waiting_period | definition | condition | other
    heading_path: str
    page_start: int
    page_end: int
    is_table: bool
    text: str          # VERBATIM policy wording (for quoting)
    embed_text: str    # heading_path + "\n" + text (for embedding, tsv, text_hash)
    text_hash: str     # sha256(embed_text)


def _approx_tokens(text: str) -> int:
    # Fast, slightly conservative token estimate (avoids downloading HF models just to parse).
    return max(len(text) // 3, int(len(text.split()) * 1.4))


_TOKENIZER = None


def _load_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is not None:
        return _TOKENIZER
    try:
        from transformers import AutoTokenizer
        from src.config import settings
        _TOKENIZER = AutoTokenizer.from_pretrained(settings.embed_model, local_files_only=True)
    except Exception:
        _TOKENIZER = False
    return _TOKENIZER


def count_tokens(text: str) -> int:
    tok = _load_tokenizer()
    if tok:
        return len(tok.encode(text, add_special_tokens=True, truncation=False))
    return _approx_tokens(text)


def make_chunk_draft(
    *,
    clause_no: str | None,
    section_type: str,
    heading_path: str,
    page_start: int,
    page_end: int,
    is_table: bool,
    text: str,
) -> ChunkDraft:
    clean_heading = re.sub(r"\s+", " ", heading_path).strip()
    clean_text = text.strip()
    embed_text = f"{clean_heading}\n{clean_text}" if clean_heading else clean_text
    text_hash = hashlib.sha256(embed_text.encode("utf-8")).hexdigest()
    return ChunkDraft(
        clause_no=clause_no,
        section_type=section_type,
        heading_path=clean_heading,
        page_start=page_start,
        page_end=page_end,
        is_table=is_table,
        text=clean_text,
        embed_text=embed_text,
        text_hash=text_hash,
    )


def _collapse_spaced_banner(line: str) -> str:
    """Turn 'S T A N D A R D   D E F I N I T I O N S' -> 'STANDARD DEFINITIONS'."""
    if not _RE_SPACED_BANNER.match(line):
        return line
    words = re.split(r"\s{2,}", line.strip())
    return " ".join(w.replace(" ", "") for w in words)


def _find_repeated_lines(doc: pymupdf.Document) -> set[str]:
    """Detect headers/footers repeating across >= 40% of pages (min length 12 to keep 'i.', 'ii.')."""
    if len(doc) < 4:
        return set()
    counts: Counter[str] = Counter()
    for page in doc:
        seen = {ln.strip() for ln in page.get_text("text").splitlines() if len(ln.strip()) >= 12}
        for ln in seen:
            counts[ln] += 1
    threshold = max(3, int(0.4 * len(doc)))
    return {ln for ln, cnt in counts.items() if cnt >= threshold}


def _classify_section(heading_path: str, text: str) -> str:
    h = heading_path.lower()
    head_t = text[:160].lower()
    # IRDAI standardized codes: Excl01–03 are waiting periods; Excl04+ are exclusions.
    if re.search(r"excl\s*0?[123]\b", head_t):
        return "waiting_period"
    if re.search(r"excl\s*(?:0?[4-9]|[1-9]\d)\b", head_t):
        return "exclusion"
    if "waiting period" in h:
        return "waiting_period"
    if "exclusion" in h:
        return "exclusion"
    if "definition" in h:
        return "definition"
    if any(k in h for k in ("benefit", "cover", "scope of cover", "in-patient", "hospitalization", "hospitalisation")):
        return "benefit"
    if any(k in h for k in ("condition", "claim", "grievance", "renewal", "cancellation", "portability", "migration", "preamble", "operative")):
        return "condition"

    if "waiting period" in head_t:
        return "waiting_period"
    if "shall not be liable" in head_t or "not covered" in head_t or "excluded" in head_t:
        return "exclusion"
    return "other"


def _extract_clause_no(line: str) -> str | None:
    m = _RE_CLAUSE_NO.match(line.strip())
    if not m:
        return None
    return re.sub(r"\s+", " ", m.group(1)).strip(" .:-")


def _point_in_any_rect(x: float, y: float, rects: list[pymupdf.Rect]) -> bool:
    for r in rects:
        if r.x0 - 2 <= x <= r.x1 + 2 and r.y0 - 2 <= y <= r.y1 + 2:
            return True
    return False


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    cleaned: list[list[str]] = []
    for row in rows:
        cells = [re.sub(r"\s+", " ", (c or "")).strip().replace("|", "\\|") for c in row]
        if any(cells):
            cleaned.append(cells)
    if len(cleaned) < 2:
        return ""
    width = max(len(r) for r in cleaned)
    norm = [r + [""] * (width - len(r)) for r in cleaned]
    lines = [
        "| " + " | ".join(norm[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for r in norm[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _split_oversized_text(heading_path: str, text: str, is_table: bool) -> list[str]:
    """Split text so `heading_path + '\\n' + piece` stays under MAX_EMBED_TOKENS."""
    heading_tokens = count_tokens(heading_path) + 4 if heading_path else 0
    budget = max(120, MAX_EMBED_TOKENS - heading_tokens)
    if count_tokens(text) <= budget:
        return [text]

    if is_table:
        lines = text.splitlines()
        if len(lines) >= 3 and lines[1].startswith("| ---"):
            header = "\n".join(lines[:2])
            body_lines = lines[2:]
            parts: list[str] = []
            cur = [header]
            for row in body_lines:
                candidate = "\n".join(cur + [row])
                if len(cur) > 2 and count_tokens(candidate) > budget:
                    parts.append("\n".join(cur))
                    cur = [header, row]
                else:
                    cur.append(row)
            if len(cur) > 2 or not parts:
                parts.append("\n".join(cur))
            return parts

    # Split on paragraphs/newlines first, then sentences if a paragraph is still huge.
    units: list[str] = []
    for para in re.split(r"\n{1,}", text):
        p = para.strip()
        if not p:
            continue
        if count_tokens(p) <= budget:
            units.append(p)
        else:
            sents = re.split(r"(?<=[.;:])\s+", p)
            units.extend(s.strip() for s in sents if s.strip())

    parts = []
    buf: list[str] = []
    for unit in units:
        candidate = "\n".join(buf + [unit]) if buf else unit
        if buf and count_tokens(candidate) > budget:
            chunk = "\n".join(buf)
            parts.append(chunk)
            # Small overlap from tail of previous chunk for continuity across splits.
            tail = chunk[-OVERLAP_CHARS:].lstrip()
            buf = [tail, unit] if count_tokens(tail + "\n" + unit) <= budget else [unit]
        else:
            buf.append(unit)
    if buf:
        parts.append("\n".join(buf))
    return parts


def parse_pdf_to_chunks(pdf_path: Path) -> tuple[list[ChunkDraft], bool]:
    """Parse a single policy wording PDF into ChunkDraft rows.

    Returns: (chunks, is_scanned)
    """
    import pymupdf

    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    if total_pages == 0:
        return [], True

    avg_chars = sum(len(pg.get_text("text").strip()) for pg in doc) / total_pages
    if avg_chars < 100:
        return [], True

    repeated = _find_repeated_lines(doc)

    # Track current logical section & clause buffer
    major_heading = ""
    sub_heading = ""
    cur_clause_no: str | None = None
    cur_lines: list[str] = []
    cur_page_start = 1
    cur_page_end = 1
    drafts: list[ChunkDraft] = []

    def heading_path() -> str:
        parts = [p for p in (major_heading, sub_heading) if p]
        return " > ".join(parts)

    def flush() -> None:
        nonlocal cur_lines
        body = "\n".join(cur_lines).strip()
        cur_lines = []
        if len(body) < 25:
            return
        hp = heading_path()
        sec_type = _classify_section(hp, body)
        for piece in _split_oversized_text(hp, body, is_table=False):
            drafts.append(
                make_chunk_draft(
                    clause_no=cur_clause_no,
                    section_type=sec_type,
                    heading_path=hp,
                    page_start=cur_page_start,
                    page_end=cur_page_end,
                    is_table=False,
                    text=piece,
                )
            )

    for page_idx, page in enumerate(doc):
        page_no = page_idx + 1

        # 1. Detect tables first so we can exclude their bboxes from body text.
        table_rects: list[pymupdf.Rect] = []
        page_tables: list[tuple[float, str]] = []
        try:
            found = page.find_tables(strategy="lines_strict")
            for tbl in found.tables:
                rect = pymupdf.Rect(tbl.bbox)
                md = _table_to_markdown(tbl.extract())
                if md and len(md) >= 40:
                    table_rects.append(rect)
                    page_tables.append((rect.y0, md))
        except Exception:
            pass

        # 2. Extract lines with bbox + bold metadata, skipping repeated headers/footers & tables.
        page_width = float(page.rect.width)
        mid_x = page_width / 2.0
        # Store (x0, x1, y0, text, is_bold) so we can detect 2-column pages cleanly.
        raw_lines: list[tuple[float, float, float, str, bool]] = []
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                bbox = line["bbox"]
                cy = (bbox[1] + bbox[3]) / 2.0
                cx = (bbox[0] + bbox[2]) / 2.0
                if _point_in_any_rect(cx, cy, table_rects):
                    continue
                raw_text = "".join(sp["text"] for sp in line["spans"]).strip()
                if not raw_text:
                    continue
                if raw_text in repeated or _RE_PAGE_NUM.match(raw_text):
                    continue
                norm_text = _collapse_spaced_banner(raw_text)
                if norm_text in repeated or norm_text.upper() == "POLICY WORDINGS":
                    continue
                spans_with_text = [sp for sp in line["spans"] if sp["text"].strip()]
                is_bold = bool(spans_with_text) and all(
                    (sp["flags"] & 16) or ("bold" in sp["font"].lower())
                    for sp in spans_with_text
                )
                raw_lines.append((bbox[0], bbox[2], bbox[1], norm_text, is_bold))

        # 3. Detect 2-column layout (e.g. Star Health): if enough lines sit strictly
        #    on the left half AND right half without crossing the center gutter, read
        #    full-width top headers -> left column top-to-bottom -> right column top-to-bottom.
        left_only = [ln for ln in raw_lines if ln[1] <= mid_x + 12]
        right_only = [ln for ln in raw_lines if ln[0] >= mid_x - 12]
        is_two_col = len(left_only) >= 5 and len(right_only) >= 5

        if is_two_col:
            # Split into (zone, y): 0=top full-width banner, 1=left col, 2=right col, 3=bottom full-width
            min_col_y = min(ln[2] for ln in (left_only + right_only))
            max_col_y = max(ln[2] for ln in (left_only + right_only))
            # Find any wide banner lines sitting above/below the two-column region
            ordered_events: list[tuple[int, float, str, str, bool]] = []
            for x0, x1, y, text, is_bold in raw_lines:
                spans_center = x0 < mid_x - 18 and x1 > mid_x + 18
                if spans_center:
                    zone = 0 if y <= (min_col_y + max_col_y) / 2.0 else 3
                elif x0 >= mid_x - 12:
                    zone = 2
                else:
                    zone = 1
                ordered_events.append((zone, y, "line", text, is_bold))
            for y, md in page_tables:
                ordered_events.append((3 if y >= max_col_y - 20 else 1, y, "table", md, False))
            ordered_events.sort(key=lambda e: (e[0], e[1]))
            events = [(y, kind, content, is_bold) for _, y, kind, content, is_bold in ordered_events]
        else:
            events = [
                (y, "line", text, is_bold) for _, _, y, text, is_bold in raw_lines
            ] + [(y, "table", md, False) for y, md in page_tables]
            events.sort(key=lambda e: e[0])

        for _, kind, content, is_bold in events:
            if kind == "table":
                flush()
                # Skip tiny Table of Contents tables on page 1 if they only say "Page No."
                if page_no == 1 and "page no" in content.lower():
                    continue
                hp = heading_path() or "Table"
                sec_type = _classify_section(hp, content)
                for piece in _split_oversized_text(hp, content, is_table=True):
                    drafts.append(
                        make_chunk_draft(
                            clause_no=cur_clause_no,
                            section_type=sec_type,
                            heading_path=hp,
                            page_start=page_no,
                            page_end=page_no,
                            is_table=True,
                            text=piece,
                        )
                    )
                cur_page_start = page_no
                cur_page_end = page_no
                continue

            # Major section header?
            if len(content) <= 100 and _RE_MAJOR_SECTION.match(content):
                # Sub-headers like Standard/Specific Definitions live under the major heading.
                if re.match(r"^(?:standard|specific)\s+definitions?$", content, re.IGNORECASE):
                    flush()
                    sub_heading = content
                    cur_clause_no = None
                    cur_page_start = page_no
                    cur_page_end = page_no
                else:
                    flush()
                    major_heading = content
                    sub_heading = ""
                    cur_clause_no = None
                    cur_page_start = page_no
                    cur_page_end = page_no
                continue

            # Clause start or bold definition lead-in?
            is_clause = bool(_RE_CLAUSE_START.match(content)) and not content.lower().startswith(("i.", "ii.", "iii.", "iv.", "v."))
            is_def = is_bold and bool(_RE_DEF_LEAD.match(content)) and ("definition" in heading_path().lower())
            if is_clause or is_def:
                flush()
                cur_clause_no = _extract_clause_no(content)
                cur_page_start = page_no
                cur_page_end = page_no
                cur_lines.append(content)
                continue

            if not cur_lines:
                cur_page_start = page_no
            cur_page_end = page_no
            cur_lines.append(content)

    flush()
    return drafts, False


def inspect_pdf(pdf_path: Path, sample_pages: int = 5) -> None:
    """Quick diagnostic: detect scanned PDFs, page counts, and sample heading fonts."""
    import pymupdf

    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    char_counts = [len(page.get_text("text").strip()) for page in doc]
    non_empty = sum(1 for c in char_counts if c > 30)
    avg_chars = sum(char_counts) / max(total_pages, 1)

    print(f"File:        {pdf_path.name}")
    print(f"Pages:       {total_pages} (non-empty: {non_empty}, avg chars/page: {avg_chars:.0f})")
    print(f"Scanned?:    {'LIKELY YES (skip & count)' if avg_chars < 100 else 'No (text-selectable)'}")
    print(f"\nFirst {min(sample_pages, total_pages)} pages preview:")
    print("-" * 60)

    for i in range(min(sample_pages, total_pages)):
        text = doc[i].get_text("text").strip().replace("\r", "")
        snippet = text[:600].replace("\n", "\n  ")
        print(f"[Page {i + 1}] ({char_counts[i]} chars)\n  {snippet}\n")

    sizes: dict[float, int] = {}
    for i in range(min(sample_pages, total_pages)):
        for block in doc[i].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    s = round(span["size"], 1)
                    sizes[s] = sizes.get(s, 0) + len(span["text"].strip())
    top_sizes = sorted(sizes.items(), key=lambda kv: kv[1], reverse=True)[:8]
    print("Font sizes (size: char_count):", top_sizes)


def preview_chunks(pdf_path: Path) -> None:
    drafts, is_scanned = parse_pdf_to_chunks(pdf_path)
    if is_scanned:
        print(f"{pdf_path.name}: SCANNED (skipped)")
        return
    by_type = Counter(d.section_type for d in drafts)
    tables = sum(1 for d in drafts if d.is_table)
    max_tok = max((count_tokens(d.embed_text) for d in drafts), default=0)
    print(f"{pdf_path.name}: {len(drafts)} chunks | tables={tables} | max_est_tokens={max_tok}")
    print("  by section_type:", dict(by_type))
    for d in drafts[:3]:
        print(f"  - [{d.section_type}] p{d.page_start}-{d.page_end} clause={d.clause_no} | {d.heading_path}")
        print(f"    {d.text[:140].replace(chr(10), ' ')}...")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "inspect":
        pages = int(sys.argv[3]) if len(sys.argv) > 3 else 5
        inspect_pdf(Path(sys.argv[2]), sample_pages=pages)
    elif len(sys.argv) >= 3 and sys.argv[1] == "preview":
        preview_chunks(Path(sys.argv[2]))
    else:
        print("Usage:")
        print("  python -m src.parser inspect <path/to/policy.pdf> [sample_pages]")
        print("  python -m src.parser preview <path/to/policy.pdf>")
        sys.exit(1)
