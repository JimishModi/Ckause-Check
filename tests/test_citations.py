from src.rag import Citation, RetrievedChunk, verify_citations


def _chunk(cid: int, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        id=cid,
        clause_no="1.1",
        section_type="waiting_period",
        heading_path="Waiting Period",
        page_start=9,
        page_end=9,
        is_table=False,
        text=text,
        score=0.9,
    )


SOURCE = (
    "Expenses related to the treatment of a pre-existing Disease (PED) and its direct "
    "complications shall be excluded until the expiry of 36 months of continuous coverage."
)


def test_verify_citations_exact_and_whitespace_case_norm():
    chunks = [_chunk(803, SOURCE)]
    cits = [
        Citation(chunk_id=803, page_start=9, quote="excluded until the expiry of 36 months"),
        Citation(chunk_id=803, page_start=9, quote="PRE-EXISTING DISEASE (PED)\n  and its direct complications"),
    ]
    checked, all_ok = verify_citations(cits, chunks)
    assert all_ok is True
    assert all(c.verified for c in checked)


def test_verify_citations_rejects_short_quote():
    chunks = [_chunk(803, SOURCE)]
    checked, all_ok = verify_citations([Citation(chunk_id=803, page_start=9, quote="36 mo")], chunks)
    assert all_ok is False
    assert checked[0].verified is False


def test_verify_citations_rejects_wrong_chunk_id():
    chunks = [_chunk(803, SOURCE)]
    checked, all_ok = verify_citations(
        [Citation(chunk_id=999, page_start=9, quote="excluded until the expiry of 36 months")],
        chunks,
    )
    assert all_ok is False
    assert checked[0].verified is False


def test_verify_citations_rejects_altered_word_or_number():
    chunks = [_chunk(803, SOURCE)]
    cits = [
        Citation(chunk_id=803, page_start=9, quote="excluded until the expiry of 24 months"),
        Citation(chunk_id=803, page_start=9, quote="excluded until the expiry of 36 months"),
    ]
    checked, all_ok = verify_citations(cits, chunks)
    assert all_ok is False
    assert [c.verified for c in checked] == [False, True]
