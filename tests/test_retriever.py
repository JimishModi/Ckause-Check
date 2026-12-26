from src.rag import RetrievedChunk
from src.retriever import RRF_K, rrf_fuse


def _chunk(cid: int, score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(
        id=cid,
        clause_no=f"C.{cid}",
        section_type="other",
        heading_path="Heading",
        page_start=1,
        page_end=1,
        is_table=False,
        text=f"Text for chunk {cid}",
        score=score,
    )


def test_rrf_fuse_empty():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


def test_rrf_fuse_single_list_preserves_order_and_scores():
    fused = rrf_fuse([[_chunk(10, 0.9), _chunk(20, 0.5)]], k=60, top_k=5)
    assert [c.id for c in fused] == [10, 20]
    assert fused[0].score == round(1.0 / 61, 6)
    assert fused[1].score == round(1.0 / 62, 6)


def test_rrf_fuse_rewards_overlap_across_lists():
    vec = [_chunk(1, 0.99), _chunk(2, 0.80), _chunk(3, 0.70)]
    fts = [_chunk(2, 5.0), _chunk(4, 3.0), _chunk(1, 1.0)]
    fused = rrf_fuse([vec, fts], k=RRF_K, top_k=4)
    # Chunk 1: 1/61 + 1/63; Chunk 2: 1/62 + 1/61 -> chunk 2 beats chunk 1!
    assert [c.id for c in fused[:2]] == [2, 1]
    assert fused[0].score == round(1.0 / 62 + 1.0 / 61, 6)
    assert fused[1].score == round(1.0 / 61 + 1.0 / 63, 6)
    assert {c.id for c in fused[2:]} == {3, 4}


def test_rrf_fuse_respects_top_k():
    items = [_chunk(i) for i in range(1, 10)]
    fused = rrf_fuse([items], top_k=3)
    assert len(fused) == 3
    assert [c.id for c in fused] == [1, 2, 3]
