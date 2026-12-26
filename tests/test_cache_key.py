from src.config import Settings
import src.rag as rag


BASE_CFG = {
    "mode": "hybrid_rerank",
    "top_k": 5,
    "candidates_k": 25,
    "expand_links": True,
    "rrf_k": 60,
    "embed_model": "BAAI/bge-small-en-v1.5",
    "rerank_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
}


def test_cache_key_is_deterministic_and_normalizes_question():
    k1 = rag.compute_cache_key(
        version_id=1,
        question="Is Cataract Surgery covered?",
        facts={"policy_start": "2025-01-01", "event_date": "2026-06-01"},
        retriever_config=BASE_CFG,
    )
    k2 = rag.compute_cache_key(
        version_id=1,
        question="  is   cataract surgery\ncovered? ",
        facts={"event_date": "2026-06-01", "policy_start": "2025-01-01"},
        retriever_config=dict(reversed(list(BASE_CFG.items()))),
    )
    assert len(k1) == 64
    assert k1 == k2


def test_cache_key_changes_for_each_input(monkeypatch):
    base = rag.compute_cache_key(
        version_id=1,
        question="Is cataract covered?",
        facts={"policy_start": "2025-01-01", "as_of_date": "2026-06-01"},
        retriever_config=BASE_CFG,
    )

    assert base != rag.compute_cache_key(
        version_id=2,
        question="Is cataract covered?",
        facts={"policy_start": "2025-01-01", "as_of_date": "2026-06-01"},
        retriever_config=BASE_CFG,
    )
    assert base != rag.compute_cache_key(
        version_id=1,
        question="Is hernia covered?",
        facts={"policy_start": "2025-01-01", "as_of_date": "2026-06-01"},
        retriever_config=BASE_CFG,
    )
    assert base != rag.compute_cache_key(
        version_id=1,
        question="Is cataract covered?",
        facts={"policy_start": "2025-01-01", "as_of_date": "2027-06-01"},
        retriever_config=BASE_CFG,
    )
    assert base != rag.compute_cache_key(
        version_id=1,
        question="Is cataract covered?",
        facts={"policy_start": "2025-01-01", "as_of_date": "2026-06-01"},
        retriever_config={**BASE_CFG, "expand_links": False},
    )

    monkeypatch.setattr(rag, "settings", Settings(groq_model="other-model", prompt_version="v1"))
    assert base != rag.compute_cache_key(
        version_id=1,
        question="Is cataract covered?",
        facts={"policy_start": "2025-01-01", "as_of_date": "2026-06-01"},
        retriever_config=BASE_CFG,
    )

    monkeypatch.setattr(rag, "settings", Settings(groq_model=Settings().groq_model, prompt_version="v2"))
    assert base != rag.compute_cache_key(
        version_id=1,
        question="Is cataract covered?",
        facts={"policy_start": "2025-01-01", "as_of_date": "2026-06-01"},
        retriever_config=BASE_CFG,
    )
