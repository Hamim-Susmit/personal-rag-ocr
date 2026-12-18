from rag.rag_pipeline.hybrid import bm25, reciprocal_rank_fusion


def test_bm25_matches_exact_terms():
    assert bm25("invoice", {"a": "invoice number", "b": "holiday"}) == ["a"]


def test_bm25_empty_and_missing():
    assert bm25("x", {}) == []
    assert bm25("x", {"a": "y"}) == []


def test_fusion_rewards_agreement():
    assert reciprocal_rank_fusion(["a", "b"], ["c", "b"])[0][0] == "b"


def test_fusion_ignores_duplicate_ids():
    assert reciprocal_rank_fusion(["a", "a"]) == reciprocal_rank_fusion(["a"])
