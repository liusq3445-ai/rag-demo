from __future__ import annotations

from app.retrieval.base import Hit
from app.retrieval.rrf import reciprocal_rank_fusion


def hit(doc_id: str, score: float = 1.0, rank: int = 1, source: str = "vector") -> Hit:
    return Hit(
        doc_id=doc_id,
        content=f"content of {doc_id}",
        title=doc_id,
        source=source,
        score=score,
        rank=rank,
        metadata={},
    )


def test_two_route_consensus_wins():
    routes = {
        "vector": [hit("a", 0.9, 1), hit("b", 0.8, 2)],
        "bm25": [hit("b", 5.0, 1), hit("c", 3.0, 2)],
    }
    fused = reciprocal_rank_fusion(routes, k=60, top_n=10)
    assert [h["doc_id"] for h in fused][0] == "b"
    assert fused[0]["rank"] == 1
    assert fused[0]["metadata"]["origins"] == ["bm25", "vector"]


def test_rank_starts_from_one():
    """单路单条命中时，归一化分数必须正好是 1.0。
    若实现里 rank 从 0 开始，这里会算出 1/(60)/(1/61) > 1，被 clamp 掩盖。
    """
    fused = reciprocal_rank_fusion({"vector": [hit("only")]}, k=60, top_n=10)
    assert len(fused) == 1
    assert fused[0]["score"] == 1.0


def test_score_normalized_between_zero_and_one():
    routes = {
        "vector": [hit(f"v{i}", 1.0 - i * 0.01, i + 1) for i in range(5)],
        "bm25": [hit(f"b{i}", 10.0 - i, i + 1, source="bm25") for i in range(5)],
    }
    fused = reciprocal_rank_fusion(routes, k=60, top_n=50)
    assert all(0.0 <= h["score"] <= 1.0 for h in fused)
    # 两路无重叠时，单路命中最多只能拿到"双路共识"的一半（0.5），这是归一化的语义
    assert fused[0]["score"] == 0.5


def test_dual_route_first_place_gets_full_score():
    routes = {
        "vector": [hit("x", 1.0, 1), hit("y", 0.5, 2)],
        "bm25": [hit("x", 9.0, 1, source="bm25")],
    }
    fused = reciprocal_rank_fusion(routes, k=60, top_n=10)
    assert fused[0]["doc_id"] == "x"
    assert fused[0]["score"] == 1.0


def test_weight_shifts_ranking():
    routes = {
        "vector": [hit("v", 1.0, 1)],
        "bm25": [hit("b", 10.0, 1, source="bm25")],
    }
    even = reciprocal_rank_fusion(routes, k=60, weights={"vector": 1, "bm25": 1})
    # 等权时两条同分，按原始 rank 兜底排序；给 bm25 加权后它必须第一
    assert len(even) == 2
    biased = reciprocal_rank_fusion(routes, k=60, weights={"vector": 0.1, "bm25": 2.0})
    assert biased[0]["doc_id"] == "b"


def test_dedup_within_route_keeps_best_rank():
    routes = {"vector": [hit("dup", 0.9, 1), hit("dup", 0.8, 2)]}
    fused = reciprocal_rank_fusion(routes, k=60, top_n=10)
    assert len(fused) == 1
    assert fused[0]["score"] == 1.0


def test_empty_routes_return_empty():
    assert reciprocal_rank_fusion({"vector": [], "bm25": []}) == []


def test_top_n_truncation():
    routes = {"vector": [hit(f"d{i}", 1.0 - i * 0.001, i + 1) for i in range(20)]}
    fused = reciprocal_rank_fusion(routes, k=60, top_n=7)
    assert len(fused) == 7
    assert [h["rank"] for h in fused] == list(range(1, 8))
