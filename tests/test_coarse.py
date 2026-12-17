from __future__ import annotations

from app.retrieval.base import Hit
from app.retrieval.coarse import coarse_rank


def hit(doc_id: str, content: str, score: float, rank: int, origins: list[str]) -> Hit:
    return Hit(
        doc_id=doc_id,
        content=content,
        title=doc_id,
        source="fused",
        score=score,
        rank=rank,
        metadata={"origins": origins},
    )


def test_term_coverage_beats_high_rrf_noise():
    hits = [
        hit("noise", "完全无关的一段文字，讲的是别的事情", 0.9, 1, ["vector"]),
        hit("good", "RRF 的 k 取 60 是因为原论文实验表明该值更鲁棒", 0.5, 2, ["vector", "bm25"]),
    ]
    ranked = coarse_rank(hits, "RRF 的 k 为什么取 60", top_n=2)
    assert ranked[0]["doc_id"] == "good"
    assert ranked[0]["rank"] == 1


def test_length_feature_penalizes_extremes():
    short = hit("short", "短", 0.8, 1, ["vector"])
    ideal = hit("ideal", "字" * 220, 0.8, 2, ["vector"])
    ranked = coarse_rank([short, ideal], "测试", top_n=2)
    by_id = {h["doc_id"]: h for h in ranked}
    assert by_id["ideal"]["score"] > by_id["short"]["score"]


def test_cover_feature_rewards_dual_route():
    single = hit("single", "相同内容" * 40, 0.8, 1, ["vector"])
    dual = hit("dual", "相同内容" * 40, 0.8, 2, ["vector", "bm25"])
    ranked = coarse_rank([single, dual], "内容", top_n=2)
    by_id = {h["doc_id"]: h for h in ranked}
    assert by_id["dual"]["score"] > by_id["single"]["score"]


def test_empty_hits():
    assert coarse_rank([], "q", top_n=5) == []


def test_features_are_recorded():
    ranked = coarse_rank(
        [hit("a", "RRF 的 k 取 60", 1.0, 1, ["vector", "bm25"])], "RRF k 60", top_n=1
    )
    features = ranked[0]["metadata"]["coarse_features"]
    assert set(features) == {"rrf", "cover", "term", "len"}
    assert features["cover"] == 1.0


def test_top_n_truncation():
    hits = [hit(f"d{i}", "内容" * 50, 1.0 - i * 0.01, i + 1, ["vector"]) for i in range(50)]
    assert len(coarse_rank(hits, "内容", top_n=20)) == 20
