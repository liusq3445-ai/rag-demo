"""Reciprocal Rank Fusion（Cormack et al., 2009）。

score(d) = Σ_r  w_r / (k + rank_r(d))

几个容易写错的点，这里全部显式处理：
1. rank 从 1 开始（rank=0 会让首名分数虚高一个量级）；
2. 同一路内重复 doc_id 只按最高位次计一次，否则重复切片会自我加权；
3. 分数归一化到 [0,1]（除以"所有非空路都排第 1"的理论最大值），
   否则双路命中的分数约为单路的 2 倍，下游粗排的绝对阈值失去意义；
4. k 越小头部差异被放大，k=60 是原论文经验值，让前 10 名平缓衰减。
"""

from __future__ import annotations

from app.retrieval.base import Hit


def reciprocal_rank_fusion(
    routes: dict[str, list[Hit]],
    k: int = 60,
    weights: dict[str, float] | None = None,
    top_n: int = 50,
) -> list[Hit]:
    weights = weights or {}
    if k <= 0:
        raise ValueError("k must be positive")

    acc: dict[str, dict] = {}
    non_empty: list[str] = []

    for route, hits in routes.items():
        if not hits:
            continue
        non_empty.append(route)
        weight = float(weights.get(route, 1.0))

        seen: set[str] = set()
        rank = 0
        # 调用方通常已按 score 降序，这里再排一次，保证 rank 语义不依赖调用方
        for hit in sorted(hits, key=lambda h: h.get("score", 0.0), reverse=True):
            doc_id = str(hit["doc_id"])
            if doc_id in seen:
                continue
            seen.add(doc_id)
            rank += 1
            entry = acc.get(doc_id)
            if entry is None:
                entry = {"hit": hit, "score": 0.0, "origins": set(), "best_rank": rank}
                acc[doc_id] = entry
            entry["score"] += weight / (k + rank)
            entry["origins"].add(route)
            entry["best_rank"] = min(entry["best_rank"], rank)

    max_possible = sum(float(weights.get(r, 1.0)) for r in non_empty) / (k + 1)
    if acc and max_possible > 0:
        for entry in acc.values():
            entry["score"] = round(min(entry["score"] / max_possible, 1.0), 6)

    ordered = sorted(acc.values(), key=lambda e: (-e["score"], e["best_rank"]))
    fused: list[Hit] = []
    for rank, entry in enumerate(ordered[: max(top_n, 0)], start=1):
        src: Hit = entry["hit"]
        metadata = dict(src.get("metadata") or {})
        metadata["origins"] = sorted(entry["origins"])
        fused.append(
            Hit(
                doc_id=src["doc_id"],
                content=src.get("content", ""),
                title=src.get("title", ""),
                source="fused",
                score=float(entry["score"]),
                rank=rank,
                metadata=metadata,
            )
        )
    return fused
