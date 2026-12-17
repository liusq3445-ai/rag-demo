"""粗排：RRF 之后的轻量内容打分（纯字符串运算，无模型，毫秒级）。

为什么需要它：RRF 只看"排名"，不看"内容"。两路都把一条泛泛而谈的段落排进前 20，
RRF 也会给它高分。粗排补上 4 个内容级信号，把真正覆盖 query 术语的段落顶上来，
同时顺手把 50 条压到 20 条，为重排省下 60% 的前向计算。
"""

from __future__ import annotations

from app.retrieval.base import Hit
from app.retrieval.text import tokenize

DEFAULT_WEIGHTS = {"rrf": 0.55, "cover": 0.15, "term": 0.20, "len": 0.10}

# 文档分词缓存：粗排每条都要算词覆盖，重复分词是纯浪费（20 条约 30ms）。
# 以 doc_id 为键；语料量小，缓存上限设 4096，超了整体清空（简单优于 LRU）。
_TOKEN_CACHE: dict[str, frozenset[str]] = {}
_CACHE_LIMIT = 4096


def _doc_tokens(doc_id: str, content: str) -> frozenset[str]:
    cached = _TOKEN_CACHE.get(doc_id)
    if cached is not None:
        return cached
    tokens = frozenset(tokenize(content))
    if len(_TOKEN_CACHE) >= _CACHE_LIMIT:
        _TOKEN_CACHE.clear()
    _TOKEN_CACHE[doc_id] = tokens
    return tokens


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _length_feature(length: int, optimal: int) -> float:
    """离最优长度越远分越低：超短是碎片，超长是噪声段。"""
    if optimal <= 0 or length <= 0:
        return 0.0
    return _clamp(1.0 - abs(length - optimal) / optimal)


def coarse_rank(
    hits: list[Hit],
    query: str,
    weights: dict[str, float] | None = None,
    optimal_len: int = 220,
    top_n: int = 20,
) -> list[Hit]:
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    query_tokens = set(tokenize(query))

    scored: list[tuple[float, dict, Hit]] = []
    for hit in hits:
        content = hit.get("content", "")
        origins = (hit.get("metadata") or {}).get("origins") or [hit.get("source", "")]

        f_rrf = _clamp(float(hit.get("score", 0.0)))
        f_cover = _clamp(len(origins) / 2.0)
        f_term = (
            len(query_tokens & _doc_tokens(hit["doc_id"], content)) / len(query_tokens)
            if query_tokens
            else 0.0
        )
        f_len = _length_feature(len(content), optimal_len)

        score = w["rrf"] * f_rrf + w["cover"] * f_cover + w["term"] * f_term + w["len"] * f_len
        scored.append(
            (
                score,
                {
                    "rrf": round(f_rrf, 4),
                    "cover": round(f_cover, 4),
                    "term": round(f_term, 4),
                    "len": round(f_len, 4),
                },
                hit,
            )
        )

    scored.sort(key=lambda x: (-x[0], x[2].get("rank", 10**6)))
    out: list[Hit] = []
    for rank, (score, features, hit) in enumerate(scored[: max(top_n, 0)], start=1):
        metadata = dict(hit.get("metadata") or {})
        metadata["coarse_features"] = features
        out.append(
            Hit(
                doc_id=hit["doc_id"],
                content=hit.get("content", ""),
                title=hit.get("title", ""),
                source="coarse",
                score=round(float(score), 6),
                rank=rank,
                metadata=metadata,
            )
        )
    return out
