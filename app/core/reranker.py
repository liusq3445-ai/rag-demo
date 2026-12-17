"""Reranker 抽象：Cross-Encoder 精排。

为什么必须放在粗排之后：cross-encoder 要对每个 (query, doc) 做一次完整前向，
成本是 O(n)。100 条 × ~11ms = 1.1s，TTFT 直接崩；50→20 的粗排把它压到 220ms，
是链路里性价比最高的一环。

注意：predict 是同步阻塞调用。节点侧用 asyncio.wait_for 包住 to_thread，
超时会放弃等待（线程仍在跑，属可接受的泄漏），主流程不被阻塞。
"""

from __future__ import annotations

import asyncio
import logging
import math

from app.config import Settings, get_settings
from app.retrieval.base import Hit

log = logging.getLogger("rag.agent")


class Reranker:
    name: str = "base"

    async def rerank(
        self, query: str, hits: list[Hit], top_n: int, min_score: float, doc_max_chars: int
    ) -> tuple[list[Hit], list[float]]:
        raise NotImplementedError

    async def warmup(self) -> None:
        return None


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class BGEReranker(Reranker):
    name = "local"

    def __init__(self, model_name: str, batch_size: int = 16, doc_max_chars: int = 512) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.doc_max_chars = doc_max_chars
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def _predict(self, query: str, docs: list[str]) -> list[float]:
        model = self._load()
        pairs = [[query, doc[: self.doc_max_chars]] for doc in docs]
        raw = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return [_sigmoid(float(x)) for x in raw]

    async def rerank(
        self, query: str, hits: list[Hit], top_n: int, min_score: float, doc_max_chars: int
    ) -> tuple[list[Hit], list[float]]:
        if not hits:
            return [], []
        docs = [hit.get("content", "")[:doc_max_chars] for hit in hits]
        scores = await asyncio.to_thread(self._predict, query, docs)
        return _apply_scores(hits, scores, top_n, min_score), scores

    async def warmup(self) -> None:
        await asyncio.to_thread(self._predict, "预热", ["预热文本"])


class NoopReranker(Reranker):
    """透传：用粗排顺序 + 递减分数模拟，用于对比"重排开/关"的影响。"""

    name = "none"

    async def rerank(
        self, query: str, hits: list[Hit], top_n: int, min_score: float, doc_max_chars: int
    ) -> tuple[list[Hit], list[float]]:
        picked = hits[:top_n]
        total = len(picked) + 1
        scores = [round(1.0 - idx / total, 4) for idx in range(len(picked))]
        return _apply_scores(picked, scores, top_n, min_score=0.0), scores


def _apply_scores(hits: list[Hit], scores: list[float], top_n: int, min_score: float) -> list[Hit]:
    paired = sorted(zip(hits, scores, strict=False), key=lambda x: -x[1])

    out: list[Hit] = []
    for hit, score in paired:
        if score < min_score:
            continue
        if len(out) >= top_n:
            break
        metadata = dict(hit.get("metadata") or {})
        metadata["rerank_score"] = round(float(score), 6)
        out.append(
            Hit(
                doc_id=hit["doc_id"],
                content=hit.get("content", ""),
                title=hit.get("title", ""),
                source="rerank",
                score=round(float(score), 6),
                rank=len(out) + 1,
                metadata=metadata,
            )
        )
    return out


def build_reranker(settings: Settings | None = None) -> Reranker:
    s = settings or get_settings()
    if (s.reranker_provider or "local").lower() == "none":
        return NoopReranker()
    try:
        import sentence_transformers  # noqa: F401
    except Exception:  # noqa: BLE001
        log.warning(
            "reranker_fallback_none",
            extra={"data": {"reason": "sentence-transformers not installed"}},
        )
        return NoopReranker()
    return BGEReranker(s.reranker_model)


async def get_ready_reranker(settings: Settings | None = None) -> Reranker:
    s = settings or get_settings()
    reranker = build_reranker(s)
    try:
        await reranker.warmup()
        return reranker
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "reranker_warmup_failed_fallback_none",
            extra={"data": {"provider": reranker.name, "err": str(exc)[:300]}},
        )
        return NoopReranker()
