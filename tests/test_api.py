"""端到端（不经过 HTTP）：验证图能跑通、埋点被记录、失败能降级。

不起 FastAPI、不需要 Qdrant：用 FakeRetriever 提供固定命中，
所以这组测试在 CI/离线环境也能跑，且耗时只有 mock LLM 的流式时间。
"""

from __future__ import annotations

import asyncio

from app.config import get_config, get_settings
from app.core.llm import MockLLM
from app.core.reranker import NoopReranker
from app.graph.deps import Deps
from app.graph.runtime import AgentRuntime
from app.observability.tracing import mark_retrieval_end, new_context, set_ctx
from app.retrieval.base import Hit

CONTENT = {
    "d1": "RRF 的 k 取 60 是原论文的经验值，让前几名的分数衰减更平缓，避免单路霸榜。",
    "d2": "BM25 的 k1 控制词频饱和程度，b 控制文档长度归一化的强度。",
    "d3": "重排使用交叉编码器，逐对计算相关度，成本随候选数线性增长。",
}


def _hit(doc_id: str, score: float, rank: int, source: str) -> Hit:
    return Hit(
        doc_id=doc_id,
        content=CONTENT[doc_id],
        title=f"标题-{doc_id}",
        source=source,
        score=score,
        rank=rank,
        metadata={},
    )


class FakeRetriever:
    def __init__(self, name: str, hits: list[Hit]) -> None:
        self.name = name
        self._hits = hits
        self.calls = 0

    async def search(self, query: str, top_k: int) -> list[Hit]:
        self.calls += 1
        return list(self._hits[:top_k])

    async def health(self) -> bool:
        return True


class BrokenRetriever:
    name = "vector"

    async def search(self, query: str, top_k: int) -> list[Hit]:
        raise RuntimeError("qdrant down")

    async def health(self) -> bool:
        return False


class EmptyRetriever:
    def __init__(self, name: str) -> None:
        self.name = name

    async def search(self, query: str, top_k: int) -> list[Hit]:
        return []

    async def health(self) -> bool:
        return True


class SlowReranker:
    """模拟真实 Cross-Encoder 超时：永远比 timeout 慢。"""

    name = "local"

    async def rerank(self, query, hits, top_n, min_score, doc_max_chars):
        await asyncio.sleep(10)
        return [], []

    async def warmup(self) -> None:
        return None


def make_runtime(vector_retriever=None, bm25_retriever=None) -> AgentRuntime:
    vector = vector_retriever or FakeRetriever(
        "vector", [_hit("d1", 0.90, 1, "vector"), _hit("d3", 0.70, 2, "vector")]
    )
    bm25 = bm25_retriever or FakeRetriever(
        "bm25", [_hit("d1", 0.80, 1, "bm25"), _hit("d2", 0.60, 2, "bm25")]
    )
    deps = Deps(
        settings=get_settings(),
        config=get_config(),
        embedding=None,  # FakeRetriever 不走向量编码，仅在真实实现里使用
        vector=vector,
        bm25=bm25,
        reranker=NoopReranker(),
        llm=MockLLM(get_config().llm),
    )
    return AgentRuntime(deps)


async def drain(runtime: AgentRuntime, query: str):
    ctx = new_context(query)
    set_ctx(ctx)
    deltas = 0
    nodes: set[str] = set()
    async for mode, chunk in runtime.stream(query, trace_id=ctx.trace_id):
        if mode == "custom":
            if chunk.get("type") == "delta":
                deltas += 1
        elif mode == "updates":
            for node_name, out in chunk.items():
                nodes.add(node_name)
                if isinstance(out, dict) and "messages" in out:
                    mark_retrieval_end(ctx)  # 模拟 API 层的打点位置
    return ctx, deltas, nodes


async def test_full_chain_produces_answer():
    runtime = make_runtime()
    ctx, deltas, nodes = await drain(runtime, "RRF 的 k 为什么取 60")

    assert deltas > 0, "应产出流式 delta"
    assert {
        "vector_recall",
        "bm25_recall",
        "rrf_fuse",
        "coarse_rank",
        "rerank",
        "build_context",
        "generate",
    } <= nodes
    assert ctx.t_first_token > 0
    assert ctx.t_retrieval_end > 0


async def test_ttft_decomposition_is_consistent():
    runtime = make_runtime()
    ctx, _, _ = await drain(runtime, "RRF 的 k 为什么取 60")

    assert ctx.retrieval_ms > 0
    assert ctx.llm_ttft_ms > 0
    # 三者关系：ttft = retrieval + llm_ttft（毫秒级误差）
    drift = abs(ctx.ttft_ms - ctx.retrieval_ms - ctx.llm_ttft_ms)
    assert drift < 20, f"ttft decomposition drift={drift:.2f}ms"


async def test_all_nodes_recorded_in_context():
    runtime = make_runtime()
    ctx, _, _ = await drain(runtime, "RRF 的 k 为什么取 60")

    recorded = set(ctx.node_metrics)
    assert len(recorded) >= 7
    assert "rerank" in recorded
    assert "duration_ms" in ctx.node_metrics["rerank"]


async def test_node_tokens_attributed_to_generate():
    runtime = make_runtime()
    ctx, _, _ = await drain(runtime, "RRF 的 k 为什么取 60")

    gen = ctx.node_metrics["generate"]
    assert "tokens" in gen
    assert gen["tokens"]["completion_tokens"] > 0
    assert gen["tokens"]["estimated"] is True  # mock 模式必须标记为估算
    assert ctx.total_completion_tokens > 0


async def test_vector_failure_degrades_instead_of_raising():
    runtime = make_runtime(vector_retriever=BrokenRetriever())
    ctx, deltas, nodes = await drain(runtime, "RRF 的 k 为什么取 60")

    assert deltas > 0, "单路故障仍应产出答案"
    assert "vector_unavailable" in ctx.degraded
    assert "bm25_recall" in nodes


async def test_empty_recall_short_circuits_generate():
    runtime = make_runtime(EmptyRetriever("vector"), EmptyRetriever("bm25"))
    ctx, deltas, nodes = await drain(runtime, "完全无关的提问")

    assert "generate" not in nodes, "空召回不应调用 LLM"
    assert "empty_recall" in ctx.degraded
    assert deltas == 0
    assert ctx.t_first_token == 0


async def test_rerank_disabled_flag_skips_reranker():
    runtime = make_runtime()
    ctx = new_context("RRF 的 k 为什么取 60")
    set_ctx(ctx)
    nodes: set[str] = set()
    async for mode, chunk in runtime.stream(
        "RRF 的 k 为什么取 60", trace_id=ctx.trace_id, flags={"enable_rerank": False}
    ):
        if mode == "updates":
            nodes |= set(chunk)
    assert "rerank" in nodes  # 节点仍执行，只是内部跳过模型
    assert not ctx.degraded


async def test_rewrite_flag_does_not_pollute_query_in_mock():
    """回归：mock 模式下改写节点收到的是「【原始问题】...」，
    如果 mock 把它当成检索 prompt，会把说明文字当成改写结果，直接毁掉检索。
    同时断言改写确实多花了一次 LLM 调用（D4 演示的正是这个成本）。
    """
    runtime = make_runtime()
    ctx = new_context("RRF 的 k 为什么取 60")
    set_ctx(ctx)
    rewritten = None
    async for mode, chunk in runtime.stream(
        "RRF 的 k 为什么取 60", trace_id=ctx.trace_id, flags={"enable_rewrite": True}
    ):
        if mode == "updates" and "analyze_query" in chunk:
            rewritten = chunk["analyze_query"].get("rewritten_query")

    assert rewritten
    assert "RRF" in rewritten
    assert "mock" not in rewritten.lower()
    assert len(rewritten) <= 200

    metric = ctx.node_metrics["analyze_query"]
    assert metric["tokens"]["prompt_tokens"] > 0, "改写节点应产生 token 消耗"


async def test_rerank_timeout_falls_back_to_coarse():
    """真实踩到的路径：重排超时不能 500，也不能卡住，必须透传粗排结果并记降级。

    config.yaml 里 timeout_ms=1500，所以这条测试会真实等 1.5s。
    """
    runtime = make_runtime()
    runtime.deps.reranker = SlowReranker()  # get_deps() 返回同一对象，改动即时生效

    ctx, deltas, nodes = await drain(runtime, "RRF 的 k 为什么取 60")

    assert "rerank_timeout" in ctx.degraded
    assert deltas > 0, "重排超时仍应产出答案"
    # 假语料一共只融合出 3 条（d1 双路命中），降级后应原样透传，而不是空
    assert ctx.node_metrics["rerank"]["hits"] == 3
    assert ctx.t_first_token > 0
