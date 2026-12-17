"""8 个 LangGraph 节点。

约定：节点只做"取 state -> 调能力层 -> 返回增量 state"，
耗时/token/命中/异常/降级由 @instrument_node 统一采集，业务代码里没有一行指标。
所有依赖可失败的节点都在内部消化异常并返回 degraded，绝不让单个依赖把整链打成 500。
"""

from __future__ import annotations

import asyncio
import logging

from app.core.llm import CircuitOpenError, LLMTimeoutError, classify_error
from app.graph.deps import get_deps
from app.graph.state import RAGState
from app.observability import metrics as M
from app.observability.tracing import get_ctx, instrument_node, mark_first_token
from app.retrieval.coarse import coarse_rank
from app.retrieval.context import FALLBACK_ANSWER, build_context
from app.retrieval.rrf import reciprocal_rank_fusion

log = logging.getLogger("rag.agent")

_REASON_BY_CODE = {
    "429": M.Reason.LLM_RATE_LIMITED,
    "timeout": M.Reason.LLM_TIMEOUT,
}

_DEGRADED_LLM_TEXT = "模型服务暂时不可用，已保留检索到的资料，请稍后重试。"


def _writer():
    """取 LangGraph 的自定义流写入器；不在图上下文时退化为 no-op（便于单测）。"""
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    except Exception:  # noqa: BLE001
        return lambda _payload: None


# ---------------------------------------------------------------- N1 查询改写
@instrument_node("analyze_query")
async def analyze_query(state: RAGState) -> dict:
    deps = get_deps()
    flags = state.get("flags") or {}
    query = state["query"]
    enabled = bool(flags.get("enable_rewrite", deps.config.graph.enable_rewrite_default))
    if not enabled:
        return {"rewritten_query": query}

    messages = [
        {
            "role": "system",
            "content": (
                "你是查询改写器。把用户问题改写成更适合检索的一句话：保留关键术语与专有名词，"
                "补全指代，不要回答，不要解释，只输出改写后的查询本身。"
            ),
        },
        {"role": "user", "content": f"【原始问题】{query}"},
    ]
    buffer = ""
    usage: dict | None = None
    try:
        async for delta, chunk_usage in deps.llm.stream(messages):
            if delta:
                buffer += delta
            if chunk_usage is not None:
                usage = chunk_usage
        rewritten = buffer.strip().splitlines()[0][:200] if buffer.strip() else query
        out: dict = {"rewritten_query": rewritten}
        if usage:
            out["usage"] = usage
        return out
    except Exception as exc:  # noqa: BLE001 - 改写失败不影响主链路
        log.warning("rewrite_failed", extra={"data": {"err": str(exc)[:200]}})
        return {"rewritten_query": query, "degraded": [M.Reason.REWRITE_FAILED]}


# ---------------------------------------------------------------- N2 向量召回
@instrument_node("vector_recall")
async def vector_recall(state: RAGState) -> dict:
    deps = get_deps()
    query = state.get("rewritten_query") or state["query"]
    try:
        # 再包一层 1.5s 硬超时：qdrant client 内部对失败连接有自带重试，
        # 只设 client timeout 无法把"向量库挂了"的降级延迟压下来（实测仍要 2s）。
        # 正常检索是 16~30ms，1.5s 足够宽松，不会误伤。
        hits = await asyncio.wait_for(
            deps.vector.search(query, deps.config.retrieval.vector_top_k), timeout=1.5
        )
        return {"vector_hits": hits}
    except Exception as exc:  # noqa: BLE001
        log.warning("vector_recall_failed", extra={"data": {"err": str(exc)[:200]}})
        return {
            "vector_hits": [],
            "branch_errors": [{"node": "vector_recall", "error": str(exc)[:200]}],
            "degraded": [M.Reason.VECTOR_UNAVAILABLE],
        }


# ---------------------------------------------------------------- N3 BM25 召回
@instrument_node("bm25_recall")
async def bm25_recall(state: RAGState) -> dict:
    deps = get_deps()
    query = state.get("rewritten_query") or state["query"]
    try:
        hits = await deps.bm25.search(query, deps.config.retrieval.bm25_top_k)
        return {"bm25_hits": hits}
    except Exception as exc:  # noqa: BLE001
        log.warning("bm25_recall_failed", extra={"data": {"err": str(exc)[:200]}})
        return {
            "bm25_hits": [],
            "branch_errors": [{"node": "bm25_recall", "error": str(exc)[:200]}],
            "degraded": [M.Reason.BM25_UNAVAILABLE],
        }


# ---------------------------------------------------------------- N4 RRF 融合
@instrument_node("rrf_fuse")
async def rrf_fuse(state: RAGState) -> dict:
    deps = get_deps()
    cfg = deps.config.retrieval
    fused = reciprocal_rank_fusion(
        {"vector": state.get("vector_hits") or [], "bm25": state.get("bm25_hits") or []},
        k=cfg.rrf_k,
        weights=cfg.rrf_weights,
        top_n=cfg.fused_top_n,
    )
    if not fused:
        M.EMPTY_RECALL.inc()
        return {"fused_hits": [], "degraded": [M.Reason.EMPTY_RECALL]}
    return {"fused_hits": fused}


# ---------------------------------------------------------------- N5 粗排
@instrument_node("coarse_rank")
async def coarse_rank_node(state: RAGState) -> dict:
    deps = get_deps()
    hits = state.get("fused_hits") or []
    if not hits:
        return {"coarse_hits": []}
    try:
        ranked = coarse_rank(
            hits,
            state["query"],
            weights=deps.config.coarse_weights,
            optimal_len=deps.config.coarse_optimal_len,
            top_n=deps.config.retrieval.coarse_top_n,
        )
        return {"coarse_hits": ranked}
    except Exception as exc:  # noqa: BLE001 - 粗排是纯计算，异常时透传保持链路
        log.warning("coarse_rank_failed", extra={"data": {"err": str(exc)[:200]}})
        return {"coarse_hits": hits[: deps.config.retrieval.coarse_top_n]}


# ---------------------------------------------------------------- N6 重排
@instrument_node("rerank")
async def rerank_node(state: RAGState) -> dict:
    deps = get_deps()
    cfg = deps.config
    hits = state.get("coarse_hits") or []
    top_n = cfg.retrieval.rerank_top_n
    if not hits:
        return {"reranked_hits": [], "rerank_scores": []}

    flags = state.get("flags") or {}
    if flags.get("enable_rerank") is False or deps.reranker.name == "none":
        picked = hits[:top_n]
        return {"reranked_hits": picked, "rerank_scores": [h.get("score", 0.0) for h in picked]}

    try:
        # 硬超时：predict 是同步阻塞，wait_for 只能放弃等待（线程仍在跑），
        # 但主流程不会被拖死——这是可接受的工程妥协，也是降级的意义所在。
        picked, scores = await asyncio.wait_for(
            deps.reranker.rerank(
                state["query"],
                hits,
                top_n=top_n,
                min_score=cfg.rerank.min_score,
                doc_max_chars=cfg.rerank.doc_max_chars,
            ),
            timeout=cfg.rerank.timeout_ms / 1000.0,
        )
        return {"reranked_hits": picked, "rerank_scores": scores}
    except TimeoutError:
        log.warning("rerank_timeout", extra={"data": {"timeout_ms": cfg.rerank.timeout_ms}})
        picked = hits[:top_n]
        return {
            "reranked_hits": picked,
            "rerank_scores": [h.get("score", 0.0) for h in picked],
            "degraded": [M.Reason.RERANK_TIMEOUT],
        }
    except Exception as exc:  # noqa: BLE001
        log.warning("rerank_failed", extra={"data": {"err": str(exc)[:200]}})
        picked = hits[:top_n]
        return {
            "reranked_hits": picked,
            "rerank_scores": [h.get("score", 0.0) for h in picked],
            "degraded": [M.Reason.RERANK_ERROR],
        }


# ---------------------------------------------------------------- N7 上下文构建
@instrument_node("build_context")
async def build_context_node(state: RAGState) -> dict:
    deps = get_deps()
    cfg = deps.config.context
    hits = state.get("reranked_hits") or []
    if not hits:
        return {"context": "", "context_tokens": 0, "messages": []}

    max_docs = min(cfg.max_docs, state.get("top_k") or cfg.max_docs)
    context_text, messages, tokens = build_context(
        hits,
        state["query"],
        max_docs=max_docs,
        doc_max_tokens=cfg.doc_max_tokens,
        total_max_tokens=cfg.total_max_tokens,
    )
    return {"context": context_text, "context_tokens": tokens, "messages": messages}


def route_after_context(state: RAGState) -> str:
    """无有效上下文时不做生成：省一次 LLM 调用，也避免模型凭空编造。"""
    return "generate" if state.get("messages") else "end"


# ---------------------------------------------------------------- N8 生成
@instrument_node("generate")
async def generate(state: RAGState) -> dict:
    deps = get_deps()
    ctx = get_ctx()
    push = _writer()
    messages = state.get("messages") or []

    if not messages:
        return {
            "answer": FALLBACK_ANSWER,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "estimated": True},
        }

    text = ""
    usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "estimated": True}
    degraded_reason: str | None = None
    notice: tuple[str, str] | None = None

    try:
        async for delta, chunk_usage in deps.llm.stream(messages):
            if delta:
                text += delta
                mark_first_token(ctx)  # 首个 token 到达即记，先于 flush
                push({"type": "delta", "text": delta})
            if chunk_usage is not None:
                usage = chunk_usage
    except CircuitOpenError as exc:
        notice = ("llm_circuit_open", str(exc)[:120])
        degraded_reason = M.Reason.LLM_ERROR
    except LLMTimeoutError as exc:
        notice = ("llm_timeout", str(exc)[:120])
        degraded_reason = M.Reason.LLM_TIMEOUT
    except Exception as exc:  # noqa: BLE001
        code = classify_error(exc)
        notice = (f"llm_error_{code}", str(exc)[:120])
        degraded_reason = _REASON_BY_CODE.get(code, M.Reason.LLM_ERROR)

    if notice is not None:
        push({"type": "notice", "reason": notice[0], "detail": notice[1]})
        if not text:
            text = _DEGRADED_LLM_TEXT
            push({"type": "delta", "text": text})
        return {"answer": text, "usage": usage, "degraded": [degraded_reason]}

    return {"answer": text, "usage": usage}
