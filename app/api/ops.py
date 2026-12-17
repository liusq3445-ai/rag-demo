"""运维与调试接口：healthz / readyz / metrics / debug-retrieve。"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.graph import nodes
from app.graph.deps import get_deps
from app.graph.state import initial_state
from app.observability import metrics as M
from app.observability.tracing import new_context, set_ctx
from app.schemas import DocBrief, RetrieveRequest, RetrieveResponse

router = APIRouter()
log = logging.getLogger("rag.agent")


@router.get("/healthz", tags=["ops"])
async def healthz() -> dict:
    """存活探针：只要进程活着就 200，不检依赖。"""
    return {"status": "ok"}


@router.get("/readyz", tags=["ops"])
async def readyz(response: Response) -> dict:
    """就绪探针：依赖不可用时 503，供 k8s / compose healthcheck 使用。"""
    deps = get_deps()
    vector_ok = await deps.vector.health()
    bm25_ok = deps.bm25.ready
    ready = vector_ok and bm25_ok
    if not ready:
        response.status_code = 503
    return {
        "status": "ready" if ready else "degraded",
        "vector": vector_ok,
        "bm25": bm25_ok,
        "embedding": deps.embedding.name,
        "reranker": deps.reranker.name,
        "llm_mode": deps.settings.llm_mode,
        "llm_model": deps.llm.model,
        "collection": deps.vector.collection,
        "index_docs": deps.bm25.doc_count,
    }


@router.get("/metrics", tags=["ops"])
def metrics() -> Response:
    return Response(generate_latest(M.EXPORT_REGISTRY), media_type=CONTENT_TYPE_LATEST)


def _brief(hits: list[dict], limit: int = 200) -> list[DocBrief]:
    return [
        DocBrief(
            doc_id=str(h.get("doc_id", "")),
            title=str(h.get("title", "")),
            score=round(float(h.get("score", 0.0)), 4),
            content=str(h.get("content", ""))[:limit],
        )
        for h in hits
    ]


@router.post("/api/v1/debug/retrieve", response_model=RetrieveResponse, tags=["ops"])
async def debug_retrieve(req: RetrieveRequest) -> RetrieveResponse:
    """只跑检索链路（不生成），用于调参时看漏斗每一环的结果。

    这里顺序执行节点而不是走图：需要在中途截停，且要保留每一阶段的原始列表。
    """
    ctx = new_context(req.query)
    set_ctx(ctx)
    state = initial_state(req.query, ctx.trace_id, top_k=req.top_k)

    def merge(out: dict) -> None:
        for key, value in out.items():
            if key in ("degraded", "branch_errors"):
                state[key] = list(state.get(key) or []) + list(value)
            else:
                state[key] = value

    merge(await nodes.analyze_query(state))
    vector_out, bm25_out = await asyncio.gather(
        nodes.vector_recall(state), nodes.bm25_recall(state)
    )
    merge(vector_out)
    merge(bm25_out)
    merge(await nodes.rrf_fuse(state))
    merge(await nodes.coarse_rank_node(state))
    merge(await nodes.rerank_node(state))
    merge(await nodes.build_context_node(state))

    return RetrieveResponse(
        trace_id=ctx.trace_id,
        query=req.query,
        funnel={
            "vector": len(state.get("vector_hits") or []),
            "bm25": len(state.get("bm25_hits") or []),
            "fused": len(state.get("fused_hits") or []),
            "coarse": len(state.get("coarse_hits") or []),
            "rerank": len(state.get("reranked_hits") or []),
        },
        vector=_brief(state.get("vector_hits") or []),
        bm25=_brief(state.get("bm25_hits") or []),
        fused=_brief(state.get("fused_hits") or []),
        coarse=_brief(state.get("coarse_hits") or []),
        rerank=_brief(state.get("reranked_hits") or []),
        degraded=sorted(set(state.get("degraded") or [])),
    )
