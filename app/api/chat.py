"""SSE 问答接口。

TTFT 在这里闭环：
    t0            进入接口（new_context 记 perf_counter）
    t_retrieval   build_context 产出 messages 的时刻
    t_first_token generate 节点推第一个 delta 时（mark_first_token）
三个值分别上报，才能把"变慢"归因到检索侧还是模型侧。

事件顺序：meta -> retrieval -> delta* -> (notice) -> done
retrieval 在 LLM 之前 flush，用户先看到"已检索到 N 篇"，不必干等。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.graph.deps import get_deps
from app.graph.runtime import AgentRuntime
from app.observability import metrics as M
from app.observability.tracing import (
    mark_retrieval_end,
    new_context,
    set_ctx,
)
from app.retrieval.context import FALLBACK_ANSWER
from app.schemas import ChatRequest

router = APIRouter()
log = logging.getLogger("rag.agent")


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/chat")
async def chat(req: ChatRequest, request: Request):
    runtime: AgentRuntime = request.app.state.runtime
    deps = get_deps()
    ctx = new_context(req.query, req.session_id)
    set_ctx(ctx)
    model = deps.llm.model
    M.INFLIGHT.inc()

    async def event_stream():
        status = "ok"
        funnel: dict[str, int] = {}
        docs: list[dict] = []
        retrieval_sent = False
        answer_chars = 0
        usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "estimated": True}

        try:
            yield _sse(
                "meta",
                {
                    "trace_id": ctx.trace_id,
                    "model": model,
                    "mode": deps.llm.mode,
                    "flags": req.flags,
                    "top_k": req.top_k,
                },
            )

            async for mode, chunk in runtime.stream(
                req.query,
                trace_id=ctx.trace_id,
                session_id=req.session_id,
                top_k=req.top_k,
                flags=req.flags,
            ):
                if mode == "custom":
                    if not isinstance(chunk, dict):
                        continue
                    kind = chunk.get("type")
                    if kind == "delta":
                        text = chunk.get("text", "")
                        if text:
                            answer_chars += len(text)
                            yield _sse("delta", {"text": text})
                    elif kind == "notice":
                        yield _sse(
                            "notice",
                            {"reason": chunk.get("reason"), "detail": chunk.get("detail")},
                        )
                    continue

                # mode == "updates"：只含本节点增量，累积出漏斗与最终文档
                for out in (chunk or {}).values():
                    if not isinstance(out, dict):
                        continue
                    for key, route in (
                        ("vector_hits", "vector"),
                        ("bm25_hits", "bm25"),
                        ("fused_hits", "fused"),
                        ("coarse_hits", "coarse"),
                    ):
                        if key in out:
                            funnel[route] = len(out[key])
                    if "reranked_hits" in out:
                        funnel["rerank"] = len(out["reranked_hits"])
                        docs = [
                            {
                                "doc_id": h.get("doc_id", ""),
                                "title": h.get("title", ""),
                                "score": round(float(h.get("score", 0.0)), 4),
                            }
                            for h in out["reranked_hits"]
                        ]
                    if "messages" in out:
                        mark_retrieval_end(ctx)
                        if not retrieval_sent:
                            retrieval_sent = True
                            yield _sse(
                                "retrieval",
                                {"query": req.query, "funnel": dict(funnel), "docs": docs},
                            )
                    if isinstance(out.get("usage"), dict):
                        usage = out["usage"]

            # 空召回会短路到 END，此时没有 generate：补一句兜底文案，绝不返回空答案
            if answer_chars == 0:
                answer_chars = len(FALLBACK_ANSWER)
                yield _sse("delta", {"text": FALLBACK_ANSWER})

            if ctx.degraded:
                status = "degraded"
            yield _sse("done", {"answer_len": answer_chars, "usage": usage, "trace": _trace(ctx)})

        except asyncio.CancelledError:
            status = "cancelled"
            log.warning("client_disconnected", extra={"data": {"answer_chars": answer_chars}})
            raise
        except Exception as exc:  # noqa: BLE001 - 流已开始，只能以 notice+done 收尾
            status = "error"
            log.exception("request_failed")
            yield _sse("notice", {"reason": "internal_error", "detail": str(exc)[:200]})
            yield _sse("done", {"answer_len": answer_chars, "usage": usage, "trace": _trace(ctx)})

        finally:
            total = time.perf_counter() - ctx.t0
            M.INFLIGHT.dec()
            M.REQUESTS.labels(status=status, model=model).inc()
            M.REQUEST_DURATION.labels(status=status).observe(total)
            if ctx.t_first_token:
                M.TTFT.labels(model=model).observe(ctx.t_first_token - ctx.t0)
            if ctx.t_retrieval_end:
                M.PHASE_DURATION.labels(phase="retrieval").observe(ctx.t_retrieval_end - ctx.t0)
                M.PHASE_DURATION.labels(phase="generation").observe(
                    max(total - (ctx.t_retrieval_end - ctx.t0), 0.0)
                )
            log.info(
                "request_end",
                extra={
                    "data": {
                        "status": status,
                        "ttft_ms": ctx.ttft_ms,
                        "retrieval_ms": ctx.retrieval_ms,
                        "total_ms": round(total * 1000, 2),
                        "prompt_tokens": ctx.total_prompt_tokens,
                        "completion_tokens": ctx.total_completion_tokens,
                        "funnel": funnel,
                        "degraded": sorted(set(ctx.degraded)),
                    }
                },
            )

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",  # nginx 下必须，否则流式会被整段缓冲
    }
    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=headers)


def _trace(ctx) -> dict:
    return {
        "ttft_ms": ctx.ttft_ms,
        "retrieval_ms": ctx.retrieval_ms,
        "llm_ttft_ms": ctx.llm_ttft_ms,
        "total_ms": ctx.ms(ctx.t0, time.perf_counter()),
        "degraded": sorted(set(ctx.degraded)),
        "nodes": ctx.node_metrics,
    }
