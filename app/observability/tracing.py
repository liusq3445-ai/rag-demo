"""埋点上下文 + 节点装饰器。

核心约定（业务节点只需遵守，不需要写一行指标代码）：
- 返回值里以 `_hits` 结尾的 list  -> 自动采集该阶段命中数（路由名由 key 推导）
- 返回值里含 `usage` dict          -> 自动按节点归因 prompt/completion token
- 返回值里含 `degraded` list       -> 自动累加降级计数并写入请求上下文
- 返回值里含 `context_tokens` int  -> 自动采集上下文体积
- 返回值里含 `rerank_scores` list  -> 自动采集重排分数分布
"""

from __future__ import annotations

import contextlib
import functools
import logging
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field

from app.observability import metrics as M

log = logging.getLogger("rag.agent")

# 命中数字段名 -> 指标 route 值（reranked -> rerank 是唯一的非同名映射）
_ROUTE_KEY = {
    "vector": "vector",
    "bm25": "bm25",
    "fused": "fused",
    "coarse": "coarse",
    "reranked": "rerank",
}


@dataclass
class RunContext:
    trace_id: str
    query: str
    session_id: str = "-"
    t0: float = 0.0
    t_retrieval_end: float = 0.0
    t_first_token: float = 0.0
    node_metrics: dict[str, dict] = field(default_factory=dict)
    degraded: list[str] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0

    # ---------------- 派生量（全部基于 perf_counter，不受系统时钟调整影响）
    def ms(self, a: float, b: float) -> float:
        return round((b - a) * 1000, 2) if a and b and b >= a else 0.0

    @property
    def ttft_ms(self) -> float:
        return self.ms(self.t0, self.t_first_token)

    @property
    def retrieval_ms(self) -> float:
        return self.ms(self.t0, self.t_retrieval_end)

    @property
    def llm_ttft_ms(self) -> float:
        return self.ms(self.t_retrieval_end, self.t_first_token)


_CTX: ContextVar[RunContext | None] = ContextVar("rag_run_ctx", default=None)


def new_context(query: str, session_id: str = "-") -> RunContext:
    return RunContext(
        trace_id=uuid.uuid4().hex[:12],
        query=query,
        session_id=session_id,
        t0=time.perf_counter(),
    )


def set_ctx(ctx: RunContext) -> None:
    _CTX.set(ctx)


def get_ctx() -> RunContext | None:
    return _CTX.get()


def mark_first_token(ctx: RunContext | None) -> None:
    """只记第一次，后续 delta 不再覆盖。"""
    if ctx is not None and not ctx.t_first_token:
        ctx.t_first_token = time.perf_counter()


def mark_retrieval_end(ctx: RunContext | None) -> None:
    if ctx is not None and not ctx.t_retrieval_end:
        ctx.t_retrieval_end = time.perf_counter()


def instrument_node(node_name: str):
    """LangGraph 节点装饰器：耗时 / 调用 / 异常 / 命中 / token / 降级 一并采集。"""

    def deco(fn):
        @functools.wraps(fn)
        async def wrapper(state: dict, *args, **kwargs):
            ctx = get_ctx()
            started = time.perf_counter()
            M.mark_called(node_name)
            try:
                out = await fn(state, *args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - 重新抛出，语义不变
                dur = time.perf_counter() - started
                M.NODE_DURATION.labels(node=node_name).observe(dur)
                M.NODE_INVOCATIONS.labels(node=node_name, status="error").inc()
                M.NODE_ERRORS.labels(node=node_name, error_type=type(exc).__name__).inc()
                log.error(
                    "node_error",
                    extra={
                        "data": {
                            "node": node_name,
                            "dur_ms": round(dur * 1000, 2),
                            "err": str(exc)[:300],
                        }
                    },
                )
                raise
            _on_success(node_name, out or {}, time.perf_counter() - started, ctx)
            return out

        return wrapper

    return deco


def _on_success(node_name: str, out: dict, dur: float, ctx: RunContext | None) -> None:
    M.NODE_DURATION.labels(node=node_name).observe(dur)
    M.NODE_INVOCATIONS.labels(node=node_name, status="ok").inc()
    summary: dict = {"duration_ms": round(dur * 1000, 2)}

    for key, value in out.items():
        if key.endswith("_hits") and isinstance(value, list):
            route = _ROUTE_KEY.get(key[: -len("_hits")])
            if route:
                M.RECALL_HITS.labels(route=route).observe(len(value))
                summary["hits"] = len(value)

        elif key == "usage" and isinstance(value, dict):
            prompt = int(value.get("prompt_tokens") or 0)
            completion = int(value.get("completion_tokens") or 0)
            estimated = bool(value.get("estimated"))
            M.NODE_TOKENS.labels(node=node_name, kind="prompt").inc(prompt)
            M.NODE_TOKENS.labels(node=node_name, kind="completion").inc(completion)
            summary["tokens"] = {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "estimated": estimated,
            }
            if ctx:
                ctx.total_prompt_tokens += prompt
                ctx.total_completion_tokens += completion

        elif key == "context_tokens" and isinstance(value, int):
            M.CONTEXT_TOKENS.observe(value)
            summary["context_tokens"] = value

        elif key == "rerank_scores" and isinstance(value, list):
            for score in value[:64]:
                with contextlib.suppress(TypeError, ValueError):
                    M.RERANK_SCORE.observe(float(score))

        elif key == "degraded" and isinstance(value, list):
            for reason in value:
                M.DEGRADED.labels(reason=str(reason)).inc()
                if ctx is not None and reason not in ctx.degraded:
                    ctx.degraded.append(str(reason))
            if value:
                summary["degraded"] = [str(x) for x in value]

    if ctx is not None:
        ctx.node_metrics[node_name] = summary

    log.info(
        "node_end",
        extra={
            "data": {
                "node": node_name,
                "dur_ms": summary["duration_ms"],
                "hits": summary.get("hits"),
                "degraded": summary.get("degraded"),
            }
        },
    )
