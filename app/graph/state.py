"""LangGraph 状态定义。

并行分支的写入规则（最容易踩的坑）：
- 同一 superstep 里两个节点写同一字段 -> InvalidUpdateError，除非该字段声明了 reducer。
- 因此各召回分支写**专属字段**（vector_hits / bm25_hits），互不重叠；
- 只有 branch_errors 和 degraded 允许两边同时写，用 operator.add 合并。

rank 语义统一从 1 开始，RRF 的 1/(k+rank) 依赖这一点。
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from app.retrieval.base import Hit


class RAGState(TypedDict, total=False):
    # ---- 输入 ----
    query: str
    trace_id: str
    session_id: str
    top_k: int
    flags: dict

    # ---- 中间产物（并行分支各写各的）----
    rewritten_query: str
    vector_hits: list[Hit]
    bm25_hits: list[Hit]
    fused_hits: list[Hit]
    coarse_hits: list[Hit]
    reranked_hits: list[Hit]
    rerank_scores: list[float]
    context: str
    context_tokens: int
    messages: list[dict]

    # ---- 并行分支的公共写入，必须 reducer ----
    branch_errors: Annotated[list[dict], operator.add]
    degraded: Annotated[list[str], operator.add]

    # ---- 输出 ----
    answer: str
    usage: dict


def initial_state(
    query: str, trace_id: str, session_id: str = "-", top_k: int = 5, flags: dict | None = None
) -> RAGState:
    return RAGState(
        query=query,
        trace_id=trace_id,
        session_id=session_id,
        top_k=top_k,
        flags=flags or {},
        branch_errors=[],
        degraded=[],
    )
