"""图装配。

两条边从 analyze_query 分叉到 vector/bm25，再共同汇入 rrf_fuse。
LangGraph 是 Pregel/BSP 超步模型：join 节点的所有入边到齐后才会在下一超步执行，
所以并行召回天然是 barrier，不需要手写 asyncio.gather。
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.graph import nodes
from app.graph.state import RAGState

# 节点名 -> 实现函数。放在这里是为了让启动自检能逐个确认"是否被 @instrument_node 包过"
# （装饰器用 functools.wraps，被包过的函数会有 __wrapped__ 属性）。
NODE_FUNCS = {
    "analyze_query": nodes.analyze_query,
    "vector_recall": nodes.vector_recall,
    "bm25_recall": nodes.bm25_recall,
    "rrf_fuse": nodes.rrf_fuse,
    "coarse_rank": nodes.coarse_rank_node,
    "rerank": nodes.rerank_node,
    "build_context": nodes.build_context_node,
    "generate": nodes.generate,
}


def build_graph(checkpointer=None):
    graph = StateGraph(RAGState)

    for name, fn in NODE_FUNCS.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "analyze_query")

    # fan-out：两条并行分支
    graph.add_edge("analyze_query", "vector_recall")
    graph.add_edge("analyze_query", "bm25_recall")

    # join barrier：两个分支都完成后才融合
    graph.add_edge("vector_recall", "rrf_fuse")
    graph.add_edge("bm25_recall", "rrf_fuse")

    graph.add_edge("rrf_fuse", "coarse_rank")
    graph.add_edge("coarse_rank", "rerank")
    graph.add_edge("rerank", "build_context")

    # 空召回时短路，不调 LLM
    graph.add_conditional_edges(
        "build_context",
        nodes.route_after_context,
        {"generate": "generate", "end": END},
    )
    graph.add_edge("generate", END)

    return graph.compile(checkpointer=checkpointer)
