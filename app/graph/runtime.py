"""运行时：编译单例 + 流式适配。"""

from __future__ import annotations

from collections.abc import AsyncIterator

from app.graph.builder import build_graph
from app.graph.deps import Deps, set_deps
from app.graph.state import initial_state


class AgentRuntime:
    def __init__(self, deps: Deps) -> None:
        self.deps = deps
        set_deps(deps)  # 节点函数通过模块级容器取依赖（LangGraph 节点签名固定）
        self.graph = build_graph()

    async def stream(
        self,
        query: str,
        *,
        trace_id: str,
        session_id: str = "-",
        top_k: int = 5,
        flags: dict | None = None,
    ) -> AsyncIterator[tuple[str, dict]]:
        """产出 ("custom", {...delta/notice}) 与 ("updates", {node: output})。

        用 updates 而不是 values：values 每个节点都回传全量 state（含上百条正文），
        在 SSE 链路上是纯粹的带宽浪费；updates 只给本节点增量。
        """
        state = initial_state(query, trace_id, session_id=session_id, top_k=top_k, flags=flags)
        async for mode, chunk in self.graph.astream(
            state,
            stream_mode=["custom", "updates"],
            config={"recursion_limit": 30},
        ):
            yield mode, chunk

    async def run(
        self, query: str, *, trace_id: str, top_k: int = 5, flags: dict | None = None
    ) -> dict:
        """非流式调用（调试/评测用）。"""
        state = initial_state(query, trace_id, top_k=top_k, flags=flags)
        return await self.graph.ainvoke(state, config={"recursion_limit": 30})
