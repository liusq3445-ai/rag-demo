"""FastAPI 装配。

启动策略是"尽力初始化"而不是"失败即崩"：
- embedding 模型加载失败 -> 降级 hash，服务仍可起
- Qdrant 连不上 -> 启动 warn，/readyz 返回 503，请求走降级（BM25 单路）
- BM25 索引缺失 -> 尝试用内置语料重建，失败则空检索
这样任何单点环境问题都不会让容器反复重启，符合"依赖故障不拖垮主流程"的原则。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api import chat as chat_api
from app.api import ops as ops_api
from app.config import collection_name, get_config, get_settings
from app.core.embedding import get_ready_embedding
from app.core.llm import build_llm
from app.core.reranker import get_ready_reranker
from app.corpus import load_corpus
from app.graph.builder import NODE_FUNCS
from app.graph.deps import Deps, set_deps
from app.graph.runtime import AgentRuntime
from app.observability import metrics as M
from app.observability.logging import setup_logging
from app.retrieval.bm25_store import BM25Retriever
from app.retrieval.text import tokenize
from app.retrieval.vector_store import QdrantRetriever

log = logging.getLogger("rag.agent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    config = get_config()
    setup_logging(settings.log_level)
    M.pre_init()

    embedding = await get_ready_embedding(settings)
    reranker = await get_ready_reranker(settings)
    llm = build_llm(settings, config.llm)
    collection = collection_name(embedding.name, embedding.dim)

    vector = QdrantRetriever(settings.qdrant_url, collection, embedding.dim, embedding)
    bm25 = BM25Retriever(settings.resolve(settings.bm25_index_dir))

    if not bm25.load():
        docs = load_corpus(settings.resolve(settings.corpus_path))
        if docs:
            try:
                bm25.build(docs)
                log.info("bm25_index_rebuilt", extra={"data": {"docs": len(docs)}})
            except Exception as exc:  # noqa: BLE001
                log.error("bm25_build_failed", extra={"data": {"err": str(exc)[:300]}})
        else:
            log.warning("bm25_index_empty", extra={"data": {"corpus": settings.corpus_path}})

    try:
        await asyncio.to_thread(vector.ensure_collection)
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "qdrant_unavailable_at_startup",
            extra={"data": {"url": settings.qdrant_url, "err": str(exc)[:200]}},
        )

    M.INDEX_DOCS.labels(collection=collection).set(bm25.doc_count)
    M.CIRCUIT_STATE.labels(target="llm").set(0)

    # 预热 jieba 词典：首次分词要加载词典，实测 ~500ms。
    # 不预热的话这笔开销会全部记在第一个请求的 bm25_recall 上，把 p95 打歪。
    await asyncio.to_thread(tokenize, "预热分词器")

    deps = Deps(
        settings=settings,
        config=config,
        embedding=embedding,
        vector=vector,
        bm25=bm25,
        reranker=reranker,
        llm=llm,
    )
    app.state.runtime = AgentRuntime(deps)

    missing = [name for name, fn in NODE_FUNCS.items() if not hasattr(fn, "__wrapped__")]
    if missing:
        log.warning("missing_instrumentation", extra={"data": {"nodes": missing}})

    log.info(
        "app_ready",
        extra={
            "data": {
                "embedding": embedding.name,
                "reranker": reranker.name,
                "llm_mode": settings.llm_mode,
                "collection": collection,
                "bm25_docs": bm25.doc_count,
                "nodes": len(NODE_FUNCS),
            }
        },
    )

    # 后台保活：让冷 TLS 握手、连接池回收这类"不可控长尾"发生在后台。
    keepalive = asyncio.create_task(_keepalive_loop(llm, config.llm.keepalive_ping_s))

    try:
        yield
    finally:
        keepalive.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await keepalive
        set_deps(None)
        log.info("app_shutdown")


async def _keepalive_loop(llm, interval_s: float) -> None:
    """定时 ping 模型 API，保持连接池与 TLS 会话热态。"""
    if interval_s <= 0 or not hasattr(llm, "ping"):
        return
    log.info("keepalive_started", extra={"data": {"interval_s": interval_s}})
    while True:
        try:
            await llm.ping()
        except Exception as exc:  # noqa: BLE001
            log.warning("keepalive_iter_failed", extra={"data": {"err": str(exc)[:200]}})
        await asyncio.sleep(interval_s)


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Agent Demo",
        version="1.0.0",
        description="双路召回 + RRF + 粗排 + 重排 + 流式生成，全节点 Prometheus 埋点",
        lifespan=lifespan,
    )
    app.include_router(chat_api.router, prefix="/api/v1", tags=["chat"])
    app.include_router(ops_api.router)

    # 自带单页控制台：直接驱动 SSE，并解析 /metrics 做页面内可观测
    static_dir = Path(__file__).parent / "static"
    if static_dir.is_dir():
        app.mount("/ui", StaticFiles(directory=static_dir, html=True), name="ui")

    @app.get("/", tags=["ops"])
    async def root() -> dict:
        return {
            "name": "rag-agent-demo",
            "ui": "/ui",
            "docs": "/docs",
            "chat": "POST /api/v1/chat",
            "debug": "POST /api/v1/debug/retrieve",
            "metrics": "/metrics",
        }

    return app


app = create_app()
