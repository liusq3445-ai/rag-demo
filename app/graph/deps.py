"""依赖容器。

LangGraph 节点签名固定为 (state) -> dict，无法直接传参，
因此能力层对象通过模块级容器注入。set_deps() 在应用启动时调用一次。

单独成文件是为了打断循环导入：nodes -> deps，builder -> nodes，runtime -> builder。
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import AppConfig, Settings
from app.core.embedding import EmbeddingProvider
from app.core.llm import LLMClient
from app.core.reranker import Reranker
from app.retrieval.bm25_store import BM25Retriever
from app.retrieval.vector_store import QdrantRetriever


@dataclass
class Deps:
    settings: Settings
    config: AppConfig
    embedding: EmbeddingProvider
    vector: QdrantRetriever
    bm25: BM25Retriever
    reranker: Reranker
    llm: LLMClient


_deps: Deps | None = None


def set_deps(deps: Deps | None) -> None:
    global _deps
    _deps = deps


def get_deps() -> Deps:
    if _deps is None:
        raise RuntimeError("deps not initialized: call set_deps() during app startup")
    return _deps
