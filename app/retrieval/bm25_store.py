"""稀疏召回（BM25，bm25s + jieba）。

为什么不用 Elasticsearch：一个 demo 引入 ES 就要背上 JVM、堆内存、mapping、分词器插件，
成本远超收益。bm25s 是纯 Python 的稀疏倒排实现，万级语料毫秒级返回；接口藏在
Retriever 协议后面，生产替换成 OpenSearch 时业务代码零改动。

索引与语料元数据一起落盘到 data/index/bm25/，启动直接 mmap 读入，不用重建。
"""

from __future__ import annotations

import asyncio
import logging
import pickle
from pathlib import Path

import bm25s

from app.retrieval.base import Doc, Hit, make_hit
from app.retrieval.text import tokenize

log = logging.getLogger("rag.agent")

_DOCS_FILE = "docs.pkl"


class BM25Retriever:
    name = "bm25"

    def __init__(self, index_dir: str | Path, k1: float = 1.5, b: float = 0.75) -> None:
        self.index_dir = Path(index_dir)
        self.k1 = k1
        self.b = b
        self._retriever: bm25s.BM25 | None = None
        self._docs: list[Doc] = []
        self._ready = False

    # ------------------------------------------------------------ build / load
    def build(self, docs: list[Doc], save: bool = True) -> None:
        if not docs:
            raise ValueError("cannot build bm25 index on empty corpus")
        corpus_tokens = [tokenize(doc.content) for doc in docs]
        corpus_tokens = [tokens for tokens in corpus_tokens if tokens]
        if not corpus_tokens:
            raise ValueError("all documents tokenized to empty")

        try:
            retriever = bm25s.BM25(k1=self.k1, b=self.b)
        except TypeError:  # 兼容不同版本的构造函数签名
            retriever = bm25s.BM25()
        retriever.index(corpus_tokens)

        self._retriever = retriever
        self._docs = docs
        self._ready = True

        if save:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            retriever.save(str(self.index_dir))
            (self.index_dir / _DOCS_FILE).write_bytes(pickle.dumps(docs))
            log.info(
                "bm25_index_saved",
                extra={"data": {"docs": len(docs), "dir": str(self.index_dir)}},
            )

    def load(self) -> bool:
        try:
            retriever = bm25s.BM25.load(str(self.index_dir), load_corpus=False)
            docs = pickle.loads((self.index_dir / _DOCS_FILE).read_bytes())
        except Exception as exc:  # noqa: BLE001
            log.warning("bm25_load_failed", extra={"data": {"err": str(exc)[:200]}})
            self._ready = False
            return False
        self._retriever = retriever
        self._docs = list(docs)
        self._ready = True
        return True

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def doc_count(self) -> int:
        return len(self._docs)

    # ------------------------------------------------------------ search
    async def search(self, query: str, top_k: int) -> list[Hit]:
        if not self._ready or self._retriever is None:
            raise RuntimeError("bm25 index not loaded")
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        return await asyncio.to_thread(self._search_sync, query_tokens, top_k)

    def _search_sync(self, query_tokens: list[str], top_k: int) -> list[Hit]:
        k = min(top_k, len(self._docs))
        results, scores = self._retriever.retrieve([query_tokens], k=k, show_progress=False)
        idx_row = results[0]
        score_row = scores[0]
        max_score = float(max(score_row)) if len(score_row) else 0.0

        hits: list[Hit] = []
        for pos, (idx, score) in enumerate(zip(idx_row, score_row), start=1):
            doc_idx = int(idx)
            if doc_idx < 0 or doc_idx >= len(self._docs):
                continue
            raw = float(score)
            if raw <= 0:
                continue
            # BM25 原始分与向量余弦不同量纲，各自归一化后再谈"分数"才有意义；
            # 但 RRF 只用 rank，所以归一化只是给展示和粗排 f_term 留参考。
            normalized = raw / max_score if max_score > 0 else 0.0
            hits.append(make_hit(self._docs[doc_idx], normalized, pos, self.name, bm25_raw=raw))
        return hits

    async def health(self) -> bool:
        return self._ready
