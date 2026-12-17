"""向量召回（Qdrant）。

两个工程细节：
1. 用同步 QdrantClient + asyncio.to_thread，而不是 AsyncQdrantClient：
   后者在不同小版本间 API 变动较大（search -> query_points），同步 client 的
   方法面更稳定，且本地 Qdrant 单次查询是毫秒级，线程切换成本可忽略。
2. point id 用 uuid5(doc_id)，保证 upsert 幂等（同一 doc_id 重灌是覆盖而非新增）。
   Qdrant 的 id 只接受 uint64/uuid，业务 id 形如 "d001" 必须映射。
"""

from __future__ import annotations

import asyncio
import logging
import uuid

from qdrant_client import QdrantClient, models

from app.retrieval.base import Doc, Hit, doc_from_payload, make_hit

log = logging.getLogger("rag.agent")

_ID_NAMESPACE = uuid.UUID("6f1c2a9e-3b7d-4f52-9a41-2c8d5e7b1a30")


def point_id(doc_id: str) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, doc_id))


class QdrantRetriever:
    name = "vector"

    def __init__(
        self,
        url: str,
        collection: str,
        dim: int,
        embedding,
        hnsw_ef: int = 64,
        # 3s 而非 10s：向量库挂掉时，降级路径应该在"可感知的慢"之前就触发，
        # 而不是让用户等 10s 才拿到 BM25 单路结果。
        timeout: float = 3.0,
    ) -> None:
        self.collection = collection
        self.dim = dim
        self.embedding = embedding
        self.hnsw_ef = hnsw_ef
        self.local_path: str | None = None
        if url.startswith("local://"):
            # 无容器时的嵌入式模式：local://<path>，local://:memory: 为纯内存。
            # 注意 local 模式带文件锁，seed 脚本与 app 不能同时打开同一个路径。
            self.local_path = url[len("local://") :] or ":memory:"
            # 注意：local 模式必须用关键字 path=（location= 会被当成 URL 去建 HTTP 连接）
            if self.local_path == ":memory:":
                self._client = QdrantClient(location=":memory:")
            else:
                self._client = QdrantClient(path=self.local_path)
            log.info("qdrant_local_mode", extra={"data": {"path": self.local_path}})
        else:
            self._client = QdrantClient(url=url, timeout=timeout)
        self._last_error: str | None = None

    # ------------------------------------------------------------ schema
    def ensure_collection(self, recreate: bool = False) -> None:
        exists = False
        try:
            exists = self._client.collection_exists(self.collection)
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)[:200]
            raise

        if exists and recreate:
            self._client.delete_collection(self.collection)
            exists = False

        if not exists:
            self._client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=self.dim,
                    distance=models.Distance.COSINE,
                    hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
                ),
            )
            log.info("collection_created", extra={"data": {"collection": self.collection}})

    def count(self) -> int:
        try:
            return int(self._client.count(self.collection, exact=True).count)
        except Exception:  # noqa: BLE001
            return 0

    # ------------------------------------------------------------ write
    def upsert(self, docs: list[Doc], vectors: list[list[float]], batch: int = 128) -> int:
        if len(docs) != len(vectors):
            raise ValueError("docs and vectors length mismatch")
        written = 0
        for start in range(0, len(docs), batch):
            chunk = docs[start : start + batch]
            points = [
                models.PointStruct(
                    id=point_id(doc.doc_id),
                    vector=vectors[start + i],
                    payload={
                        "doc_id": doc.doc_id,
                        "title": doc.title,
                        "content": doc.content,
                        "source": doc.source,
                        "updated_at": doc.updated_at,
                    },
                )
                for i, doc in enumerate(chunk)
            ]
            self._client.upsert(self.collection, points=points, wait=True)
            written += len(points)
        return written

    # ------------------------------------------------------------ read
    async def search(self, query: str, top_k: int) -> list[Hit]:
        vector = await self.embedding.embed_query(query)
        return await asyncio.to_thread(self._search_sync, vector, top_k)

    def _search_sync(self, vector: list[float], top_k: int) -> list[Hit]:
        points = self._query_points(vector, top_k)
        hits: list[Hit] = []
        for rank, point in enumerate(points, start=1):
            payload = point.payload or {}
            doc = doc_from_payload(payload, fallback_id=str(point.id))
            # Qdrant cosine 相似度 ∈ [-1,1]，归一到 [0,1] 方便与 BM25 侧对比展示
            score = (float(point.score) + 1.0) / 2.0
            hits.append(make_hit(doc, score, rank, self.name, cosine=float(point.score)))
        return hits

    def _query_points(self, vector: list[float], top_k: int):
        try:
            result = self._client.query_points(
                collection_name=self.collection,
                query=vector,
                limit=top_k,
                with_payload=True,
                search_params=models.SearchParams(hnsw_ef=self.hnsw_ef),
            )
            return list(result.points)
        except AttributeError:  # 旧版 client 没有 query_points
            return list(
                self._client.search(
                    collection_name=self.collection,
                    query_vector=vector,
                    limit=top_k,
                    with_payload=True,
                )
            )

    async def health(self) -> bool:
        try:
            await asyncio.to_thread(self._client.get_collection, self.collection)
            self._last_error = None
            return True
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)[:200]
            return False
