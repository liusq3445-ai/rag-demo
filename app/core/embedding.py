"""Embedding 抽象与三种实现。

- local: sentence-transformers 加载 BAAI/bge-*（推荐，CPU 单条 ~20ms）
- api:   OpenAI 兼容 /embeddings 端点（硅基流动、阿里云百炼等）
- hash:  确定性哈希向量，零依赖，仅用于离线自测。它没有语义能力，
         检索质量不可用，指标上会看到 recall 很差 —— 这是故意的，
         免得把"能跑"误当成"能用"。

local 加载失败时工厂会降级到 hash 并打 WARN，保证服务能起来而不是启动即崩。
"""

from __future__ import annotations

import asyncio
import hashlib
import logging

import numpy as np

from app.config import Settings, get_settings
from app.retrieval.text import tokenize

log = logging.getLogger("rag.agent")

# bge 系列检索侧建议的 query instruction（v1.5 官方用法），doc 侧不加
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class EmbeddingProvider:
    name: str = "base"
    dim: int = 512

    async def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    async def warmup(self) -> None:
        return None


class BGEEmbedding(EmbeddingProvider):
    name = "local"

    def __init__(self, model_name: str, dim: int) -> None:
        self.model_name = model_name
        self.dim = dim
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32).tolist()

    async def embed_query(self, text: str) -> list[float]:
        vectors = await asyncio.to_thread(self._encode, [QUERY_INSTRUCTION + text])
        return vectors[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode, texts)

    async def warmup(self) -> None:
        await self.embed_query("预热")


class ApiEmbedding(EmbeddingProvider):
    name = "api"

    def __init__(self, base_url: str, api_key: str, model: str, dim: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self._client = None

    def _ensure_client(self):
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=30.0,
            )
        return self._client

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        client = self._ensure_client()
        resp = await client.post("/embeddings", json={"model": self.model, "input": texts})
        resp.raise_for_status()
        data = resp.json()["data"]
        ordered = sorted(data, key=lambda d: d.get("index", 0))
        return [item["embedding"] for item in ordered]

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text]))[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), 32):
            out.extend(await self._embed(texts[start : start + 32]))
        return out

    async def warmup(self) -> None:
        if not self.api_key:
            raise RuntimeError("EMBEDDING_API_KEY 未配置")
        await self.embed_query("预热")


class HashEmbedding(EmbeddingProvider):
    """确定性哈希向量：同词同维、L2 归一化。无语义，仅保证链路可跑。"""

    name = "hash"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text) or [text]:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm == 0:
            # 全零向量在 cosine 下无定义，给一个确定性的非零方向
            idx = (
                int.from_bytes(
                    hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest(), "little"
                )
                % self.dim
            )
            vec[idx] = 1.0
            norm = 1.0
        return (vec / norm).tolist()

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_one, text)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(lambda: [self._embed_one(t) for t in texts])


def build_embedding(settings: Settings | None = None) -> EmbeddingProvider:
    s = settings or get_settings()
    provider = (s.embedding_provider or "local").lower()

    if provider == "hash":
        return HashEmbedding(s.embedding_dim)

    if provider == "api":
        return ApiEmbedding(
            s.embedding_api_base, s.embedding_api_key, s.embedding_api_model, s.embedding_dim
        )

    try:
        import sentence_transformers  # noqa: F401
    except Exception:  # noqa: BLE001
        log.warning(
            "embedding_fallback_hash",
            extra={
                "data": {
                    "reason": "sentence-transformers not installed",
                    "hint": 'pip install -e ".[local]"',
                }
            },
        )
        return HashEmbedding(s.embedding_dim)
    return BGEEmbedding(s.embedding_model, s.embedding_dim)


async def get_ready_embedding(settings: Settings | None = None) -> EmbeddingProvider:
    """构建 + 预热；local 模型下载/加载失败则整体降级为 hash。"""
    s = settings or get_settings()
    provider = build_embedding(s)
    try:
        await provider.warmup()
        return provider
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "embedding_warmup_failed_fallback_hash",
            extra={"data": {"provider": provider.name, "err": str(exc)[:300]}},
        )
        return HashEmbedding(s.embedding_dim)
