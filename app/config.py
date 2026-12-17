"""双层配置：.env（部署环境） + config.yaml（业务调参）。

设计意图：
- Settings  只放"换了机器就要改"的东西（key / url / provider / 路径）。
- AppConfig 只放"调参"的东西（top_k / 权重 / 阈值 / 超时），可随请求演示不同效果。
- 两者都是进程级单例，通过 get_settings() / get_config() 取用。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-flash"

    # 向量库
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = ""  # 空 => 按 provider+dim 推导

    # Embedding
    embedding_provider: str = "local"  # local | api | hash
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dim: int = 512
    embedding_api_base: str = ""
    embedding_api_key: str = ""
    embedding_api_model: str = ""

    # Reranker
    reranker_provider: str = "local"  # local | none
    reranker_model: str = "BAAI/bge-reranker-base"

    # 数据
    corpus_path: str = "data/corpus.jsonl"
    bm25_index_dir: str = "data/index/bm25"

    # 运行
    log_level: str = "INFO"
    debug: bool = False

    @property
    def llm_mode(self) -> str:
        return "deepseek" if self.deepseek_api_key.strip() else "mock"

    def resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else ROOT / path


class RetrievalCfg(BaseModel):
    vector_top_k: int = 50
    bm25_top_k: int = 50
    rrf_k: int = 60
    rrf_weights: dict[str, float] = Field(default_factory=lambda: {"vector": 1.0, "bm25": 1.0})
    fused_top_n: int = 50
    coarse_top_n: int = 20
    rerank_top_n: int = 5


class RerankCfg(BaseModel):
    batch_size: int = 16
    min_score: float = 0.15
    timeout_ms: int = 800
    doc_max_chars: int = 512


class ContextCfg(BaseModel):
    max_docs: int = 5
    doc_max_tokens: int = 512
    total_max_tokens: int = 2400


class LLMCfg(BaseModel):
    # deepseek-flash 默认开启思考模式（effort=high）。RAG 问答不需要，且会让
    # 首 token 延迟与输出 token 双双变大，因此默认关掉；开启后 temperature 等参数会被忽略。
    thinking: bool = False
    reasoning_effort: str = "low"
    temperature: float = 0.3
    max_tokens: int = 800
    top_p: float = 0.9
    timeout_s: float = 120.0
    first_token_timeout_s: float = 15.0
    # 长连接空闲回收阈值。实测：复用一条已被对端关闭的连接时，首包会卡 8~11s
    # （等 TCP 重传/复位），把 TTFT 从 1s 拉到 12s。设得短于对端空闲回收时间即可规避。
    keepalive_expiry_s: float = 300.0
    # 后台保活间隔：用 GET /models（不计 token）定期续命，让冷 TLS 握手发生在后台，
    # 而不是砸在用户请求上。实测本机环境新建连接的 TLS 握手可达 11s。
    keepalive_ping_s: float = 20.0
    max_retries: int = 3
    circuit_fail_threshold: int = 5
    circuit_open_s: float = 30.0


class GraphCfg(BaseModel):
    enable_rewrite_default: bool = False


class AppConfig(BaseModel):
    retrieval: RetrievalCfg = Field(default_factory=RetrievalCfg)
    coarse_weights: dict[str, float] = Field(
        default_factory=lambda: {"rrf": 0.55, "cover": 0.15, "term": 0.20, "len": 0.10}
    )
    coarse_optimal_len: int = 220
    rerank: RerankCfg = Field(default_factory=RerankCfg)
    context: ContextCfg = Field(default_factory=ContextCfg)
    llm: LLMCfg = Field(default_factory=LLMCfg)
    graph: GraphCfg = Field(default_factory=GraphCfg)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    path = Path(os.getenv("CONFIG_PATH", str(ROOT / "config.yaml")))
    raw: dict = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig(**raw)


def collection_name(provider: str | None = None, dim: int | None = None) -> str:
    """集合名带 provider + dim 后缀：换模型只新建，不污染旧索引。

    传入实际生效的 provider（可能已降级为 hash）而不是配置值，
    否则"配置 local 但实际用 hash 向量"会写进同一个集合。
    """
    s = get_settings()
    if s.qdrant_collection:
        return s.qdrant_collection
    return f"rag_docs_{provider or s.embedding_provider}_{dim or s.embedding_dim}"


def reset_config_cache() -> None:
    """仅供测试：改环境变量后重新读取。"""
    get_settings.cache_clear()
    get_config.cache_clear()
