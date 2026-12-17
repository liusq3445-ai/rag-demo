"""请求/响应模型。

flags 允许按请求覆盖链路开关（演示用）：
- enable_rewrite: 是否走查询改写（多一次 LLM 调用，TTFT 与 token 都会涨）
- enable_rerank:  是否走重排（关掉可直接对比答案质量与延迟）
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

_ALLOWED_FLAGS = {"enable_rewrite", "enable_rerank"}


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000, description="用户问题")
    session_id: str = Field(default="-", max_length=64)
    top_k: int = Field(default=5, ge=1, le=10, description="进入 prompt 的文档条数")
    flags: dict = Field(default_factory=dict)

    @field_validator("flags")
    @classmethod
    def _check_flags(cls, value: dict) -> dict:
        illegal = set(value) - _ALLOWED_FLAGS
        if illegal:
            raise ValueError(f"unsupported flags: {sorted(illegal)}")
        return {k: bool(v) for k, v in value.items()}


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)


class DocBrief(BaseModel):
    doc_id: str
    title: str = ""
    score: float = 0.0
    content: str = ""


class RetrieveResponse(BaseModel):
    trace_id: str
    query: str
    funnel: dict[str, int]
    vector: list[DocBrief]
    bm25: list[DocBrief]
    fused: list[DocBrief]
    coarse: list[DocBrief]
    rerank: list[DocBrief]
    degraded: list[str]
