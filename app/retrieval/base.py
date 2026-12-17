"""检索层的公共数据模型与协议。

Hit 是贯穿全链路的最小单元：向量召回、BM25、RRF、粗排、重排都用它，
因此 `rank` 语义必须统一（从 1 开始，RRF 的 1/(k+rank) 依赖这一点）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, TypedDict, runtime_checkable


@dataclass(slots=True)
class Doc:
    doc_id: str
    content: str
    title: str = ""
    source: str = ""
    updated_at: str = ""
    metadata: dict = field(default_factory=dict)


class Hit(TypedDict, total=False):
    doc_id: str
    content: str
    title: str
    source: str
    score: float
    rank: int
    metadata: dict


@runtime_checkable
class Retriever(Protocol):
    name: str

    async def search(self, query: str, top_k: int) -> list[Hit]: ...

    async def health(self) -> bool: ...


def make_hit(doc: Doc, score: float, rank: int, source: str, **extra) -> Hit:
    metadata = dict(doc.metadata or {})
    metadata.setdefault("source", doc.source)
    metadata.setdefault("title", doc.title)
    if extra:
        metadata.update(extra)
    return Hit(
        doc_id=doc.doc_id,
        content=doc.content,
        title=doc.title,
        source=source,
        score=float(score),
        rank=int(rank),
        metadata=metadata,
    )


def doc_from_payload(payload: dict, fallback_id: str = "") -> Doc:
    return Doc(
        doc_id=str(payload.get("doc_id") or fallback_id),
        content=str(payload.get("content") or ""),
        title=str(payload.get("title") or ""),
        source=str(payload.get("source") or ""),
        updated_at=str(payload.get("updated_at") or ""),
        metadata={"title": payload.get("title") or "", "source": payload.get("source") or ""},
    )
