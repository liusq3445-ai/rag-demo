"""语料加载：JSONL，一行一条 doc。

seed_index.py 与启动时自动重建索引共用这一份逻辑，避免两处格式校验分叉。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from app.retrieval.base import Doc

log = logging.getLogger("rag.agent")

_REQUIRED = ("doc_id", "content")


def load_corpus(path: str | Path) -> list[Doc]:
    file = Path(path)
    if not file.exists():
        log.warning("corpus_missing", extra={"data": {"path": str(file)}})
        return []

    docs: list[Doc] = []
    seen: set[str] = set()
    with file.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning(
                    "corpus_bad_json",
                    extra={"data": {"line": lineno, "err": str(exc)[:120]}},
                )
                continue

            missing = [k for k in _REQUIRED if not raw.get(k)]
            if missing:
                log.warning(
                    "corpus_missing_field",
                    extra={"data": {"line": lineno, "missing": missing}},
                )
                continue

            doc_id = str(raw["doc_id"])
            if doc_id in seen:
                log.warning(
                    "corpus_duplicate_id", extra={"data": {"doc_id": doc_id, "line": lineno}}
                )
                continue
            seen.add(doc_id)

            docs.append(
                Doc(
                    doc_id=doc_id,
                    content=str(raw["content"]).strip(),
                    title=str(raw.get("title") or "").strip(),
                    source=str(raw.get("source") or "internal"),
                    updated_at=str(raw.get("updated_at") or ""),
                    metadata={
                        "title": str(raw.get("title") or ""),
                        "source": str(raw.get("source") or "internal"),
                    },
                )
            )

    log.info("corpus_loaded", extra={"data": {"docs": len(docs), "path": str(file)}})
    return docs
