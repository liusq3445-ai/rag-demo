"""建索引脚本：向量集合 + BM25 倒排，幂等可重复执行。

用法：
    python scripts/seed_index.py            # upsert（同 doc_id 覆盖）
    python scripts/seed_index.py --rebuild  # 删集合重建（换 embedding 模型后用）
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import collection_name, get_settings  # noqa: E402
from app.core.embedding import get_ready_embedding  # noqa: E402
from app.corpus import load_corpus  # noqa: E402
from app.observability.logging import setup_logging  # noqa: E402
from app.retrieval.bm25_store import BM25Retriever  # noqa: E402
from app.retrieval.text import tokenize  # noqa: E402
from app.retrieval.vector_store import QdrantRetriever  # noqa: E402


async def run(rebuild: bool) -> int:
    settings = get_settings()
    setup_logging(settings.log_level)
    started = time.perf_counter()

    corpus_path = settings.resolve(settings.corpus_path)
    docs = load_corpus(corpus_path)
    if not docs:
        print(f"[seed] 语料为空：{corpus_path}")
        return 1

    embedding = await get_ready_embedding(settings)
    collection = collection_name(embedding.name, embedding.dim)
    vector = QdrantRetriever(settings.qdrant_url, collection, embedding.dim, embedding)

    try:
        vector.ensure_collection(recreate=rebuild)
    except Exception as exc:  # noqa: BLE001
        print(f"[seed] 无法连接 Qdrant（{settings.qdrant_url}）：{str(exc)[:200]}")
        print("       先启动：docker compose -f deploy/docker-compose.yml up -d qdrant")
        return 2

    print(f"[seed] embedding={embedding.name} dim={embedding.dim} collection={collection}")
    print(f"[seed] 编码 {len(docs)} 条文档…")
    vectors = await embedding.embed_documents([f"{d.title}\n{d.content}" for d in docs])

    written = await asyncio.to_thread(vector.upsert, docs, vectors)
    total = await asyncio.to_thread(vector.count)

    bm25 = BM25Retriever(settings.resolve(settings.bm25_index_dir))
    bm25.build(docs)

    token_count = sum(len(tokenize(d.content)) for d in docs)
    elapsed = time.perf_counter() - started
    print(
        f"[seed] indexed={written} collection_total={total} "
        f"vector_dim={embedding.dim} bm25_docs={bm25.doc_count} "
        f"bm25_tokens={token_count} elapsed={elapsed:.1f}s"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="为 RAG demo 建立向量与 BM25 索引")
    parser.add_argument("--rebuild", action="store_true", help="删除集合并重建")
    args = parser.parse_args()
    return asyncio.run(run(args.rebuild))


if __name__ == "__main__":
    raise SystemExit(main())
