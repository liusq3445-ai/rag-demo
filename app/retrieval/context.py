"""上下文构建：去重 -> 逐条截断 -> 总预算控制 -> 编号 -> 拼 prompt。

顺序很讲究：先按重排得分保持原序（不要按长度或日期重排，会破坏相关性），
再做相似去重（同一段落的相邻切片会导致重复引用），最后才截断。
"""

from __future__ import annotations

import re

from app.core.tokenizer import estimate_tokens, truncate_tokens
from app.retrieval.base import Hit

SYSTEM_PROMPT = (
    "你是知识库问答助手。仅依据下列参考资料回答，不要编造。\n"
    "若资料不足以回答，直接说明「资料未覆盖」，并指出缺失的信息点。\n"
    "引用时在句末标注 [编号]，多个来源写作 [1][2]。\n"
    "回答用中文，先给结论，再给必要的解释。"
)

FALLBACK_ANSWER = (
    "知识库中未检索到与你问题相关的内容。可以换个说法，或补充更具体的术语/型号后再试。"
)


def _shingles(text: str, n: int = 3) -> set[str]:
    compact = re.sub(r"\s+", "", text)
    if len(compact) <= n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def build_context(
    hits: list[Hit],
    query: str,
    max_docs: int = 5,
    doc_max_tokens: int = 512,
    total_max_tokens: int = 2400,
    dedup_threshold: float = 0.9,
) -> tuple[str, list[dict], int]:
    """返回 (context_text, messages, context_tokens)。无有效文档时返回 ("", [], 0)。"""
    selected: list[tuple[Hit, str]] = []
    shingle_sets: list[set[str]] = []
    used = 0

    for hit in hits:
        if len(selected) >= max_docs:
            break
        content = (hit.get("content") or "").strip()
        if not content:
            continue

        shingles = _shingles(content)
        if any(_jaccard(shingles, prev) > dedup_threshold for prev in shingle_sets):
            continue

        chunk = truncate_tokens(content, doc_max_tokens)
        cost = estimate_tokens(chunk)
        if used + cost > total_max_tokens:
            remaining = total_max_tokens - used
            if remaining < 60:  # 剩余预算不够形成一段有效内容，直接停
                break
            chunk = truncate_tokens(chunk, remaining)
            cost = estimate_tokens(chunk)

        selected.append((hit, chunk))
        shingle_sets.append(shingles)
        used += cost

    if not selected:
        return "", [], 0

    blocks = []
    for idx, (hit, chunk) in enumerate(selected, start=1):
        title = (hit.get("title") or "").strip()
        head = f"[{idx}] {title}\n" if title else f"[{idx}] "
        blocks.append(f"{head}{chunk}")
    context_text = "\n\n".join(blocks)

    user_content = f"【参考资料】\n{context_text}\n\n【问题】\n{query}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    return context_text, messages, estimate_tokens(user_content)
