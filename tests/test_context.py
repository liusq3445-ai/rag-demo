from __future__ import annotations

from app.core.tokenizer import estimate_tokens, truncate_tokens
from app.retrieval.base import Hit
from app.retrieval.context import build_context


def hit(doc_id: str, content: str, score: float = 1.0, rank: int = 1) -> Hit:
    return Hit(
        doc_id=doc_id,
        content=content,
        title=f"T-{doc_id}",
        source="rerank",
        score=score,
        rank=rank,
        metadata={},
    )


def test_estimate_tokens_monotonic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("中文") <= estimate_tokens("中文中文")
    assert estimate_tokens("x" * 100) < estimate_tokens("中" * 100)


def test_truncate_respects_budget():
    text = "中" * 1000
    out = truncate_tokens(text, 100)
    assert estimate_tokens(out) <= 100
    assert out.endswith("…")


def test_truncate_noop_when_within_budget():
    assert truncate_tokens("短文本", 100) == "短文本"


def test_empty_hits_returns_empty_messages():
    ctx, messages, tokens = build_context([], "问题")
    assert ctx == ""
    assert messages == []
    assert tokens == 0


def test_context_has_numbering_and_system_prompt():
    hits = [hit("a", "第一段内容"), hit("b", "第二段内容")]
    text, messages, tokens = build_context(hits, "问题")
    assert "[1]" in text and "[2]" in text
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "【参考资料】" in messages[1]["content"]
    assert "【问题】" in messages[1]["content"]
    assert tokens > 0


def test_dedup_near_duplicate_slices():
    base = "同一段落的相邻切片内容完全一致，会导致重复引用。"
    hits = [hit("a", base), hit("b", base), hit("c", "完全不同的另一段内容。")]
    text, _, _ = build_context(hits, "问题")
    assert text.count("[1]") == 1
    assert "[2]" in text  # 去重后第二条是 c
    assert text.count("同一段落") == 1


def test_doc_token_truncation():
    hits = [hit("long", "中" * 2000)]
    text, _, _ = build_context(hits, "问题", max_docs=1, doc_max_tokens=100, total_max_tokens=5000)
    body = text.split("\n", 1)[1]
    assert estimate_tokens(body) <= 100


def test_total_budget_stops_adding_docs():
    hits = [hit(f"d{i}", "中" * 150) for i in range(10)]
    text, _, _ = build_context(hits, "问题", max_docs=10, doc_max_tokens=200, total_max_tokens=300)
    # 总预算 300 token，每条约 150，最多容纳两条
    assert text.count("[") <= 2 + 1
    assert estimate_tokens(text) <= 320


def test_max_docs_respected():
    hits = [hit(f"d{i}", f"第{i}段不重复的内容" + "补充" * i) for i in range(8)]
    text, _, _ = build_context(hits, "问题", max_docs=3, total_max_tokens=100000)
    assert "[4]" not in text
