"""中文分词与停用词，BM25 与粗排共用。

用 jieba 的 cut_for_search：搜索模式会把长词再切一刀（"向量检索" -> 向量/检索/向量检索），
召回率比精确模式高，适合短 query。
"""

from __future__ import annotations

import logging
import re

import jieba

jieba.setLogLevel(logging.WARNING)

_STOPWORDS = set(
    [
        "的",
        "了",
        "是",
        "在",
        "和",
        "与",
        "或",
        "及",
        "对",
        "为",
        "把",
        "被",
        "而",
        "之",
        "其",
        "这",
        "那",
        "个",
        "我",
        "你",
        "他",
        "她",
        "它",
        "们",
        "有",
        "无",
        "就",
        "也",
        "都",
        "还",
        "又吗",
        "呢",
        "吧",
        "啊",
        "呀",
        "哦",
        "嗯",
        "么",
        "什",
        "怎",
        "请",
        "帮",
        "想",
        "要",
        "会",
        "能",
        "可以",
        "一个",
        "一些",
        "上面",
        "下面",
        "因为",
        "所以",
        "但是如果",
        "然后",
        "这个",
        "那个",
        "这些",
        "那些",
        "我们",
        "你们",
        "他们",
        "如何",
        "什么",
        "怎么",
        "为什么",
        "哪些",
    ]
)

_LATIN = re.compile(r"[a-zA-Z][a-zA-Z0-9_\-+.]*")
_PUNCT = re.compile(r"^[\W_]+$", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """返回分词列表（保留重复，BMI25 需要词频；粗排侧自行去重）。"""
    if not text:
        return []
    tokens: list[str] = []
    for raw in jieba.cut_for_search(text):
        tok = raw.strip().lower()
        if not tok or tok in _STOPWORDS or _PUNCT.match(tok):
            continue
        tokens.append(tok)
    # jieba 会把 "bge-m3" / "top_k" 切碎，补一份完整拉丁 token
    for word in _LATIN.findall(text):
        low = word.lower()
        if len(low) > 1 and low not in _STOPWORDS:
            tokens.append(low)
    return tokens
