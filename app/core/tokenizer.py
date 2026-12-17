"""Token 估算与截断。

没有引入 tiktoken：DeepSeek 用自己的 tokenizer，tiktoken(cl100k) 只是近似，
再叠一层依赖收益不大。这里用"中文 1 字 ≈ 1 token、非中文 3.6 字符 ≈ 1 token"的
启发式，误差 < 10%（见 docs/03 §6.3 的偏差红线）。真实 key 模式下成本指标
以 API 返回的 usage 为准，估算只用于预算控制。
"""

from __future__ import annotations

import math
import re

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_NON_CJK_WEIGHT = 1 / 3.6


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    other = max(len(text) - cjk, 0)
    return int(math.ceil(cjk + other * _NON_CJK_WEIGHT))


def truncate_tokens(text: str, max_tokens: int, suffix: str = "…") -> str:
    """按估算权重逐字截断，保证返回值的 estimate_tokens <= max_tokens。"""
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text

    budget = max_tokens - estimate_tokens(suffix)
    acc = 0.0
    cut = 0
    for idx, ch in enumerate(text):
        acc += 1.0 if _CJK.match(ch) else _NON_CJK_WEIGHT
        if acc > budget:
            break
        cut = idx + 1
    if cut <= 0:
        return ""
    out = text[:cut].rstrip()
    candidate = out + suffix
    return candidate if estimate_tokens(candidate) <= max_tokens else out
