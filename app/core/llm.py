"""LLM 客户端：DeepSeek 流式 + 首 token 超时 + 重试 + 熔断 + Mock。

三个关键工程点：
1. `stream_options={"include_usage": True}` 必须传。不传的话流式响应里
   **没有 usage 字段**，token 只能估算，成本监控就是假的。
2. 首 token 单独设超时（15s），而不是整个请求一个 120s —— 否则模型侧排队时
   用户要干等两分钟才知道失败。
3. 一旦已经开始产出 delta 就不再重试，避免客户端收到重复内容。
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from collections.abc import AsyncIterator
from typing import Protocol

from app.config import LLMCfg, Settings, get_config, get_settings
from app.core.tokenizer import estimate_tokens
from app.observability import metrics as M

log = logging.getLogger("rag.agent")


class CircuitOpenError(RuntimeError):
    """熔断打开，快速失败，不占用重试预算。"""


class LLMTimeoutError(RuntimeError):
    """首 token 超时。"""


def classify_error(exc: BaseException) -> str:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        if status in (401, 403):
            return str(status)
        if status == 429:
            return "429"
        if status >= 500:
            return "5xx"
    name = type(exc).__name__.lower()
    if "timeout" in name:
        return "timeout"
    if "connection" in name:
        return "network"
    return "unknown"


class CircuitBreaker:
    def __init__(self, threshold: int = 5, open_s: float = 30.0) -> None:
        self.threshold = threshold
        self.open_s = open_s
        self.failures = 0
        self.opened_at = 0.0

    def allow(self) -> bool:
        if not self.opened_at:
            return True
        if time.monotonic() - self.opened_at >= self.open_s:
            self.opened_at = 0.0
            self.failures = 0
            M.CIRCUIT_STATE.labels(target="llm").set(0)
            return True
        return False

    def record_success(self) -> None:
        self.failures = 0
        if self.opened_at:
            self.opened_at = 0.0
            M.CIRCUIT_STATE.labels(target="llm").set(0)

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold and not self.opened_at:
            self.opened_at = time.monotonic()
            M.CIRCUIT_STATE.labels(target="llm").set(1)
            log.warning(
                "circuit_open", extra={"data": {"failures": self.failures, "open_s": self.open_s}}
            )


class LLMClient(Protocol):
    model: str
    mode: str

    def stream(self, messages: list[dict]) -> AsyncIterator[tuple[str, dict | None]]: ...


class DeepSeekClient:
    mode = "deepseek"

    def __init__(self, settings: Settings | None = None, cfg: LLMCfg | None = None) -> None:
        self.settings = settings or get_settings()
        self.cfg = cfg or get_config().llm
        self.model = self.settings.deepseek_model
        self.breaker = CircuitBreaker(self.cfg.circuit_fail_threshold, self.cfg.circuit_open_s)
        self._client = None

    def _ensure_client(self):
        if self._client is None:
            import httpx
            from openai import AsyncOpenAI

            # 连接池必须自己管：默认的无限期 keep-alive 会复用一条已被 DeepSeek
            # 侧回收的长连接，此时请求会一直等到 TCP 重传超时才失败重连。
            # 实测间隔 35s / 70s 后的首个请求分别卡 11456ms / 8337ms，
            # 而正常请求只要 300~600ms —— 一次卡顿就能把 TTFT p95 从 1s 干到 12s。
            # 解法：keepalive_expiry 短于对端空闲回收时间，到期由客户端主动弃用。
            self._client = AsyncOpenAI(
                api_key=self.settings.deepseek_api_key,
                base_url=self.settings.deepseek_base_url,
                timeout=self.cfg.timeout_s,
                max_retries=0,  # 重试策略自己控制，避免双层重试放大风暴
                http_client=httpx.AsyncClient(
                    timeout=httpx.Timeout(self.cfg.timeout_s, connect=10.0),
                    limits=httpx.Limits(
                        max_connections=16,
                        max_keepalive_connections=8,
                        keepalive_expiry=self.cfg.keepalive_expiry_s,
                    ),
                ),
            )
        return self._client

    # ------------------------------------------------------------ public
    async def stream(self, messages: list[dict]) -> AsyncIterator[tuple[str, dict | None]]:
        if not self.breaker.allow():
            raise CircuitOpenError("llm circuit open")

        produced = False
        attempt = 0
        while True:
            try:
                async for delta, usage in self._stream_once(messages):
                    if delta:
                        produced = True
                    if usage is not None:
                        self.breaker.record_success()
                    yield delta, usage
                self.breaker.record_success()
                return
            except CircuitOpenError:
                raise
            except Exception as exc:  # noqa: BLE001
                code = classify_error(exc)
                M.LLM_ERRORS.labels(code=code).inc()
                self.breaker.record_failure()
                # 已产出内容 / 鉴权错误 / 重试耗尽 -> 直接抛，由节点决定降级文案
                if produced or code in ("401", "403") or attempt >= self.cfg.max_retries:
                    log.error(
                        "llm_failed",
                        extra={"data": {"code": code, "attempt": attempt, "err": str(exc)[:300]}},
                    )
                    raise
                attempt += 1
                M.LLM_RETRY.labels(code=code).inc()
                backoff = min(0.5 * (2 ** (attempt - 1)), 4.0) + random.random() * 0.2
                log.warning(
                    "llm_retry",
                    extra={
                        "data": {"code": code, "attempt": attempt, "sleep_s": round(backoff, 2)}
                    },
                )
                await asyncio.sleep(backoff)

    async def ping(self) -> float:
        """用 GET /models 做一次零 token 的心跳，返回往返毫秒。

        存在的理由：本机环境新建 TCP 连接的 TLS 握手实测可达 11s（会话恢复后只要 20~70ms）。
        连接池空闲回收后，下一条用户请求会自己撞上这笔冷握手，TTFT 直接从 1s 变 12s。
        定时 ping 把这份代价挪到后台，并且让连接池始终保有一条热连接。
        """
        if not self.settings.deepseek_api_key:
            return 0.0
        client = self._ensure_client()
        t0 = time.perf_counter()
        try:
            await client.models.list()
        except Exception as exc:  # noqa: BLE001
            log.warning("llm_ping_failed", extra={"data": {"err": str(exc)[:200]}})
            return -1.0
        ms = (time.perf_counter() - t0) * 1000
        M.LLM_PING.labels(model=self.model).observe(ms / 1000)
        if ms > 2000:
            log.warning("llm_ping_slow", extra={"data": {"ms": round(ms, 1)}})
        return ms

    # ------------------------------------------------------------ single attempt
    async def _stream_once(self, messages: list[dict]) -> AsyncIterator[tuple[str, dict | None]]:
        client = self._ensure_client()
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},  # 不传就没有 usage，成本监控会变成估算
            "max_tokens": self.cfg.max_tokens,
        }
        if self.cfg.thinking:
            # 思考模式：temperature / top_p / penalties 一律不生效，传了也是被忽略
            kwargs["reasoning_effort"] = self.cfg.reasoning_effort
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
        else:
            kwargs["temperature"] = self.cfg.temperature
            kwargs["top_p"] = self.cfg.top_p
            # deepseek-flash 默认开思考，必须显式关掉，否则首 token 要等思维链
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        t_sent = time.perf_counter()
        stream = await client.chat.completions.create(**kwargs)
        headers_ms = (time.perf_counter() - t_sent) * 1000
        M.LLM_HEADERS.labels(model=self.model).observe(headers_ms / 1000)

        iterator = stream.__aiter__()
        usage: dict | None = None
        reasoning_chars = 0
        first = True
        while True:
            try:
                if first:
                    chunk = await asyncio.wait_for(
                        iterator.__anext__(), timeout=self.cfg.first_token_timeout_s
                    )
                    first = False
                else:
                    chunk = await iterator.__anext__()
            except StopAsyncIteration:
                break
            except TimeoutError as exc:
                raise LLMTimeoutError(
                    f"first token timeout after {self.cfg.first_token_timeout_s}s"
                ) from exc

            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage = {
                    "prompt_tokens": int(getattr(chunk_usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(chunk_usage, "completion_tokens", 0) or 0),
                    "estimated": False,
                }

            choices = getattr(chunk, "choices", None) or []
            if choices:
                delta = choices[0].delta
                # 思考模式下思维链走 reasoning_content，不能混进回答正文；
                # 只计数，用于解释"为什么首 token 慢、输出 token 多"。
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    reasoning_chars += len(reasoning)
                text = getattr(delta, "content", None)
                if text:
                    yield text, None

        if usage is None:
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "estimated": True}
        usage["headers_ms"] = round(headers_ms, 1)
        if headers_ms > 2000:
            # 偶发长尾：建连/排队阶段就吃掉数秒，会直接把 TTFT 顶穿
            log.warning(
                "llm_slow_headers",
                extra={"data": {"model": self.model, "headers_ms": round(headers_ms, 1)}},
            )
        if reasoning_chars:
            usage["reasoning_chars"] = reasoning_chars
        M.LLM_TOKENS.labels(model=self.model, kind="prompt").inc(usage["prompt_tokens"])
        M.LLM_TOKENS.labels(model=self.model, kind="completion").inc(usage["completion_tokens"])
        yield "", usage


_REF_BLOCK = re.compile(r"\[(\d+)\]\s*(.+?)(?=\n\[\d+\]|\n\n【问题】|$)", re.DOTALL)


class MockLLM:
    """无 key 时的替代实现：从检索片段做抽取式拼接，逐字流式输出。

    它不是为了"以假乱真"，而是为了让 SSE 时序、TTFT、token 归因、降级路径
    在没有网络和额度的情况下依然可验证。指标里 model="mock"、estimated="true"，
    一眼能看出这是 mock 数据。
    """

    mode = "mock"

    def __init__(self, cfg: LLMCfg | None = None) -> None:
        self.cfg = cfg or get_config().llm
        self.model = "mock"

    def stream(self, messages: list[dict]) -> AsyncIterator[tuple[str, dict | None]]:
        return self._stream(messages)

    async def _stream(self, messages: list[dict]) -> AsyncIterator[tuple[str, dict | None]]:
        answer = self._compose(messages)
        prompt_tokens = estimate_tokens("".join(str(m.get("content", "")) for m in messages))

        for start in range(0, len(answer), 2):
            await asyncio.sleep(0.012)
            yield answer[start : start + 2], None

        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": estimate_tokens(answer),
            "estimated": True,
        }
        M.LLM_TOKENS.labels(model=self.model, kind="prompt").inc(usage["prompt_tokens"])
        M.LLM_TOKENS.labels(model=self.model, kind="completion").inc(usage["completion_tokens"])
        yield "", usage

    @staticmethod
    def _compose(messages: list[dict]) -> str:
        user = next((m for m in messages if m.get("role") == "user"), None)
        content = str(user.get("content", "")) if user else ""

        # 查询改写节点：mock 无法真的改写，原样回声，避免把说明文字当成 query 污染检索
        if "【原始问题】" in content:
            original = content.split("【原始问题】", 1)[1].strip()
            return original.splitlines()[0] if original else "查询改写"

        items = _REF_BLOCK.findall(content)

        if not items:
            return (
                "当前处于 mock 模式：未配置 DEEPSEEK_API_KEY，因此无法调用真实模型。"
                "请在后端 .env 中填入 key 后重启，即可得到模型回答。"
            )

        lines = ["根据检索到的资料：", ""]
        for num, text in items[:2]:
            snippet = re.sub(r"\s+", " ", text).strip()
            if len(snippet) > 90:
                snippet = snippet[:90] + "…"
            lines.append(f"- {snippet} [{num}]")
        lines.append("")
        lines.append(
            "（以上为 mock 模式的抽取式拼接，用于验证检索链路与埋点；"
            "配置 DEEPSEEK_API_KEY 后由真实模型生成回答。）"
        )
        return "\n".join(lines)


def build_llm(settings: Settings | None = None, cfg: LLMCfg | None = None) -> LLMClient:
    s = settings or get_settings()
    c = cfg or get_config().llm
    if s.deepseek_api_key.strip():
        return DeepSeekClient(s, c)
    log.warning("llm_mode_mock", extra={"data": {"reason": "DEEPSEEK_API_KEY empty"}})
    return MockLLM(c)
