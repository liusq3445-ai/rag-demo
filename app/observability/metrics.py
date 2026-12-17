"""指标定义：所有 Prometheus 指标集中在这里，业务代码不直接碰。

三条硬规则（详见 docs/03-可观测性设计.md）：
1. label 只能是枚举值，禁止 trace_id / query / doc_id 这类高基数字段；
2. Histogram 分桶必须自定义，默认桶对 TTFT 精度不够；
3. 指标名遵循 rag_agent_<subsystem>_<name>_<unit>。
"""

from __future__ import annotations

import os
import threading

from prometheus_client import (
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
)

# ---------------------------------------------------------------- 枚举白名单

NODE_NAMES: tuple[str, ...] = (
    "analyze_query",
    "vector_recall",
    "bm25_recall",
    "rrf_fuse",
    "coarse_rank",
    "rerank",
    "build_context",
    "generate",
)

ROUTE_NAMES: tuple[str, ...] = ("vector", "bm25", "fused", "coarse", "rerank")


# 降级原因：用常量而非散落的裸字符串，避免指标里出现 "rerank_timeOut" 这种拼写漂移
class Reason:
    RERANK_TIMEOUT = "rerank_timeout"
    RERANK_ERROR = "rerank_error"
    VECTOR_UNAVAILABLE = "vector_unavailable"
    BM25_UNAVAILABLE = "bm25_unavailable"
    LLM_RATE_LIMITED = "llm_rate_limited"
    LLM_TIMEOUT = "llm_timeout"
    LLM_ERROR = "llm_error"
    REWRITE_FAILED = "rewrite_failed"
    EMPTY_RECALL = "empty_recall"

    ALL = (
        RERANK_TIMEOUT,
        RERANK_ERROR,
        VECTOR_UNAVAILABLE,
        BM25_UNAVAILABLE,
        LLM_RATE_LIMITED,
        LLM_TIMEOUT,
        LLM_ERROR,
        REWRITE_FAILED,
        EMPTY_RECALL,
    )


ALLOWED_LABELS: dict[str, set[str]] = {
    "node": set(NODE_NAMES),
    "route": set(ROUTE_NAMES),
    "status": {"ok", "error", "degraded", "cancelled"},
    "kind": {"prompt", "completion"},
    "reason": set(Reason.ALL),
    "phase": {"retrieval", "generation"},
    "code": {"401", "403", "429", "5xx", "timeout", "network", "unknown"},
    "target": {"llm"},
    "type": {"semantic"},
}

# ---------------------------------------------------------------- 分桶
# 默认桶在 0.6~1.5s 区间只有一个刻度，histogram_quantile 插值会让 p95 失真。
DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
TTFT_BUCKETS = (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)
TOKEN_BUCKETS = (50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000)
HITS_BUCKETS = (1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 100)
SCORE_BUCKETS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)
GAP_BUCKETS = (0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5)

# ---------------------------------------------------------------- 请求级

REQUESTS = Counter(
    "rag_agent_requests_total", "Total chat requests by terminal status", ["status", "model"]
)
REQUEST_DURATION = Histogram(
    "rag_agent_request_duration_seconds",
    "End-to-end request duration including generation",
    ["status"],
    buckets=DURATION_BUCKETS,
)
TTFT = Histogram(
    "rag_agent_ttft_seconds",
    "Time to first streamed delta, measured from request entry",
    ["model"],
    buckets=TTFT_BUCKETS,
)
PHASE_DURATION = Histogram(
    "rag_agent_phase_duration_seconds",
    "Phase split of a request: retrieval phase vs generation phase",
    ["phase"],
    buckets=DURATION_BUCKETS,
)
INFLIGHT = Gauge("rag_agent_inflight_requests", "In-flight chat requests")
SSE_FLUSH_GAP = Histogram(
    "rag_agent_sse_flush_gap_seconds",
    "Gap between app-level first delta and the moment it is handed to ASGI",
    buckets=GAP_BUCKETS,
)

# ---------------------------------------------------------------- 节点级（8 节点全覆盖）

NODE_DURATION = Histogram(
    "rag_agent_node_duration_seconds",
    "Per-node wall clock duration",
    ["node"],
    buckets=DURATION_BUCKETS,
)
NODE_INVOCATIONS = Counter(
    "rag_agent_node_invocations_total", "Per-node invocations", ["node", "status"]
)
NODE_ERRORS = Counter(
    "rag_agent_node_errors_total", "Per-node uncaught errors", ["node", "error_type"]
)
NODE_TOKENS = Counter(
    "rag_agent_node_tokens_total", "Tokens consumed by each node (attribution)", ["node", "kind"]
)

# ---------------------------------------------------------------- 召回质量

RECALL_HITS = Histogram(
    "rag_agent_recall_hits",
    "Document count at each retrieval stage",
    ["route"],
    buckets=HITS_BUCKETS,
)
RERANK_SCORE = Histogram(
    "rag_agent_rerank_score", "Cross-encoder relevance score distribution", buckets=SCORE_BUCKETS
)
EMPTY_RECALL = Counter(
    "rag_agent_empty_recall_total", "Requests where both recall routes returned 0"
)
CONTEXT_TOKENS = Histogram(
    "rag_agent_context_tokens",
    "Tokens of retrieved context injected into the prompt",
    buckets=TOKEN_BUCKETS,
)
INDEX_DOCS = Gauge("rag_agent_index_docs", "Number of documents in each index", ["collection"])

# ---------------------------------------------------------------- 依赖与降级

# 后台保活的往返耗时。它一旦变慢（尤其建连握手），说明下一条用户请求可能要踩冷连接。
LLM_PING = Histogram(
    "rag_agent_llm_ping_seconds",
    "Keep-alive ping round trip to the model API (GET /models, no tokens)",
    ["model"],
    buckets=(0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0),
)

# LLM 请求从发出到收到响应头的时间（= 建连 + 排队 + 预填）。与"首包时间"分开，
# 才能判断慢在链路/排队还是慢在推理。实测出现过 8~12s 的偶发卡顿，靠这个指标定位。
LLM_HEADERS = Histogram(
    "rag_agent_llm_headers_seconds",
    "Time from request sent to response headers received (queue + connect + prefill)",
    ["model"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0),
)

LLM_TOKENS = Counter(
    "rag_agent_llm_tokens_total", "Tokens reported by the model API", ["model", "kind"]
)
LLM_ERRORS = Counter("rag_agent_llm_errors_total", "LLM call failures by class", ["code"])
LLM_RETRY = Counter("rag_agent_llm_retry_total", "LLM retry attempts", ["code"])
DEGRADED = Counter(
    "rag_agent_degraded_total", "Requests that fell back to a degraded path", ["reason"]
)
CIRCUIT_STATE = Gauge(
    "rag_agent_circuit_state", "Circuit breaker state: 0 closed / 1 open", ["target"]
)
CACHE_HITS = Counter("rag_agent_cache_hits_total", "Cache hits", ["type"])


# ---------------------------------------------------------------- 导出 registry


def _build_export_registry() -> CollectorRegistry:
    """多 worker 时 prometheus_client 需要多进程聚合，否则 /metrics 数字会跳变。"""
    if os.getenv("PROMETHEUS_MULTIPROC_DIR"):
        from prometheus_client import multiprocess

        reg = CollectorRegistry()
        multiprocess.MultiProcessCollector(reg)
        return reg
    return REGISTRY


EXPORT_REGISTRY = _build_export_registry()

# ---------------------------------------------------------------- 覆盖率自检

_CALLED_NODES: set[str] = set()
_LOCK = threading.Lock()


def mark_called(node: str) -> None:
    with _LOCK:
        _CALLED_NODES.add(node)


def called_nodes() -> set[str]:
    with _LOCK:
        return set(_CALLED_NODES)


def check_labels(**labels: str) -> None:
    """开发期兜底：非法 label 值直接抛错，防止基数失控。仅 DEBUG 生效。"""
    from app.config import get_settings

    if not get_settings().debug:
        return
    for key, value in labels.items():
        allowed = ALLOWED_LABELS.get(key)
        if allowed is not None and value not in allowed:
            raise ValueError(f"illegal label {key}={value!r}, allowed={sorted(allowed)}")


def pre_init() -> None:
    """预创建所有节点的 label 序列，使 /metrics 在无流量时也能体现 8 节点覆盖率。"""
    for node in NODE_NAMES:
        NODE_DURATION.labels(node=node)
        NODE_INVOCATIONS.labels(node=node, status="ok")
        NODE_INVOCATIONS.labels(node=node, status="error")
        NODE_ERRORS.labels(node=node, error_type="Exception")
        NODE_TOKENS.labels(node=node, kind="prompt")
        NODE_TOKENS.labels(node=node, kind="completion")
    for route in ROUTE_NAMES:
        RECALL_HITS.labels(route=route)
    for reason in Reason.ALL:
        DEGRADED.labels(reason=reason)
    for code in ALLOWED_LABELS["code"]:
        LLM_ERRORS.labels(code=code)
        LLM_RETRY.labels(code=code)
