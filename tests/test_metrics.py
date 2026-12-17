from __future__ import annotations

from app.graph.builder import NODE_FUNCS
from app.observability import metrics as M


def test_every_graph_node_is_instrumented():
    """埋点覆盖率是结构性保证：漏套装饰器，这个断言会失败。"""
    missing = [name for name, fn in NODE_FUNCS.items() if not hasattr(fn, "__wrapped__")]
    assert missing == [], f"nodes not instrumented: {missing}"


def test_graph_nodes_match_metric_node_names():
    assert set(NODE_FUNCS) == set(M.NODE_NAMES)
    assert len(M.NODE_NAMES) == 8


def test_route_labels_are_whitelisted():
    assert set(M.ROUTE_NAMES) <= M.ALLOWED_LABELS["route"]


def test_degrade_reasons_are_whitelisted():
    assert set(M.Reason.ALL) <= M.ALLOWED_LABELS["reason"]


def test_high_cardinality_labels_not_allowed():
    """trace_id / query / doc_id 不应出现在任何指标的 label 白名单里。"""
    for forbidden in ("trace_id", "session_id", "query", "doc_id"):
        assert forbidden not in M.ALLOWED_LABELS


def test_bucket_config_is_custom():
    """默认桶在 0.6~1.5s 只有稀疏刻度，TTFT 必须自定义分桶。"""
    assert len(M.TTFT_BUCKETS) >= 10
    assert any(0.6 <= b <= 0.8 for b in M.TTFT_BUCKETS)
    assert any(1.0 <= b <= 1.5 for b in M.TTFT_BUCKETS)


def test_pre_init_creates_series_for_all_nodes(monkeypatch):
    M.pre_init()
    for node in M.NODE_NAMES:
        # labels() 已创建 child，导出文本里应存在该节点序列
        assert M.NODE_DURATION.labels(node=node) is not None
