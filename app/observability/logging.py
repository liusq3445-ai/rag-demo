"""结构化 JSON 日志：一行一条，stdout 输出，带 trace_id。

禁止 print / 多行日志。日志是 trace_id 之外的"事件级细节"，
指标答不了"这一次为什么慢"，日志能。
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime

_NOISY = (
    "httpx",
    "httpcore",
    "urllib3",
    "qdrant_client",
    "sentence_transformers",
    "transformers",
    "bm25s",
    "openai",
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "lvl": record.levelname,
            "event": record.getMessage(),
            "logger": record.name,
        }
        try:
            from app.observability.tracing import get_ctx

            ctx = get_ctx()
            if ctx is not None:
                payload["trace_id"] = ctx.trace_id
        except Exception:  # noqa: BLE001 - 日志格式化阶段绝不能再抛
            pass

        data = getattr(record, "data", None)
        if isinstance(data, dict):
            payload.update({k: v for k, v in data.items() if v is not None})

        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)[:1200]
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(level.upper())
    for name in _NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)
