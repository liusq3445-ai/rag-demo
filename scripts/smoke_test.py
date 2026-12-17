"""端到端冒烟：打 SSE、量首字延迟、打印单请求节点瀑布。

用法：
    python scripts/smoke_test.py
    python scripts/smoke_test.py -q "RRF 的 k 为什么取 60" --url http://localhost:8000
"""

from __future__ import annotations

import argparse
import asyncio
import codecs
import json
import time

import httpx

SSE_SEP = "\n\n"


async def run(url: str, query: str, timeout: float) -> int:
    t0 = time.perf_counter()
    client_ttft = None
    events: list[str] = []
    answer = ""
    trace: dict = {}
    funnel: dict = {}
    usage: dict = {}
    notices: list[dict] = []
    degraded: list[str] = []

    print(f"[smoke] POST {url}/api/v1/chat")
    print(f"[smoke] query={query!r}")

    async with (
        httpx.AsyncClient(timeout=timeout) as client,
        client.stream("POST", f"{url}/api/v1/chat", json={"query": query}) as resp,
    ):
        if resp.status_code != 200:
            body = (await resp.aread()).decode("utf-8", "ignore")[:500]
            print(f"[smoke] HTTP {resp.status_code}: {body}")
            return 1

        # 按字节流增量解析 SSE。不用 aiter_lines：它在 Windows 上会做行缓冲，
        # 把首字延迟量成 500ms+ 的假值（服务端实际只有几十毫秒）。
        decoder = codecs.getincrementaldecoder("utf-8")()
        buffer = ""
        async for chunk in resp.aiter_bytes():
            buffer += decoder.decode(chunk)
            while SSE_SEP in buffer:
                raw, buffer = buffer.split(SSE_SEP, 1)
                event, data = _parse_sse(raw)
                if not event:
                    continue
                payload = json.loads(data or "{}")
                events.append(event)

                if event == "delta":
                    if client_ttft is None:
                        client_ttft = time.perf_counter() - t0
                    answer += payload.get("text", "")
                elif event == "retrieval":
                    funnel = payload.get("funnel", {})
                    docs = payload.get("docs", [])
                    print(f"[smoke] funnel={funnel}")
                    for doc in docs[:3]:
                        print(
                            f"        - {doc.get('doc_id')} {doc.get('score')} "
                            f"{doc.get('title', '')}"
                        )
                elif event == "notice":
                    notices.append(payload)
                    print(f"[smoke] NOTICE {payload}")
                elif event == "done":
                    trace = payload.get("trace", {})
                    usage = payload.get("usage", {})
                    degraded = trace.get("degraded", [])

    total = time.perf_counter() - t0
    print("\n[answer]")
    print(answer.strip() or "(空)")

    print("\n[waterfall]")
    nodes = trace.get("nodes", {})
    span = max(trace.get("total_ms", 1), 1)
    for name, metric in nodes.items():
        dur = metric.get("duration_ms", 0)
        extra = ""
        if "hits" in metric:
            extra += f" hits={metric['hits']}"
        if "tokens" in metric:
            extra += f" tokens={metric['tokens']}"
        bar = "#" * max(int(round(dur / span * 40)), 1 if dur else 0)
        print(f"  {name:<15} {dur:>9.2f} ms  {bar}{extra}")

    server_ttft = trace.get("ttft_ms", 0.0)
    print("\n[summary]")
    print(f"  server_ttft_ms = {server_ttft:.2f}      # 权威值：服务端应用层计时")
    print(
        f"  client_ttft_ms = {(client_ttft or 0) * 1000:.2f}      # 含本机传输/调度，仅作体感参考"
    )
    print(f"  retrieval_ms   = {trace.get('retrieval_ms', 0):.2f}")
    print(f"  llm_ttft_ms    = {trace.get('llm_ttft_ms', 0):.2f}")
    print(f"  total_ms       = {trace.get('total_ms', total * 1000):.2f}")
    print(f"  usage          = {usage}")
    print(f"  funnel         = {funnel}")
    print(f"  degraded       = {degraded}")
    print(f"  events         = {len(events)} 个（meta/retrieval/delta*/done）")
    if notices:
        print(f"  notices        = {notices}")

    # 结构自检：TTFT 必须约等于 retrieval + llm_ttft
    if server_ttft and trace.get("retrieval_ms") is not None:
        drift = abs(server_ttft - trace["retrieval_ms"] - trace["llm_ttft_ms"])
        print(f"  ttft 分解漂移  = {drift:.2f} ms  {'OK' if drift < 50 else 'CHECK'}")
        return 0 if drift < 50 else 3
    return 0


def _parse_sse(raw: str) -> tuple[str | None, str]:
    event = None
    data_parts: list[str] = []
    for line in raw.splitlines():
        if line.startswith("event:"):
            event = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data_parts.append(line[len("data:") :].lstrip())
    return event, "\n".join(data_parts)


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG demo 端到端冒烟")
    parser.add_argument("-q", "--query", default="RRF 里的 k 为什么要取 60？")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    return asyncio.run(run(args.url, args.query, args.timeout))


if __name__ == "__main__":
    raise SystemExit(main())
