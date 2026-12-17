# RAG Agent Demo

体量最小、链路最全的生产级 RAG Agent 骨架：**双路召回 → RRF 融合 → 粗排 → 重排 → 流式生成**，每个节点都有 Prometheus 埋点，配一套可直接导入的 Grafana 大盘。

它要回答的不是"能不能答"，而是 **"慢了/贵了/答错了，30 秒内能不能定位到具体节点"**。

```
POST /api/v1/chat
   → analyze_query（可选，默认关）
   → vector_recall ∥ bm25_recall        ← 双路并行，各 50 条
   → rrf_fuse                           ← 倒数排名融合，归一化
   → coarse_rank                        ← 4 维特征，50 → 12
   → rerank                             ← Cross-Encoder，12 → 5（CPU 约 1.2s，最大瓶颈）
   → build_context                      ← 去重/截断/编号
   → generate                           ← DeepSeek 流式，逐 token 推送
```

## 快速开始

```bash
cp .env.example .env                    # DEEPSEEK_API_KEY 可留空 → mock 模式

# 1. 起向量库
docker compose -f deploy/docker-compose.yml up -d qdrant

# 2. 装依赖（先装 CPU 版 torch，否则会拉 CUDA 版，2GB+）
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[local,dev]"

# 3. 灌索引（60 条内置语料，幂等）
python scripts/seed_index.py

# 4. 起服务
uvicorn app.main:app --port 8000
```

看效果：

```bash
# 流式问答（-N 关掉 curl 缓冲，否则看不到流）
curl -N -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"RRF 里的 k 为什么要取 60？"}'

# 单请求瀑布（首字延迟 + 各节点耗时/命中/token）
python scripts/smoke_test.py

# 只看检索漏斗，不生成
curl -s -X POST http://localhost:8000/api/v1/debug/retrieve \
  -H "Content-Type: application/json" -d '{"query":"重排为什么成本高"}' | python -m json.tool
```

全栈一键（app 也进容器，含模型预烘）：

```bash
docker compose -f deploy/docker-compose.yml up -d --build
docker compose -f deploy/docker-compose.yml exec app python scripts/seed_index.py
```

| 服务 | 地址 |
|---|---|
| **控制台（自带）** | **http://localhost:8000/ui** |
| API 文档 | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 （admin / admin，大盘已自动挂载到 `RAG Agent` 目录） |

## Docker 部署（本机已跑通）

镜像 `rag-agent:1.1.1`（≈2GB），应用 + 嵌入式 Qdrant + BM25 索引全在里面，模型走卷挂载复用宿主缓存。

**一键启动**（推荐）：双击 `deploy/start.bat`，它会自己完成三件事——没开 Docker Desktop 就拉起来并等 daemon 就绪、容器存在就 `docker start` 不存在就按下面的参数 `docker run`、最后轮询 `/readyz` 通过后打开控制台。`deploy/stop.bat` 停服务（保留镜像与索引）。

> 用 `start.bat` 而不是记 `docker run` 的原因很直接：Docker Desktop 退出后 8000 端口上就没有监听进程，浏览器只会给你一页"无法连接到 localhost:8000 的服务器"。容器虽然带 `--restart unless-stopped`，但前提是 daemon 先起来；脚本补的就是这一段。

手动跑等价于：

```bash
# 构建（torch 走 SJTU 的 pytorch-wheels 索引，其余走清华源）
docker build -f deploy/Dockerfile -t rag-agent:1.1.1 .

# 运行
docker run -d --name rag-agent --env-file .env -p 8000:8000 \
  --dns 223.5.5.5 \
  -v "$HOME/.cache/huggingface:/models" \
  -v "$(pwd)/deploy/config.container.yaml:/app/config.yaml:ro" \
  -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 \
  --restart unless-stopped rag-agent:1.1.1
```

四个参数都不是随手加的，各自对应一个实测问题：

| 参数 | 为什么需要 |
|---|---|
| `-v …huggingface:/models` | 复用宿主的 1.2GB BGE 模型缓存。要自包含就构建时加 `--build-arg PRELOAD_MODELS=1`，镜像会涨到 ~3.3GB |
| `--dns 223.5.5.5` | 容器内 DNS 偶发 `Temporary failure in name resolution`，会让 pip 构建和 API 调用一起抖 |
| `config.container.yaml` | 容器是虚拟机 CPU，重排比宿主慢约 2 倍。这份覆盖 `coarse_top_n: 12→8`、`rerank.timeout_ms: 1500→3000`、`keepalive_ping_s: 20→5` |
| `OMP/MKL_NUM_THREADS=8` | torch 默认按 20 核开线程，8 条候选的小批量推理反而被线程竞争拖慢 |
| `HF_HUB_OFFLINE=1` | 模型已由宿主机卷挂载时，禁止启动阶段回源校验（实测网络抖动会把启动卡成分钟级重试）。**如果 `/models` 里还没有模型，去掉它让容器自己下载** |

容器实测（真实 DeepSeek + 真实 BGE 重排）：

| 指标 | 值 |
|---|---|
| 启动到就绪 | 15s |
| 重排 8 条 | 1317~1504ms（宿主 1.1~1.2s，容器 CPU 约 2 倍慢） |
| 服务端 TTFT | 1674~1872ms |
| LLM 首包（headers） | 128~172ms |
| 降级 | `[]`（无重排超时） |

> 关于 `keepalive_ping_s=5`：容器内日志抓到过 `llm_ping_failed` 紧接一次 `llm_slow_headers: 4940ms` —— 空闲连接被回收后，下一条用户请求自己撞上了冷 TLS 握手。把心跳压到 5s 后，14 次 ping 全部健康（平均 118ms），用户请求的 headers 稳定在 130ms 量级。

## 控制台：`/ui`

不依赖任何 CDN、不依赖 Grafana 容器，打开就能用——它直接吃 SSE 流，并把 `/metrics` 解析成页面内的实时指标。

![控制台](docs/screenshot.png)

左栏是交互，右栏是证据：

| 面板 | 它证明什么 |
|---|---|
| **TTFT 分解** | 客户端首字 / 服务端 TTFT / 检索 / LLM 首 token / 总耗时并列，横向堆叠条一眼看出钱花在检索还是模型 |
| **节点瀑布** | 按拓扑还原时间轴（vector ∥ bm25 并行，取较慢者汇合），rerank 那段黄色条就是 1.2s 的来源 |
| **召回漏斗** | `vector 50 / bm25 9~11 / fused 50 / coarse 12（容器 8）/ rerank 5`，哪一路空了立刻可见 |
| **命中文档** | 重排后的 top-k 与分数条形，用来判断"答得对不对" |
| **实时指标** | 直接解析 Prometheus 文本格式：请求数、降级、TTFT p50/p95（直方图插值）、各节点平均耗时 |
| **首字 sparkline** | 最近 30 次请求的客户端首字，本地记录，不依赖服务端 |

演示用的小机关：

- 页面上的 **查询改写 / 重排** 开关就是请求级 `flags`，拨一下再发问，瀑布立刻变样。
- 分享一个可复现的链接：`/ui/?q=为什么重排要放在粗排之后&auto=1`（自动跑一次）。
- 每一轮回答都带 `trace 8f0c75f8970b`，可以拿去 grep JSON 日志，把页面和大盘、日志三方对齐。

## 五个演示开关（用来证明监控真的在监控）

| 操作 | 大盘上应该看到 |
|---|---|
| 不填 `DEEPSEEK_API_KEY` | `model="mock"` 的 TTFT 曲线，usage `estimated=true` |
| `"flags": {"enable_rerank": false}` | 节点 p95 排行榜里 rerank 掉到 1ms 级，答案质量下降 |
| `"flags": {"enable_rewrite": true}` | TTFT 与 `analyze_query` 的 token 同时上涨 |
| `docker stop` Qdrant | 请求仍 200，`degraded_total{reason="vector_unavailable"}` +1，漏斗 fused 条数变少 |
| 把 `config.yaml` 的 `coarse_top_n` 改成 20 | rerank 涨到约 2s，超过 1500ms 超时线 → `degraded_total{reason="rerank_timeout"}` 开始增长，答案降级为粗排结果 |

## 观测：现象 → 定位

| 大盘现象 | 指向 | 下一步 |
|---|---|---|
| B3 中 `retrieval` 涨、`llm` 平 | 重排或召回变慢 | 看 B1 节点排行；rerank 高就降 `coarse_top_n` |
| C1 中 `fused` 远小于 50 | 某路召回挂了 | 查 `degraded_total{reason="vector_unavailable"}` |
| C2 分数分布整体左移（都 <0.2） | 重排模型与语料不匹配 | 查模型版本 / 是否该做领域微调 |
| D1 里 prompt token 异常高 | 截断逻辑失效 | 看 C4 `context_tokens` p95 |
| E3 里 `rerank_timeout` 突增 | CPU 争抢（并发上来了） | 降并发或单独线程池 |
| A2 错误率升 + E2 全是 429 | 额度/限流 | 退避已生效，需降 QPS 或换 key |

## 指标地图

| 指标 | 说明 |
|---|---|
| `rag_agent_ttft_seconds` | 首字延迟（核心） |
| `rag_agent_phase_duration_seconds{phase}` | `retrieval` / `generation` 拆分，用于归因 |
| `rag_agent_node_duration_seconds{node}` | 8 节点耗时 |
| `rag_agent_node_tokens_total{node,kind}` | token 按节点归因 |
| `rag_agent_recall_hits{route}` | 漏斗：vector → bm25 → fused → coarse → rerank |
| `rag_agent_rerank_score` | 重排分数分布（模型健康度） |
| `rag_agent_degraded_total{reason}` | 降级计数 |
| `rag_agent_empty_recall_total` | 双路全空 |

埋点覆盖率自证：

```bash
curl -s localhost:8000/metrics | grep -c 'rag_agent_node_duration_seconds_count{node='
# 8
```

## 从哪读代码

按这条顺序读，20 分钟能摸清全貌：

1. `app/graph/builder.py` — 图长什么样
2. `app/graph/nodes.py` — 每个节点做什么、怎么降级
3. `app/retrieval/rrf.py` — 融合公式与归一化
4. `app/retrieval/coarse.py` — 4 个特征
5. `app/observability/tracing.py` — 埋点为什么是零侵入的
6. `app/api/chat.py` — TTFT 三段打点与 SSE 事件
7. `deploy/grafana/provisioning/dashboards/rag.json` — 21 面板的 PromQL

设计取舍与更细的推导见 `docs/`：

- [01-需求与范围](docs/01-需求与范围.md)
- [02-架构与链路设计](docs/02-架构与链路设计.md)
- [03-可观测性设计](docs/03-可观测性设计.md)
- [04-工程实现与交付](docs/04-工程实现与交付.md)

## 测试

```bash
pytest -q
```

39 条，覆盖：RRF 公式与边界、粗排特征、上下文截断/去重、埋点覆盖率、端到端链路（含单路故障降级、空召回短路、重排超时降级、改写不污染 query）。全部用 FakeRetriever + mock LLM，不依赖 Qdrant 与网络。

## 实测数据

Windows 11 / CPU 单线程 / bge-small-zh-v1.5 + bge-reranker-base / mock LLM / 60 条语料：

| 阶段 | 实测 | 说明 |
|---|---|---|
| 向量召回 | 16 ~ 31ms | BGE 编码 + Qdrant 检索 |
| BM25 召回 | 1.5 ~ 6ms | 命中数随 query 变化（3 ~ 34 条） |
| RRF 融合 | 0.2ms | 纯计算 |
| 粗排（50 → 12） | 4.5ms（首次 30ms） | 分词缓存命中后 |
| **重排（12 → 5）** | **1100 ~ 1200ms** | **101ms/对，链路最大头** |
| 上下文构建 | 0.8 ~ 3ms | |
| **服务端 TTFT** | **1.2 ~ 1.4s** | 其中约 90% 是重排 |
| 关闭重排后 TTFT | 40ms | 同一 query，只改 `enable_rerank` |

三条结论，都是埋点跑出来的，不是设计时拍出来的：

1. **重排占了 TTFT 的 90%**。初版文档按 11ms/对估算 220ms，实测 101ms/对——差了 9 倍。按 800ms 设超时会 100% 降级（`degraded_total{rerank_timeout}` 会一直涨）。
2. **`coarse_top_n` 必须由延迟预算反推**：CPU 上 12 条 ≈ 1.2s，20 条就 2.0s 超线。GPU / 云 rerank 才能放回 20~50。
3. **jieba 词典冷启动 540ms** 会记在第一个请求的 `bm25_recall` 上，已用启动预热消除；否则 p95 从第一个样本起就是错的。

## 常见问题

**浏览器打不开 `localhost:8000`（连接失败 / ERR_CONNECTION_REFUSED）**
先看 `docker ps`：容器是 `Up` 才说明有进程在听 8000。绝大多数情况是 Docker Desktop 被退出或刚重启，daemon 没起来 → 端口上无人监听。`--restart unless-stopped` 只在 daemon 运行时生效，它救不了"daemon 没启动"。双击 `deploy/start.bat` 即可（会先拉起 Docker Desktop 再等 `/readyz`），或手动 `docker start rag-agent`。验证一行命令：`curl -s http://127.0.0.1:8000/readyz`。

**模型下载慢（1.3GB）**
先设 `HF_ENDPOINT=https://hf-mirror.com` 再启动。仍失败会**自动降级到 hash embedding + noop reranker**（服务能起，但检索质量不可用，`/readyz` 里 `embedding=hash` 可看出来）。

**Grafana 显示 No data**
1. 确认 `http://localhost:9090/targets` 里 `rag-agent` 是 UP；
2. 本地裸跑 app 时 Prometheus 在容器里抓不到 `app:8000`，需要把 `deploy/prometheus.yml` 的 target 改为 `host.docker.internal:8000`；
3. 先发一次请求，直方图才有数据。

**Qdrant 镜像拉不动**
`docker pull` 换镜像源，或改用 `EMBEDDING_PROVIDER=hash` + 仅 BM25 单路跑通链路（`vector_unavailable` 会持续 +1，属预期）。

**Windows 上 volume 权限问题**
compose 用的是 named volume，不是 bind mount；不要把 `data/` 目录直接挂进去。

**Qdrant 镜像拉不动 / 完全不想用 Docker**
`.env` 里设 `QDRANT_URL=local://data/index/qdrant`（内存模式用 `local://:memory:`），`qdrant-client` 会以官方嵌入式模式运行——引擎仍是 Qdrant 本体（Rust 核心 + 本地存储），只是省掉了容器。注意它有文件锁：`seed_index.py` 与 `app` 不能同时打开同一路径，先跑完 seed 再起服务即可。compose 路径在正常网络下仍是首选。

**想接真实模型（DeepSeek V4.1 Flash）**

只改一个文件：项目根目录的 `.env`（`cp .env.example .env` 后编辑，它已在 `.gitignore` 里）。

```ini
DEEPSEEK_API_KEY=sk-你的key
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-flash
```

key 在 <https://platform.deepseek.com/api_keys> 申请。**模型名必须填 `deepseek-flash`**——V4.1 Flash 的 API 名就是它（底层版本 V4.1-Flash-1017），旧的 `deepseek-chat` / `deepseek-reasoner` 已从官方模型清单下线。

重启后 `/readyz` 会从 `llm_mode: mock` 变成 `llm_mode: deepseek / llm_model: deepseek-flash`，三件事同时变：

| 项 | mock | 真实 |
|---|---|---|
| 答案 | 从检索片段抽取拼接 | 模型生成 |
| `usage.estimated` | `true`（估算） | `false`（API 真值，因为流式带了 `stream_options.include_usage`） |
| LLM 首 token | ~15ms（假睡） | 真实值，TTFT 因此上涨 |

两个容易踩的点，代码里已经处理掉：

1. **`deepseek-flash` 默认开思考模式（effort=high）**。RAG 问答用不上，开了要等思维链才出第一个正文 token，TTFT 与输出 token 双涨。`config.yaml` 里 `llm.thinking: false` 会显式传 `{"thinking":{"type":"disabled"}}`；想对比两种模式改这一个开关即可（思考模式下 `temperature`/`top_p` 不生效，程序会自动不传）。
2. **计费有峰谷**：北京时间周一至周五 9:00–12:00、14:00–18:00 为高峰，其余时段（含周末）半价。Flash 空闲时段约 1 元/百万输入、4 元/百万输出，本项目单次请求约 865 prompt + 250 completion，即**单次不到 1 分钱**，可以放心把五个演示开关全拨一遍。

> 只想验证接线是否正确、暂时不给 key：随便填个 `sk-invalid`，`/readyz` 会显示 `deepseek`，请求会拿到真实 401 并走降级（`degraded=['llm_error']`，答案返回兜底文案，不 500）。这说明网络、base_url、模型名这条链路是通的，只差有效凭据。

## 已知取舍

- **BM25 用 bm25s 而不是 Elasticsearch**：省掉 JVM 与 mapping，万级语料毫秒级；接口在 `Retriever` 协议后面，生产换 OpenSearch 时业务代码零改动。
- **Qdrant 用同步 client + to_thread**：异步 client 的小版本 API 变动较大，同步方法面更稳定。
- **token 估算用启发式而非 tiktoken**：DeepSeek 有自己的 tokenizer，tiktoken 只是近似；真实模式下成本指标以 API `usage` 为准，估算仅用于预算控制。
- **重排超时是"放弃等待"而非"中断计算"**：`predict` 是同步阻塞，超时后线程仍在跑完，但不阻塞事件循环。这是可接受且有明确边界的妥协。
- **单 worker**：`prometheus_client` 在 multi-worker 下需要 `PROMETHEUS_MULTIPROC_DIR`，代码留了分支但默认不开，避免默认部署踩坑。
