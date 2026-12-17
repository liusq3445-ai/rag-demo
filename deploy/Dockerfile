# RAG Agent Demo — 单镜像（应用 + 嵌入式 Qdrant + BM25 索引）
#
# 三个取舍都是为了在这台机器上真能构建成功、并且改代码不用重装依赖：
# 1. torch 不走官方源。容器内 download.pytorch.org DNS 解析失败（实测 Temporary failure
#    in name resolution），改用 SJTU 的 pytorch-wheels 镜像 —— 它是标准 PEP503 索引，
#    含 torch-2.9.1+cpu-cp312-manylinux_2_28_x86_64.whl。PyPI 上同名包是带 CUDA 的
#    2.5GB 版本，对纯 CPU 推理是浪费。
# 2. 应用不 pip install 自身。依赖从 pyproject.toml 解析后单独安装，COPY app 位于其后，
#    所以改一行代码只重建最后的拷贝层（秒级），不会重跑 4 分钟依赖安装。
#    /app 是 WORKDIR，`python -m uvicorn app.main:app` 直接可导入。
# 3. 模型不烘进镜像。宿主机 ~/.cache/huggingface 已有 1.2GB 的 bge 两个模型，运行期
#    挂到 /models 即可；要自包含时加 --build-arg PRELOAD_MODELS=1。
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    TOKENIZERS_PARALLELISM=false \
    HF_ENDPOINT=https://hf-mirror.com

WORKDIR /app

ARG TORCH_INDEX=https://mirror.sjtu.edu.cn/pytorch-wheels/cpu
ARG PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple

RUN pip install --retries 8 --timeout 60 --index-url "$TORCH_INDEX" "torch==2.9.1+cpu"

# 依赖清单的唯一来源仍是 pyproject.toml，避免 Dockerfile 里维护第二份
COPY pyproject.toml ./
RUN python -c "import tomllib,pathlib;d=tomllib.loads(pathlib.Path('pyproject.toml').read_text());print('\n'.join(d['project']['dependencies']+d['project']['optional-dependencies']['local']))" > /tmp/req.txt \
    && pip install --retries 8 --timeout 60 --index-url "$PYPI_INDEX" -r /tmp/req.txt

COPY app ./app
COPY config.yaml ./
COPY scripts ./scripts
COPY data ./data

# 非 root 运行；嵌入式 Qdrant 要往 data/index 写，必须改属主
RUN useradd -m -u 10001 appuser && chown -R appuser:appuser /app
USER appuser

# 自包含镜像：--build-arg PRELOAD_MODELS=1（模型进镜像，运行时不需要挂载）
ARG PRELOAD_MODELS=0
RUN if [ "$PRELOAD_MODELS" = "1" ]; then python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-small-zh-v1.5'); CrossEncoder('BAAI/bge-reranker-base'); print('models baked')"; fi

EXPOSE 8000

# 用 python 探活：镜像里不装 curl，少一层依赖
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=20 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).status==200 else 1)"

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
