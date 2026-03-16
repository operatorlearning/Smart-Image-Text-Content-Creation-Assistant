# ── Stage 1: 基础镜像（含 CUDA，如需 GPU 推理）────────────────────
FROM python:3.11-slim AS base

WORKDIR /app

# 系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 使用 uv 安装 Python 依赖（速度比 pip 快 10-100x）
COPY --from=ghcr.io/astral-sh/uv:0.4 /uv /usr/local/bin/uv

# 复制依赖文件
COPY pyproject.toml ./

# 安装依赖（不含 dev）
RUN uv pip install --system --no-cache -e ".[main]" || \
    uv pip install --system --no-cache \
        fastapi uvicorn openai diffusers transformers accelerate \
        torch torchvision Pillow gradio python-multipart \
        pydantic-settings httpx python-dotenv aiofiles safetensors

# 复制源码
COPY app/ ./app/
COPY frontend/ ./frontend/
COPY .env.example ./.env.example

# 创建临时目录
RUN mkdir -p ./temp_uploads

# HuggingFace 缓存目录（挂载到宿主机加速重启）
ENV HF_HOME=/app/.cache/huggingface
RUN mkdir -p /app/.cache/huggingface

EXPOSE 8000 7860

# 默认启动 FastAPI 后端
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
