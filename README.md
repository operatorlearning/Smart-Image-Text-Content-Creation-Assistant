# 🎨 智能图文内容创作助手

> **多模态 AI 应用** | Qwen-VL × Stable Diffusion × HuggingFace Diffusers × FastAPI × Gradio

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com)
[![Gradio](https://img.shields.io/badge/Gradio-4.36-orange)](https://gradio.app)
[![Diffusers](https://img.shields.io/badge/Diffusers-HuggingFace-yellow)](https://github.com/huggingface/diffusers)

## 项目简介

「智能图文内容创作助手」是一个完整的多模态 AI 应用，将大语言模型调用与本地图像生成模型整合为一套可交互的 Web 服务。

### 核心功能

| 功能 | 技术 | 说明 |
|------|------|------|
| 💬 **图文问答** | Qwen-VL-Plus (API) | 上传图片提问，多轮对话，流式输出 |
| 🖼 **文生图** | Stable Diffusion + Diffusers | 文字描述 → 高质量图片 |
| 🔄 **图生图** | Stable Diffusion + Diffusers | 图片 + 描述 → 风格变换 |
| ✍ **内容创作** | Qwen-VL-Plus (API) | 图片 → 小红书/朋友圈/产品文案 |

### 技术栈

```
后端：FastAPI + uvicorn
前端：Gradio (交互式 Demo)
多模态理解：阿里云百炼 Qwen-VL (OpenAI 兼容 API)
图像生成：HuggingFace Diffusers (Stable Diffusion 2.1)
依赖管理：uv (极速 Python 包管理器)
容器化：Docker + Docker Compose
```

## 快速开始

### 方式一：本地运行

#### 1. 安装 uv（推荐）

```bash
# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

#### 2. 安装依赖

```bash
cd jianlixiangmu2
uv pip install -e .   # 自动读取 pyproject.toml
```

或使用 pip：

```bash
pip install fastapi uvicorn openai diffusers transformers accelerate \
    torch torchvision Pillow gradio python-multipart \
    pydantic-settings httpx python-dotenv aiofiles safetensors
```

#### 3. 配置环境变量

```bash
# 已内置 .env（包含 API Key），无需修改即可运行
# 如需自定义，编辑 .env 文件
```

#### 4. 启动后端 (FastAPI)

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

访问 API 文档：http://localhost:8000/docs

#### 5. 启动前端 (Gradio)

```bash
python frontend/app.py
```

访问界面：http://localhost:7860

### 方式二：Docker Compose（推荐生产环境）

```bash
# 构建并启动所有服务
docker compose up --build

# 后台运行
docker compose up -d --build
```

- 前端界面：http://localhost:7860
- API 文档：http://localhost:8000/docs

## 项目结构

```
jianlixiangmu2/
├── app/                        # FastAPI 后端
│   ├── main.py                 # 应用入口
│   ├── config.py               # 配置管理（pydantic-settings）
│   ├── api/
│   │   └── routes/
│   │       ├── chat.py         # 图文问答路由（含流式）
│   │       ├── generate.py     # 图像生成路由（T2I / I2I）
│   │       └── create.py       # 内容创作路由
│   ├── services/
│   │   ├── qwen_vl.py          # Qwen-VL API 调用封装
│   │   └── image_gen.py        # Diffusers 图像生成封装
│   └── models/
│       └── schemas.py          # Pydantic 数据模型
├── frontend/
│   └── app.py                  # Gradio 交互界面
├── tests/
│   └── test_api.py             # 集成测试
├── .env                        # 环境变量（含 API Key）
├── .env.example                # 环境变量模板
├── pyproject.toml              # 项目依赖（uv 兼容）
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## API 接口说明

### 图文问答

```bash
# 非流式
curl -X POST http://localhost:8000/api/chat/ \
  -H "Content-Type: application/json" \
  -d '{"question": "图片里有什么？", "image_base64": "<base64>"}'

# 流式（SSE）
curl -X POST http://localhost:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "描述这张图片", "image_base64": "<base64>", "stream": true}'
```

### 文生图

```bash
curl -X POST http://localhost:8000/api/generate/text2image \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A beautiful sunset over the ocean, photorealistic, 4k",
    "negative_prompt": "blurry, low quality",
    "width": 512, "height": 512,
    "num_inference_steps": 20
  }'
```

### 图生图

```bash
curl -X POST http://localhost:8000/api/generate/image2image \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Same scene but in anime style",
    "image_base64": "<base64>",
    "strength": 0.75
  }'
```

### 内容创作

```bash
curl -X POST http://localhost:8000/api/create/copywriting \
  -H "Content-Type: application/json" \
  -d '{
    "image_base64": "<base64>",
    "style": "小红书",
    "language": "zh"
  }'
```

## 运行测试

```bash
pytest tests/ -v
```

## 实现亮点（简历加分项）

1. **多模态链设计**：Qwen-VL（理解）→ 文案生成 / Stable Diffusion（创作）完整闭环
2. **流式输出**：图文问答支持 Server-Sent Events，前端实时渲染 token
3. **异步架构**：FastAPI 全异步，图像生成在独立线程池中运行，不阻塞主事件循环
4. **模型复用**：T2I 和 I2I pipeline 共享 VAE/UNet 组件，显著降低内存占用
5. **轻量化部署**：CPU 模式自动开启 `enable_attention_slicing`，无需 GPU 也能运行
6. **工程规范**：pydantic 数据校验、结构化日志、Docker 容器化、pytest 测试覆盖

## 注意事项

- 首次调用文生图/图生图时，系统会自动从 HuggingFace 下载 SD 模型（约 2-5 GB）
- CPU 推理较慢（约 3-15 分钟/张），建议配备 NVIDIA GPU 并设置 `SD_DEVICE=cuda`
- 图文问答和内容创作调用阿里云百炼 API，需保证网络正常

## License

MIT
