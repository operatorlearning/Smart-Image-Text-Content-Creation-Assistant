"""
FastAPI 主应用入口
智能图文内容创作助手 Backend
"""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import chat_router, generate_router, create_router, agent_router
from app.config import settings
from app.models.schemas import HealthResponse
from app.services import image_gen

# ──────────────────────────── 日志配置 ────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ──────────────────────────── 生命周期 ────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时创建目录；关闭时清理资源"""
    os.makedirs(settings.upload_dir, exist_ok=True)
    logger.info("✅ 应用启动完成")
    logger.info(f"   Qwen-VL 模型: {settings.qwen_vl_model}")
    logger.info(f"   SD 模型: {settings.sd_model_id} | 设备: {settings.sd_device}")
    logger.info(f"   临时目录: {settings.upload_dir}")
    yield
    logger.info("应用关闭")


# ──────────────────────────── App 实例 ────────────────────────────
app = FastAPI(
    title="智能图文内容创作助手",
    description=(
        "多模态 AI 应用：图文问答 · 文生图 · 图生图 · 内容创作\n\n"
        "- **图文问答**：上传图片 + 提问，Qwen-VL 回答\n"
        "- **文生图**：文字描述 → Stable Diffusion 生成图片\n"
        "- **图生图**：上传图片 + 描述 → 图片变换\n"
        "- **内容创作**：图片 → 小红书/朋友圈风格文案"
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# ──────────────────────────── 跨域 ────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────── 路由注册 ────────────────────────────
app.include_router(chat_router)
app.include_router(generate_router)
app.include_router(create_router)
app.include_router(agent_router)


# ──────────────────────────── 健康检查 ────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["系统"])
async def health_check():
    return HealthResponse(
        status="ok",
        sd_model_loaded=image_gen.is_loaded(),
        qwen_model=settings.qwen_vl_model,
    )


@app.get("/", tags=["系统"])
async def root():
    return {
        "message": "智能图文内容创作助手 API",
        "docs": "/docs",
        "redoc": "/redoc",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
