"""
Pydantic 数据模型 - Request/Response Schemas
"""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


# ──────────────────────────── 多模态对话 ────────────────────────────

class ChatMessage(BaseModel):
    role: str  # "user" | "assistant" | "system"
    content: str | list[dict[str, Any]]  # text or multimodal content list


class ImageChatRequest(BaseModel):
    """图文问答请求"""
    question: str = Field(..., description="用户问题")
    image_base64: str | None = Field(None, description="Base64 编码的图片（不含 data URI 前缀）")
    image_url: str | None = Field(None, description="图片 URL（与 image_base64 二选一）")
    history: list[ChatMessage] = Field(default_factory=list, description="历史消息")
    stream: bool = Field(False, description="是否启用流式输出")


class ChatResponse(BaseModel):
    answer: str
    model: str
    usage: dict[str, Any] | None = None


# ──────────────────────────── 图像生成 ────────────────────────────

class Text2ImageRequest(BaseModel):
    """文生图请求"""
    prompt: str = Field(..., description="图像描述提示词（英文效果更好）")
    negative_prompt: str = Field("", description="负面提示词")
    width: int = Field(512, ge=256, le=1024, description="图像宽度")
    height: int = Field(512, ge=256, le=1024, description="图像高度")
    num_inference_steps: int = Field(20, ge=5, le=50, description="推理步数")
    guidance_scale: float = Field(7.5, ge=1.0, le=20.0, description="引导系数")
    seed: int | None = Field(None, description="随机种子（None 为随机）")


class Image2ImageRequest(BaseModel):
    """图生图请求"""
    prompt: str = Field(..., description="目标图像描述")
    image_base64: str = Field(..., description="源图片 Base64（不含 data URI 前缀）")
    negative_prompt: str = Field("", description="负面提示词")
    strength: float = Field(0.75, ge=0.1, le=1.0, description="变化强度（0=原图，1=全新）")
    num_inference_steps: int = Field(20, ge=5, le=50)
    guidance_scale: float = Field(7.5, ge=1.0, le=20.0)
    seed: int | None = Field(None)


class ImageGenResponse(BaseModel):
    image_base64: str  # PNG Base64
    seed: int
    elapsed_seconds: float


# ──────────────────────────── 内容创作 ────────────────────────────

class ContentCreateRequest(BaseModel):
    """多模态内容创作请求"""
    style: str = Field(
        "小红书",
        description="文案风格，如：小红书 / 微博 / 朋友圈 / 产品介绍 / 旅游日记",
    )
    image_base64: str | None = Field(None, description="参考图片 Base64")
    image_url: str | None = Field(None, description="参考图片 URL")
    extra_requirements: str = Field("", description="额外要求，如字数、关键词等")
    language: str = Field("zh", description="输出语言：zh / en")


class ContentCreateResponse(BaseModel):
    title: str
    body: str
    tags: list[str]
    model: str


# ──────────────────────────── 通用 ────────────────────────────

class HealthResponse(BaseModel):
    status: str
    sd_model_loaded: bool
    qwen_model: str
