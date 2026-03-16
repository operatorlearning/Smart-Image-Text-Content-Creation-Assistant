"""
内容创作路由 - /api/create
支持：图片→文案生成（小红书、朋友圈等风格）
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from app.models.schemas import ContentCreateRequest, ContentCreateResponse
from app.services import qwen_vl

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/create", tags=["内容创作"])


@router.post("/copywriting", response_model=ContentCreateResponse, summary="图片文案生成")
async def create_copywriting(req: ContentCreateRequest):
    """
    上传图片，自动生成指定平台风格的文案（标题 + 正文 + 标签）。

    支持风格：小红书 / 微博 / 朋友圈 / 产品介绍 / 旅游日记 / 公众号 等
    """
    if not req.image_base64 and not req.image_url:
        raise HTTPException(400, "请提供 image_base64 或 image_url")

    try:
        data = await qwen_vl.generate_content_from_image(
            style=req.style,
            image_base64=req.image_base64,
            image_url=req.image_url,
            extra_requirements=req.extra_requirements,
            language=req.language,
        )
    except Exception as e:
        logger.exception("内容创作失败")
        raise HTTPException(502, f"模型调用失败: {e}") from e

    return ContentCreateResponse(
        title=data.get("title", ""),
        body=data.get("body", ""),
        tags=data.get("tags", []),
        model=data.get("model", ""),
    )


@router.post("/describe", summary="图片内容快速描述（英文）")
async def describe_image_endpoint(
    image_base64: str | None = None,
    image_url: str | None = None,
):
    """快速获取图片的英文描述，可用于优化图生图提示词"""
    if not image_base64 and not image_url:
        raise HTTPException(400, "请提供 image_base64 或 image_url")

    try:
        desc = await qwen_vl.describe_image(image_base64, image_url)
    except Exception as e:
        raise HTTPException(502, f"描述失败: {e}") from e

    return {"description": desc}
