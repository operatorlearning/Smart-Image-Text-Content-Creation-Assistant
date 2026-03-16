"""
图像生成路由 - /api/generate
支持：文生图、图生图
使用 HuggingFace Diffusers（Stable Diffusion）
"""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, HTTPException

from app.models.schemas import Text2ImageRequest, Image2ImageRequest, ImageGenResponse
from app.services import image_gen

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/generate", tags=["图像生成"])

# 图像生成是 CPU/GPU 密集型，使用独立线程池避免阻塞事件循环
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sd_worker")


async def _run_in_thread(fn, *args, **kwargs):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, lambda: fn(*args, **kwargs))


@router.post("/text2image", response_model=ImageGenResponse, summary="文生图")
async def text_to_image(req: Text2ImageRequest):
    """
    根据文字描述生成图片。
    - prompt 建议使用英文（效果更好）
    - 首次调用会自动下载并加载 Stable Diffusion 模型（耗时较长）
    - 返回 PNG 格式 Base64 图片
    """
    try:
        result = await _run_in_thread(
            image_gen.generate_text2image,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            width=req.width,
            height=req.height,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            seed=req.seed,
        )
    except Exception as e:
        logger.exception("文生图失败")
        raise HTTPException(500, f"图像生成失败: {e}") from e

    return ImageGenResponse(**result)


@router.post("/image2image", response_model=ImageGenResponse, summary="图生图")
async def image_to_image(req: Image2ImageRequest):
    """
    基于输入图片+文字描述，生成新图片。
    - strength=0.0 输出接近原图，strength=1.0 完全重新生成
    - image_base64 为源图片的 Base64 字符串（不含 data URI 前缀）
    """
    try:
        result = await _run_in_thread(
            image_gen.generate_image2image,
            prompt=req.prompt,
            image_base64=req.image_base64,
            negative_prompt=req.negative_prompt,
            strength=req.strength,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            seed=req.seed,
        )
    except Exception as e:
        logger.exception("图生图失败")
        raise HTTPException(500, f"图像生成失败: {e}") from e

    return ImageGenResponse(**result)


@router.get("/status", summary="查询 SD 模型加载状态")
async def generation_status():
    return {
        "sd_model": image_gen.settings.sd_model_id,
        "device": image_gen.settings.sd_device,
        "loaded": image_gen.is_loaded(),
    }
