"""
图像生成服务 - 使用 HuggingFace Diffusers
支持：文生图（Text-to-Image）、图生图（Image-to-Image）
模型：Stable Diffusion 2.1（可换成 SDXL）
"""
from __future__ import annotations

import base64
import io
import logging
import time
from threading import Lock

import torch
from PIL import Image
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    DPMSolverMultistepScheduler,
)

from app.config import settings

logger = logging.getLogger(__name__)

# 全局单例 pipeline（延迟加载）
_t2i_pipe: StableDiffusionPipeline | None = None
_i2i_pipe: StableDiffusionImg2ImgPipeline | None = None
_pipe_lock = Lock()


def _get_dtype() -> torch.dtype:
    if settings.sd_use_half and settings.sd_device in ("cuda", "mps"):
        return torch.float16
    return torch.float32


def load_pipelines() -> None:
    """显式预加载所有 pipeline（可在启动时调用）"""
    global _t2i_pipe, _i2i_pipe
    with _pipe_lock:
        if _t2i_pipe is None:
            _load_t2i()
        if _i2i_pipe is None:
            _load_i2i()


def _load_t2i() -> StableDiffusionPipeline:
    global _t2i_pipe
    logger.info(f"[Diffusers] 加载 Text2Image pipeline: {settings.sd_model_id}")
    dtype = _get_dtype()
    pipe = StableDiffusionPipeline.from_pretrained(
        settings.sd_model_id,
        torch_dtype=dtype,
        safety_checker=None,          # 关闭 NSFW 过滤器加速推理
        requires_safety_checker=False,
    )
    # 使用快速调度器
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(settings.sd_device)
    if settings.sd_device == "cpu":
        # CPU 推理额外优化
        pipe.enable_attention_slicing()
    _t2i_pipe = pipe
    logger.info("[Diffusers] Text2Image pipeline 加载完成")
    return pipe


def _load_i2i() -> StableDiffusionImg2ImgPipeline:
    global _i2i_pipe, _t2i_pipe
    logger.info("[Diffusers] 加载 Image2Image pipeline（复用 T2I 组件）")
    dtype = _get_dtype()
    # 优先从已加载的 T2I pipe 复用组件，节省内存
    if _t2i_pipe is not None:
        pipe = StableDiffusionImg2ImgPipeline(
            vae=_t2i_pipe.vae,
            text_encoder=_t2i_pipe.text_encoder,
            tokenizer=_t2i_pipe.tokenizer,
            unet=_t2i_pipe.unet,
            scheduler=_t2i_pipe.scheduler,
            feature_extractor=getattr(_t2i_pipe, "feature_extractor", None),
            requires_safety_checker=False,
            safety_checker=None,
        )
    else:
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            settings.sd_model_id,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(settings.sd_device)
    if settings.sd_device == "cpu":
        pipe.enable_attention_slicing()
    _i2i_pipe = pipe
    logger.info("[Diffusers] Image2Image pipeline 加载完成")
    return pipe


def _get_t2i_pipe() -> StableDiffusionPipeline:
    global _t2i_pipe
    if _t2i_pipe is None:
        with _pipe_lock:
            if _t2i_pipe is None:
                _load_t2i()
    return _t2i_pipe


def _get_i2i_pipe() -> StableDiffusionImg2ImgPipeline:
    global _i2i_pipe
    if _i2i_pipe is None:
        with _pipe_lock:
            if _i2i_pipe is None:
                # 确保 t2i 先加载
                if _t2i_pipe is None:
                    _load_t2i()
                _load_i2i()
    return _i2i_pipe


def _pil_to_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _base64_to_pil(b64: str) -> Image.Image:
    data = base64.b64decode(b64)
    return Image.open(io.BytesIO(data)).convert("RGB")


def generate_text2image(
    prompt: str,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    num_inference_steps: int = 20,
    guidance_scale: float = 7.5,
    seed: int | None = None,
) -> dict:
    """
    文生图，返回 {"image_base64": ..., "seed": ..., "elapsed_seconds": ...}
    注意：此函数为同步阻塞，调用前应在线程池中执行
    """
    t0 = time.time()
    pipe = _get_t2i_pipe()

    generator = torch.Generator(device=settings.sd_device)
    if seed is None:
        seed = generator.seed()
    generator.manual_seed(seed)

    logger.info(f"[T2I] prompt={prompt[:60]}... steps={num_inference_steps} seed={seed}")
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )
    image: Image.Image = result.images[0]
    elapsed = time.time() - t0
    logger.info(f"[T2I] 生成完成，耗时 {elapsed:.1f}s")
    return {
        "image_base64": _pil_to_base64(image),
        "seed": seed,
        "elapsed_seconds": round(elapsed, 2),
    }


def generate_image2image(
    prompt: str,
    image_base64: str,
    negative_prompt: str = "",
    strength: float = 0.75,
    num_inference_steps: int = 20,
    guidance_scale: float = 7.5,
    seed: int | None = None,
) -> dict:
    """
    图生图（Image-to-Image），返回同 generate_text2image
    """
    t0 = time.time()
    pipe = _get_i2i_pipe()

    init_image = _base64_to_pil(image_base64)
    # SD 需要 8 的倍数
    w = (init_image.width // 8) * 8
    h = (init_image.height // 8) * 8
    init_image = init_image.resize((w, h))

    generator = torch.Generator(device=settings.sd_device)
    if seed is None:
        seed = generator.seed()
    generator.manual_seed(seed)

    logger.info(f"[I2I] prompt={prompt[:60]}... strength={strength} seed={seed}")
    result = pipe(
        prompt=prompt,
        image=init_image,
        negative_prompt=negative_prompt or None,
        strength=strength,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )
    image: Image.Image = result.images[0]
    elapsed = time.time() - t0
    logger.info(f"[I2I] 生成完成，耗时 {elapsed:.1f}s")
    return {
        "image_base64": _pil_to_base64(image),
        "seed": seed,
        "elapsed_seconds": round(elapsed, 2),
    }


def is_loaded() -> bool:
    return _t2i_pipe is not None
