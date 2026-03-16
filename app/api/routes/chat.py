"""
图文问答路由 - /api/chat
支持：单次问答、流式输出、多轮对话
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.models.schemas import ImageChatRequest, ChatResponse
from app.services import qwen_vl

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["图文问答"])


@router.post("/", response_model=ChatResponse, summary="图文问答（非流式）")
async def image_chat(req: ImageChatRequest):
    """
    上传图片并提问，模型返回完整回答。
    - image_base64 与 image_url 二选一（可以不传图片，做纯文字问答）
    - history 用于多轮对话上下文
    """
    if req.stream:
        raise HTTPException(400, "流式请求请使用 POST /api/chat/stream")

    try:
        history = [m.model_dump() for m in req.history] if req.history else None
        answer, usage = await qwen_vl.chat_with_image(
            question=req.question,
            image_base64=req.image_base64,
            image_url=req.image_url,
            history=history,
        )
    except Exception as e:
        logger.exception("Qwen-VL 调用失败")
        raise HTTPException(502, f"模型调用失败: {e}") from e

    return ChatResponse(answer=answer, model=qwen_vl.settings.qwen_vl_model, usage=usage)


@router.post("/stream", summary="图文问答（流式输出）")
async def image_chat_stream(req: ImageChatRequest):
    """
    流式返回回答，前端可实时渲染 token。
    响应格式：text/event-stream，每行为一个文本片段。
    """
    history = [m.model_dump() for m in req.history] if req.history else None

    async def event_stream():
        try:
            async for chunk in qwen_vl.stream_chat_with_image(
                question=req.question,
                image_base64=req.image_base64,
                image_url=req.image_url,
                history=history,
            ):
                yield f"data: {chunk}\n\n"
        except Exception as e:
            logger.exception("流式请求失败")
            yield f"data: [ERROR] {e}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
