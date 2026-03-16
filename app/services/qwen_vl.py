"""
Qwen-VL 服务层 - 调用阿里云百炼 API（OpenAI 兼容模式）
支持：图文问答、流式输出、多轮对话
"""
from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import AsyncIterator

from openai import AsyncOpenAI

from app.config import settings

logger = logging.getLogger(__name__)


def _build_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=settings.dashscope_api_key,
        base_url=settings.dashscope_base_url,
    )


def _build_image_content(
    image_base64: str | None,
    image_url: str | None,
) -> dict | None:
    """将图片转换为 API 可接受的 content 部分"""
    if image_base64:
        return {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{image_base64}",
            },
        }
    if image_url:
        return {
            "type": "image_url",
            "image_url": {"url": image_url},
        }
    return None


def build_multimodal_messages(
    question: str,
    image_base64: str | None = None,
    image_url: str | None = None,
    history: list[dict] | None = None,
) -> list[dict]:
    """组装符合 OpenAI multimodal 格式的 messages 列表"""
    messages: list[dict] = []

    # 历史上下文（已处理好的格式直接追加）
    if history:
        messages.extend(history)

    # 构造当前用户消息
    content: list[dict] = []
    img_part = _build_image_content(image_base64, image_url)
    if img_part:
        content.append(img_part)
    content.append({"type": "text", "text": question})

    messages.append({"role": "user", "content": content})
    return messages


async def chat_with_image(
    question: str,
    image_base64: str | None = None,
    image_url: str | None = None,
    history: list[dict] | None = None,
) -> tuple[str, dict]:
    """
    单次图文问答，返回 (answer_text, usage_dict)
    """
    client = _build_client()
    messages = build_multimodal_messages(question, image_base64, image_url, history)

    logger.info(f"[Qwen-VL] 请求模型={settings.qwen_vl_model}，消息数={len(messages)}")
    response = await client.chat.completions.create(
        model=settings.qwen_vl_model,
        messages=messages,
    )
    answer = response.choices[0].message.content
    usage = response.usage.model_dump() if response.usage else {}
    logger.info(f"[Qwen-VL] 回复长度={len(answer)}，usage={usage}")
    return answer, usage


async def stream_chat_with_image(
    question: str,
    image_base64: str | None = None,
    image_url: str | None = None,
    history: list[dict] | None = None,
) -> AsyncIterator[str]:
    """
    流式图文问答，逐 token yield 文本片段
    """
    client = _build_client()
    messages = build_multimodal_messages(question, image_base64, image_url, history)

    logger.info(f"[Qwen-VL Stream] 模型={settings.qwen_vl_model}")
    stream = await client.chat.completions.create(
        model=settings.qwen_vl_model,
        messages=messages,
        stream=True,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content


async def generate_content_from_image(
    style: str,
    image_base64: str | None = None,
    image_url: str | None = None,
    extra_requirements: str = "",
    language: str = "zh",
) -> dict:
    """
    根据图片生成指定风格的文案，返回结构化 JSON
    """
    lang_desc = "中文" if language == "zh" else "English"
    prompt = f"""你是一位专业的{style}博主和文案写手。
请根据图片内容，创作一篇{style}风格的文案。
要求：
1. 语言：{lang_desc}
2. 风格：{style}
3. 结构：标题 + 正文 + 标签（3-5个）
4. {extra_requirements if extra_requirements else "字数适中，语言生动"}

请严格按照以下 JSON 格式输出（不要有多余文字）：
{{
  "title": "文案标题",
  "body": "正文内容",
  "tags": ["标签1", "标签2", "标签3"]
}}"""

    client = _build_client()
    messages = build_multimodal_messages(
        question=prompt,
        image_base64=image_base64,
        image_url=image_url,
    )

    response = await client.chat.completions.create(
        model=settings.qwen_vl_model,
        messages=messages,
    )
    raw = response.choices[0].message.content
    # 尝试解析 JSON
    import json, re
    try:
        # 提取第一个 JSON 块
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            data = json.loads(match.group())
        else:
            data = {"title": "AI创作", "body": raw, "tags": []}
    except json.JSONDecodeError:
        data = {"title": "AI创作", "body": raw, "tags": []}

    data["model"] = settings.qwen_vl_model
    return data


async def describe_image(image_base64: str | None = None, image_url: str | None = None) -> str:
    """快速描述图片内容（用于图生图的提示词优化）"""
    answer, _ = await chat_with_image(
        question="请用简洁的英文描述这张图片的主体内容、风格和颜色，不超过 80 个词。",
        image_base64=image_base64,
        image_url=image_url,
    )
    return answer
