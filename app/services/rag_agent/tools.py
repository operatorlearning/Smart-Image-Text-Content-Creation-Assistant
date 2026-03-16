"""
LangChain Tools - 将项目中的多模态功能封装为 LangGraph Agent 可调用的工具

工具列表：
  1. rag_knowledge_search     - 语义检索多模态知识库
  2. analyze_image_with_qwen  - Qwen-VL 图文问答
  3. generate_image_from_text - Stable Diffusion 文生图
  4. transform_image          - Stable Diffusion 图生图
  5. create_content_from_image- Qwen-VL 文案生成
  6. describe_image_briefly   - Qwen-VL 快速图片描述
"""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated

from langchain_core.tools import tool

from app.services import image_gen, qwen_vl
from app.services.rag_agent import knowledge_base as kb

logger = logging.getLogger(__name__)

# SD 图像生成是同步阻塞操作，使用独立线程池
_sd_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sd_agent")


# ──────────────────────────── Tool 1: RAG 知识检索 ────────────────────────────

@tool
async def rag_knowledge_search(
    query: Annotated[str, "搜索查询词，用于从知识库检索相关的文本或图片知识"],
) -> str:
    """
    语义搜索多模态知识库，获取与问题最相关的知识片段。
    遇到需要背景知识或专业信息时，优先调用此工具。
    """
    docs = kb.search(query, k=4)
    return kb.format_retrieved_context(docs)


# ──────────────────────────── Tool 2: Qwen-VL 图文问答 ────────────────────────────

@tool
async def analyze_image_with_qwen(
    question: Annotated[str, "关于图片内容的具体问题"],
    image_base64: Annotated[str, "图片的 Base64 编码（不含 data:image/... 前缀）"],
) -> str:
    """
    使用 Qwen-VL 多模态大模型深度分析图片，回答任何关于图片的问题。
    适用场景：理解图片内容、读取图片文字、分析图表、识别物体等。
    """
    answer, _ = await qwen_vl.chat_with_image(
        question=question,
        image_base64=image_base64,
    )
    return answer


# ──────────────────────────── Tool 3: 文生图 ────────────────────────────

@tool
async def generate_image_from_text(
    prompt: Annotated[str, "图像生成提示词，建议使用英文以获得更好效果"],
    negative_prompt: Annotated[str, "不希望出现在图像中的元素描述"] = "",
    width: Annotated[int, "图像宽度（像素），建议 512 或 768"] = 512,
    height: Annotated[int, "图像高度（像素），建议 512 或 768"] = 512,
    num_inference_steps: Annotated[int, "推理步数，越大质量越高但越慢，建议 20-30"] = 20,
) -> str:
    """
    使用 Stable Diffusion 根据文字描述生成高质量图像。
    返回生成图像的 Base64 编码和生成信息。
    适用场景：创意图像生成、插图制作、概念可视化等。
    """
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        _sd_executor,
        lambda: image_gen.generate_text2image(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
        ),
    )
    b64 = result["image_base64"]
    seed = result["seed"]
    elapsed = result["elapsed_seconds"]
    return (
        f"图像生成成功！\n"
        f"- 随机种子: {seed}（可复现此图像）\n"
        f"- 耗时: {elapsed}s\n"
        f"- 图片 Base64 (已生成，长度 {len(b64)} 字符):\n{b64}"
    )


# ──────────────────────────── Tool 4: 图生图 ────────────────────────────

@tool
async def transform_image(
    prompt: Annotated[str, "目标图像的风格/内容描述（英文提示词效果更好）"],
    image_base64: Annotated[str, "源图片的 Base64 编码（不含 data URI 前缀）"],
    negative_prompt: Annotated[str, "不希望出现的元素"] = "",
    strength: Annotated[float, "变化强度 0.1~1.0：越小越接近原图，越大变化越剧烈"] = 0.75,
    num_inference_steps: Annotated[int, "推理步数，建议 20-30"] = 20,
) -> str:
    """
    基于现有图片进行风格迁移或内容变换（Stable Diffusion 图生图）。
    适用场景：图片风格变换、局部修改、艺术化处理等。
    """
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        _sd_executor,
        lambda: image_gen.generate_image2image(
            prompt=prompt,
            image_base64=image_base64,
            negative_prompt=negative_prompt,
            strength=strength,
            num_inference_steps=num_inference_steps,
        ),
    )
    b64 = result["image_base64"]
    seed = result["seed"]
    elapsed = result["elapsed_seconds"]
    return (
        f"图生图完成！\n"
        f"- 随机种子: {seed}\n"
        f"- 耗时: {elapsed}s\n"
        f"- 变换后图片 Base64 (长度 {len(b64)} 字符):\n{b64}"
    )


# ──────────────────────────── Tool 5: 图片文案创作 ────────────────────────────

@tool
async def create_content_from_image(
    image_base64: Annotated[str, "图片的 Base64 编码（不含 data URI 前缀）"],
    style: Annotated[
        str,
        "文案风格，可选：小红书 / 微博 / 朋友圈 / 产品介绍 / 旅游日记 / 公众号",
    ] = "小红书",
    extra_requirements: Annotated[str, "额外创作要求，如字数、关键词、语气等"] = "",
    language: Annotated[str, "输出语言：zh（中文）或 en（英文）"] = "zh",
) -> str:
    """
    调用 Qwen-VL 根据图片自动生成指定平台风格的文案（标题 + 正文 + 话题标签）。
    适用场景：社交媒体运营、产品推广、内容创作等。
    """
    data = await qwen_vl.generate_content_from_image(
        style=style,
        image_base64=image_base64,
        extra_requirements=extra_requirements,
        language=language,
    )
    title = data.get("title", "")
    body = data.get("body", "")
    tags = data.get("tags", [])
    tag_str = "  ".join(f"#{t}" for t in tags)
    return f"【标题】{title}\n\n【正文】\n{body}\n\n【标签】{tag_str}"


# ──────────────────────────── Tool 6: 图片快速描述 ────────────────────────────

@tool
async def describe_image_briefly(
    image_base64: Annotated[str, "图片的 Base64 编码（不含 data URI 前缀）"],
) -> str:
    """
    使用 Qwen-VL 快速获取图片的简洁英文描述（<80词）。
    常用于：了解图片概要、为图生图优化提示词、知识库索引等。
    """
    desc = await qwen_vl.describe_image(image_base64=image_base64)
    return desc


# ──────────────────────────── 工具列表（供 Agent 绑定） ────────────────────────────

ALL_TOOLS = [
    rag_knowledge_search,
    analyze_image_with_qwen,
    generate_image_from_text,
    transform_image,
    create_content_from_image,
    describe_image_briefly,
]
