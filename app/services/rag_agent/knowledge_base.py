"""
多模态知识库管理
- 支持文本文档和图片（自动生成 Qwen-VL 描述作为嵌入文本）的存储与检索
- 底层使用 ChromaDB 向量数据库
"""
from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document

from app.services import qwen_vl
from app.services.rag_agent.vector_store import get_vector_store

logger = logging.getLogger(__name__)


# ──────────────────────────── 写入操作 ────────────────────────────

def add_text(
    text: str,
    metadata: dict[str, Any] | None = None,
    source: str = "",
) -> list[str]:
    """
    向知识库添加纯文本文档。

    Args:
        text: 文档文本内容
        metadata: 附加元数据（可包含 title、source 等字段）
        source: 文档来源标识（便于管理）

    Returns:
        向量库分配的文档 ID 列表
    """
    store = get_vector_store()
    meta = {
        "type": "text",
        "source": source,
        **(metadata or {}),
    }
    ids = store.add_texts([text], metadatas=[meta])
    logger.info(f"[KB] 文本文档已添加 | source={source} | ID={ids}")
    return ids


async def add_image(
    image_base64: str,
    caption: str | None = None,
    metadata: dict[str, Any] | None = None,
    source: str = "",
) -> list[str]:
    """
    向知识库添加图片（自动调用 Qwen-VL 生成描述，以描述文本作为嵌入向量）。

    Args:
        image_base64: 图片 Base64（不含 data URI 前缀）
        caption: 图片描述（若提供则跳过自动生成）
        metadata: 附加元数据
        source: 图片来源标识

    Returns:
        向量库分配的文档 ID 列表
    """
    if not caption:
        logger.info("[KB] 正在调用 Qwen-VL 生成图片描述...")
        caption = await qwen_vl.describe_image(image_base64=image_base64)
        logger.info(f"[KB] 自动生成描述: {caption[:100]}...")

    store = get_vector_store()
    meta = {
        "type": "image",
        "image_base64": image_base64,
        "caption": caption,
        "source": source,
        **(metadata or {}),
    }
    ids = store.add_texts([caption], metadatas=[meta])
    logger.info(f"[KB] 图片文档已添加 | source={source} | ID={ids}")
    return ids


def add_documents(documents: list[Document]) -> list[str]:
    """批量添加 LangChain Document 对象（适合大批量文本摄入）"""
    store = get_vector_store()
    ids = store.add_documents(documents)
    logger.info(f"[KB] 批量添加 {len(ids)} 条文档")
    return ids


# ──────────────────────────── 检索操作 ────────────────────────────

def search(query: str, k: int = 4) -> list[Document]:
    """
    语义检索最相关的文档。

    Args:
        query: 查询文本
        k: 返回文档数量

    Returns:
        Document 列表，按相关度降序排列
    """
    store = get_vector_store()
    docs = store.similarity_search(query, k=k)
    logger.info(f"[KB] 检索完成 | query='{query[:40]}' | 返回 {len(docs)} 条")
    return docs


def search_with_score(query: str, k: int = 4) -> list[tuple[Document, float]]:
    """带相似度分数的检索，分数越小越相似（L2 距离）"""
    store = get_vector_store()
    return store.similarity_search_with_score(query, k=k)


def format_retrieved_context(docs: list[Document]) -> str:
    """
    将检索到的文档格式化为 LLM 可读的上下文字符串。
    图片文档只展示描述文本（不传入 base64，避免 token 溢出）。
    """
    if not docs:
        return "（知识库中未找到相关信息）"
    parts = []
    for i, doc in enumerate(docs, 1):
        doc_type = doc.metadata.get("type", "text")
        source = doc.metadata.get("source", "")
        src_label = f" [来源: {source}]" if source else ""
        if doc_type == "image":
            parts.append(f"【图片知识 {i}{src_label}】\n图片描述：{doc.page_content}")
        else:
            parts.append(f"【文本知识 {i}{src_label}】\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


# ──────────────────────────── 统计操作 ────────────────────────────

def get_stats() -> dict[str, Any]:
    """获取知识库统计信息"""
    store = get_vector_store()
    total = store._collection.count()
    return {
        "total_documents": total,
        "collection_name": store._collection.name,
    }


def delete_by_ids(ids: list[str]) -> None:
    """按 ID 删除文档"""
    store = get_vector_store()
    store.delete(ids=ids)
    logger.info(f"[KB] 已删除 {len(ids)} 条文档")
