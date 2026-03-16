"""
多模态向量存储 - ChromaDB + Ollama Embeddings (nomic-embed-text)
用于存储文本文档和图片描述的语义向量，支持相似度检索。
"""
from __future__ import annotations

import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

logger = logging.getLogger(__name__)

# ─────────────────────────── 配置常量 ──────────────────────────────
CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "multimodal_knowledge"
EMBED_MODEL = "nomic-embed-text"   # Ollama 嵌入模型，pull: ollama pull nomic-embed-text
OLLAMA_BASE_URL = "http://localhost:11434"

# 单例缓存
_vector_store: Chroma | None = None
_embeddings: OllamaEmbeddings | None = None


def get_embeddings() -> OllamaEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = OllamaEmbeddings(
            model=EMBED_MODEL,
            base_url=OLLAMA_BASE_URL,
        )
        logger.info(f"[VectorStore] 嵌入模型初始化: {EMBED_MODEL}")
    return _embeddings


def get_vector_store() -> Chroma:
    """获取向量存储单例（延迟初始化）"""
    global _vector_store
    if _vector_store is None:
        Path(CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
        _vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=CHROMA_PERSIST_DIR,
        )
        count = _vector_store._collection.count()
        logger.info(
            f"[VectorStore] ChromaDB 初始化完成 | 目录: {CHROMA_PERSIST_DIR} | 已有文档: {count}"
        )
    return _vector_store


def reset_vector_store() -> None:
    """重置向量存储单例（测试/重载时使用）"""
    global _vector_store
    _vector_store = None
