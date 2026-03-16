"""
Agent + RAG API 路由 - /api/agent
提供以下端点：
  POST /api/agent/chat           - Agent 对话（纯文本）
  POST /api/agent/multimodal-chat - Agent 对话（图文）
  POST /api/agent/rag/query      - 纯 RAG 检索问答
  POST /api/agent/knowledge/add-text  - 向知识库添加文本
  POST /api/agent/knowledge/add-image - 向知识库添加图片
  GET  /api/agent/knowledge/search    - 检索知识库
  GET  /api/agent/knowledge/stats     - 知识库统计
  DELETE /api/agent/knowledge/delete  - 删除知识库文档
"""
from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.rag_agent import agent as rag_agent
from app.services.rag_agent import knowledge_base as kb

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/agent", tags=["RAG + Agent"])


# ──────────────────────────── 请求/响应模型 ────────────────────────────

class AgentChatRequest(BaseModel):
    message: str = Field(..., description="用户输入的问题或任务描述")
    thread_id: str = Field(
        default_factory=lambda: "default",
        description="对话线程 ID，相同 ID 共享多轮对话历史",
    )


class AgentMultimodalChatRequest(BaseModel):
    message: str = Field(..., description="用户问题或任务描述")
    image_base64: str | None = Field(None, description="图片 Base64（不含 data URI 前缀）")
    thread_id: str = Field(default="default", description="对话线程 ID")


class AgentChatResponse(BaseModel):
    answer: str
    tool_calls: list[dict] = Field(default_factory=list, description="Agent 工具调用记录")
    model: str
    thinking: str = Field("", description="deepseek-r1 的思维链内容（若有）")
    thread_id: str


class RagQueryRequest(BaseModel):
    query: str = Field(..., description="查询问题")
    k: int = Field(4, ge=1, le=10, description="检索文档数量")


class RagQueryResponse(BaseModel):
    answer: str
    context: str = Field("", description="检索到的知识库上下文")
    retrieved_count: int
    model: str


class AddTextRequest(BaseModel):
    text: str = Field(..., description="要添加到知识库的文本内容")
    source: str = Field("", description="来源标识（如文件名、URL 等）")
    metadata: dict = Field(default_factory=dict, description="附加元数据")


class AddImageRequest(BaseModel):
    image_base64: str = Field(..., description="图片 Base64（不含 data URI 前缀）")
    caption: str | None = Field(None, description="图片描述（不填则自动调用 Qwen-VL 生成）")
    source: str = Field("", description="来源标识")
    metadata: dict = Field(default_factory=dict, description="附加元数据")


class KnowledgeAddResponse(BaseModel):
    ids: list[str]
    message: str


class KnowledgeSearchResponse(BaseModel):
    results: list[dict]
    total: int


# ──────────────────────────── Agent 对话端点 ────────────────────────────

@router.post("/chat", response_model=AgentChatResponse, summary="Agent 纯文本对话")
async def agent_chat(req: AgentChatRequest):
    """
    与 LangGraph ReAct Agent 进行对话（纯文本）。
    Agent 会根据问题自动决策是否调用 RAG 检索、图像生成等工具。
    同一 thread_id 的请求共享对话历史，实现多轮对话。
    """
    try:
        result = await rag_agent.run_agent(
            message=req.message,
            thread_id=req.thread_id,
        )
    except Exception as e:
        logger.exception("Agent 推理失败")
        raise HTTPException(500, f"Agent 调用失败: {e}") from e

    return AgentChatResponse(
        answer=result["answer"],
        tool_calls=result["tool_calls"],
        model=result["model"],
        thinking=result.get("thinking", ""),
        thread_id=req.thread_id,
    )


@router.post(
    "/multimodal-chat",
    response_model=AgentChatResponse,
    summary="Agent 图文多模态对话",
)
async def agent_multimodal_chat(req: AgentMultimodalChatRequest):
    """
    与 Agent 进行多模态对话，支持同时上传图片和文字。
    Agent 会根据图片内容和问题自动选择合适的工具处理。
    """
    try:
        result = await rag_agent.run_agent(
            message=req.message,
            image_base64=req.image_base64,
            thread_id=req.thread_id,
        )
    except Exception as e:
        logger.exception("多模态 Agent 推理失败")
        raise HTTPException(500, f"Agent 调用失败: {e}") from e

    return AgentChatResponse(
        answer=result["answer"],
        tool_calls=result["tool_calls"],
        model=result["model"],
        thinking=result.get("thinking", ""),
        thread_id=req.thread_id,
    )


# ──────────────────────────── 纯 RAG 问答端点 ────────────────────────────

@router.post("/rag/query", response_model=RagQueryResponse, summary="纯 RAG 检索问答")
async def rag_query(req: RagQueryRequest):
    """
    不经过 Agent 工具调用，直接执行 RAG 检索 + deepseek-r1:8b 综合回答。
    比 Agent 响应更快，适合纯知识查询场景。
    """
    try:
        result = await rag_agent.run_rag_query(query=req.query, k=req.k)
    except Exception as e:
        logger.exception("RAG 查询失败")
        raise HTTPException(500, f"RAG 查询失败: {e}") from e

    return RagQueryResponse(
        answer=result["answer"],
        context=result.get("context", ""),
        retrieved_count=result.get("retrieved_count", 0),
        model=result["model"],
    )


# ──────────────────────────── 知识库管理端点 ────────────────────────────

@router.post(
    "/knowledge/add-text",
    response_model=KnowledgeAddResponse,
    summary="向知识库添加文本",
)
async def add_text_to_kb(req: AddTextRequest):
    """
    向多模态知识库添加文本文档。
    文本会被 Ollama nomic-embed-text 模型编码为向量并存入 ChromaDB。
    """
    try:
        ids = kb.add_text(
            text=req.text,
            source=req.source,
            metadata=req.metadata or None,
        )
    except Exception as e:
        logger.exception("添加文本失败")
        raise HTTPException(500, f"添加文本到知识库失败: {e}") from e

    return KnowledgeAddResponse(ids=ids, message=f"成功添加 {len(ids)} 条文本文档")


@router.post(
    "/knowledge/add-image",
    response_model=KnowledgeAddResponse,
    summary="向知识库添加图片",
)
async def add_image_to_kb(req: AddImageRequest):
    """
    向多模态知识库添加图片。
    若不提供 caption，会自动调用 Qwen-VL 生成图片描述作为检索文本。
    """
    try:
        ids = await kb.add_image(
            image_base64=req.image_base64,
            caption=req.caption,
            source=req.source,
            metadata=req.metadata or None,
        )
    except Exception as e:
        logger.exception("添加图片失败")
        raise HTTPException(500, f"添加图片到知识库失败: {e}") from e

    return KnowledgeAddResponse(ids=ids, message=f"成功添加 {len(ids)} 条图片文档")


@router.get(
    "/knowledge/search",
    response_model=KnowledgeSearchResponse,
    summary="检索知识库",
)
async def search_knowledge(query: str, k: int = 4):
    """语义检索知识库，返回最相关的文档及其元数据"""
    try:
        docs_with_scores = kb.search_with_score(query, k=k)
    except Exception as e:
        logger.exception("知识库检索失败")
        raise HTTPException(500, f"检索失败: {e}") from e

    results = []
    for doc, score in docs_with_scores:
        results.append({
            "content": doc.page_content,
            "metadata": doc.metadata,
            "score": round(float(score), 4),
        })

    return KnowledgeSearchResponse(results=results, total=len(results))


@router.get(
    "/knowledge/stats",
    summary="获取知识库统计信息",
)
async def knowledge_stats():
    """返回知识库当前文档总数和集合信息"""
    try:
        stats = kb.get_stats()
    except Exception as e:
        raise HTTPException(500, f"获取统计信息失败: {e}") from e
    return stats


@router.delete(
    "/knowledge/delete",
    summary="删除知识库文档",
)
async def delete_knowledge(ids: list[str]):
    """按文档 ID 批量删除知识库中的文档"""
    if not ids:
        raise HTTPException(400, "请提供至少一个文档 ID")
    try:
        kb.delete_by_ids(ids)
    except Exception as e:
        raise HTTPException(500, f"删除失败: {e}") from e
    return {"message": f"成功删除 {len(ids)} 条文档", "deleted_ids": ids}
