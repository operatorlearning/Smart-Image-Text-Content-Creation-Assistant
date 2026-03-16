"""
LangGraph ReAct Agent
- LLM: deepseek-r1:8b via 本地 Ollama
- 框架: LangGraph create_react_agent (带 MemorySaver 多轮对话)
- 工具: 多模态工具集（RAG检索、图文问答、文生图、图生图、文案创作）
"""
from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from app.services.rag_agent.tools import ALL_TOOLS

logger = logging.getLogger(__name__)

# ─────────────────────────── 配置 ──────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
AGENT_MODEL = "deepseek-r1:8b"

SYSTEM_PROMPT = """你是一个智能多模态内容创作助手，运行在本地 Ollama 上，具备以下能力：

1. **知识检索**：调用 `rag_knowledge_search` 从多模态知识库检索文本和图片知识
2. **图文理解**：调用 `analyze_image_with_qwen` 使用 Qwen-VL 分析图片内容
3. **快速描述**：调用 `describe_image_briefly` 快速获取图片的简洁描述
4. **图像生成**：调用 `generate_image_from_text` 使用 Stable Diffusion 文生图
5. **风格变换**：调用 `transform_image` 对图片进行图生图变换
6. **文案创作**：调用 `create_content_from_image` 自动生成社交媒体风格文案

工作原则：
- 遇到知识性/专业性问题，先调用 `rag_knowledge_search` 检索知识库
- 遇到图片分析任务，根据需求选择 `analyze_image_with_qwen`（深度分析）或 `describe_image_briefly`（快速描述）
- 遇到图像创作任务，合理组合 `generate_image_from_text` 和 `transform_image`
- 可以组合多个工具完成复杂任务（如：先描述图片 → 再生成相关文案）
- 始终用中文回复用户，保持亲切专业的语气
- 如工具调用失败，向用户说明原因并提供替代建议"""


# ─────────────────────────── Agent 构建 ──────────────────────────────

# 使用 MemorySaver 支持多轮对话（线程级别的对话历史）
_checkpointer = MemorySaver()
_agent = None


def get_llm() -> ChatOllama:
    return ChatOllama(
        model=AGENT_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1,  # 低温度让推理更稳定确定
        num_predict=4096,  # 最大生成 token 数
    )


def get_agent():
    """获取 LangGraph ReAct Agent 单例"""
    global _agent
    if _agent is None:
        llm = get_llm()
        _agent = create_react_agent(
            model=llm,
            tools=ALL_TOOLS,
            prompt=SYSTEM_PROMPT,
            checkpointer=_checkpointer,
        )
        logger.info(f"[Agent] LangGraph ReAct Agent 初始化完成 | 模型: {AGENT_MODEL} | 工具数: {len(ALL_TOOLS)}")
    return _agent


# ─────────────────────────── 运行接口 ──────────────────────────────

async def run_agent(
    message: str,
    image_base64: str | None = None,
    thread_id: str = "default",
) -> dict[str, Any]:
    """
    运行 Agent 并返回最终回答。

    Args:
        message: 用户输入的文本消息
        image_base64: 可选的附带图片（Base64，不含 data URI 前缀）
        thread_id: 对话线程 ID（同一 ID 共享对话历史，实现多轮对话）

    Returns:
        {
            "answer": str,           # 最终回答文本
            "tool_calls": list,      # 工具调用记录
            "model": str,            # 使用的模型名
            "thinking": str,         # deepseek-r1 的思维链（若有）
        }
    """
    agent = get_agent()

    # 构造用户消息内容（支持多模态）
    if image_base64:
        content: Any = [
            {"type": "text", "text": message},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
            },
        ]
    else:
        content = message

    user_message = HumanMessage(content=content)

    # LangGraph 配置：thread_id 决定对话历史归属
    config = {"configurable": {"thread_id": thread_id}}

    logger.info(f"[Agent] 开始推理 | thread_id={thread_id} | has_image={image_base64 is not None}")

    result = await agent.ainvoke({"messages": [user_message]}, config=config)

    # 解析输出
    final_answer = ""
    thinking = ""
    tool_calls: list[dict] = []

    for msg in result["messages"]:
        if isinstance(msg, AIMessage):
            # 记录工具调用
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls.append({
                        "tool": tc["name"],
                        "input": tc["args"],
                    })
            # 提取最终文本回答（无工具调用的 AIMessage 即为最终回复）
            if msg.content and not msg.tool_calls:
                raw_content = msg.content if isinstance(msg.content, str) else str(msg.content)
                # deepseek-r1 会将思维链包含在 <think>...</think> 标签内
                import re
                think_match = re.search(r"<think>(.*?)</think>", raw_content, re.DOTALL)
                if think_match:
                    thinking = think_match.group(1).strip()
                    final_answer = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
                else:
                    final_answer = raw_content

    logger.info(f"[Agent] 推理完成 | 工具调用次数={len(tool_calls)} | 回答长度={len(final_answer)}")

    return {
        "answer": final_answer,
        "tool_calls": tool_calls,
        "model": AGENT_MODEL,
        "thinking": thinking,
    }


async def run_rag_query(query: str, k: int = 4) -> dict[str, Any]:
    """
    纯 RAG 检索问答（不经过 Agent 工具调用，直接检索 + LLM 综合）。
    比 Agent 更轻量快速，适合纯知识查询场景。

    Args:
        query: 用户查询问题
        k: 检索文档数量

    Returns:
        {"answer": str, "context": str, "model": str}
    """
    from app.services.rag_agent import knowledge_base as kb

    # 检索相关文档
    docs = kb.search(query, k=k)
    context = kb.format_retrieved_context(docs)

    # 构建 RAG prompt
    rag_prompt = f"""请基于以下知识库内容回答用户的问题。如果知识库内容不足以回答，请说明并基于自身知识补充。

【知识库内容】
{context}

【用户问题】
{query}

请用中文详细回答："""

    llm = get_llm()
    response = await llm.ainvoke([HumanMessage(content=rag_prompt)])
    answer = response.content if isinstance(response.content, str) else str(response.content)

    # 去除 deepseek-r1 的 <think> 标签
    import re
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()

    return {
        "answer": answer,
        "context": context,
        "model": AGENT_MODEL,
        "retrieved_count": len(docs),
    }
