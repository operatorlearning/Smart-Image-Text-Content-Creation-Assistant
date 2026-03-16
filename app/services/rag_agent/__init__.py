"""
RAG + Agent 模块
- LLM: deepseek-r1:8b via Ollama
- 框架: LangChain + LangGraph
- 知识库: ChromaDB (多模态 RAG)
- Agent: LangGraph ReAct Agent + 多模态工具集
"""
from app.services.rag_agent.agent import get_agent, run_agent
from app.services.rag_agent import knowledge_base

__all__ = ["get_agent", "run_agent", "knowledge_base"]
