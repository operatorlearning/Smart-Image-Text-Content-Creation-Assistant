"""
API 集成测试
运行：pytest tests/ -v
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from PIL import Image

# 确保项目根目录在 sys.path 中
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.main import app


# ──────────────────────────── Fixtures ────────────────────────────
@pytest.fixture
def sample_image_b64() -> str:
    """生成一个 64x64 的纯红色测试图片（Base64）"""
    img = Image.new("RGB", (64, 64), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def async_client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


# ──────────────────────────── 健康检查 ────────────────────────────
@pytest.mark.asyncio
async def test_health(async_client):
    async with async_client as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "qwen_model" in data


@pytest.mark.asyncio
async def test_root(async_client):
    async with async_client as client:
        resp = await client.get("/")
    assert resp.status_code == 200


# ──────────────────────────── 图文问答（Mock，避免真实 API 调用）────────────────────────────
@pytest.mark.asyncio
async def test_chat_no_image(async_client, monkeypatch):
    """测试纯文字问答路由（mock qwen_vl）"""
    from app.services import qwen_vl

    async def mock_chat(*args, **kwargs):
        return "这是一个测试回复", {"total_tokens": 10}

    monkeypatch.setattr(qwen_vl, "chat_with_image", mock_chat)

    payload = {"question": "你好，请介绍一下自己", "history": []}
    async with async_client as client:
        resp = await client.post("/api/chat/", json=payload)
    assert resp.status_code == 200
    assert resp.json()["answer"] == "这是一个测试回复"


@pytest.mark.asyncio
async def test_chat_with_image(async_client, sample_image_b64, monkeypatch):
    """测试图文问答路由（mock）"""
    from app.services import qwen_vl

    async def mock_chat(*args, **kwargs):
        return "图片里是一个红色方块", {}

    monkeypatch.setattr(qwen_vl, "chat_with_image", mock_chat)

    payload = {
        "question": "这张图片里有什么？",
        "image_base64": sample_image_b64,
    }
    async with async_client as client:
        resp = await client.post("/api/chat/", json=payload)
    assert resp.status_code == 200
    assert "红色" in resp.json()["answer"]


# ──────────────────────────── 内容创作 ────────────────────────────
@pytest.mark.asyncio
async def test_copywriting(async_client, sample_image_b64, monkeypatch):
    """测试文案生成（mock）"""
    from app.services import qwen_vl

    async def mock_content(*args, **kwargs):
        return {
            "title": "测试标题",
            "body": "测试正文内容",
            "tags": ["测试", "AI"],
            "model": "qwen-vl-plus",
        }

    monkeypatch.setattr(qwen_vl, "generate_content_from_image", mock_content)

    payload = {
        "image_base64": sample_image_b64,
        "style": "小红书",
        "extra_requirements": "",
        "language": "zh",
    }
    async with async_client as client:
        resp = await client.post("/api/create/copywriting", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["title"] == "测试标题"
    assert len(data["tags"]) == 2


# ──────────────────────────── 图像生成状态 ────────────────────────────
@pytest.mark.asyncio
async def test_generation_status(async_client):
    """测试图像生成状态接口"""
    async with async_client as client:
        resp = await client.get("/api/generate/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "sd_model" in data
    assert "loaded" in data


# ──────────────────────────── 参数校验 ────────────────────────────
@pytest.mark.asyncio
async def test_t2i_invalid_params(async_client):
    """宽度超出范围应返回 422"""
    payload = {"prompt": "test", "width": 9999}
    async with async_client as client:
        resp = await client.post("/api/generate/text2image", json=payload)
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_copywriting_no_image(async_client):
    """无图片应返回 400"""
    payload = {"style": "小红书", "extra_requirements": ""}
    async with async_client as client:
        resp = await client.post("/api/create/copywriting", json=payload)
    assert resp.status_code == 400
