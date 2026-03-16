# 安装依赖
Write-Host "📦 安装 Python 依赖..." -ForegroundColor Cyan
pip install fastapi "uvicorn[standard]" openai "diffusers>=0.27.0" transformers accelerate `
    torch torchvision Pillow "gradio>=4.36.0" python-multipart `
    "pydantic-settings>=2.2.0" httpx python-dotenv aiofiles safetensors `
    pytest pytest-asyncio

Write-Host "✅ 依赖安装完成" -ForegroundColor Green
Write-Host ""
Write-Host "🚀 启动方式：" -ForegroundColor Yellow
Write-Host "  后端：uvicorn app.main:app --reload --port 8000"
Write-Host "  前端：python frontend/app.py"
Write-Host "  测试：pytest tests/ -v"
