"""
Gradio 前端界面 - 智能图文内容创作助手
四大功能：图文问答 | 文生图 | 图生图 | 内容创作
"""
from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path

import gradio as gr
import httpx
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────── 配置 ────────────────────────────
API_BASE = os.getenv("API_BASE", "http://localhost:8002")
TIMEOUT = 300  # 图像生成可能较慢


# ──────────────────────────── 工具函数 ────────────────────────────
def pil_to_base64(pil_img) -> str:
    """PIL Image → Base64 字符串"""
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def base64_to_pil(b64: str):
    """Base64 → PIL Image"""
    from PIL import Image
    data = base64.b64decode(b64)
    return Image.open(io.BytesIO(data))


def api_post(endpoint: str, payload: dict):
    """同步 POST 请求到 FastAPI 后端"""
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            resp = client.post(f"{API_BASE}{endpoint}", json=payload)
            resp.raise_for_status()
            return resp.json(), None
    except httpx.HTTPStatusError as e:
        return None, f"API 错误 {e.response.status_code}: {e.response.text}"
    except Exception as e:
        return None, f"请求失败: {e}"


# ──────────────────────────── Tab 1：图文问答 ────────────────────────────
def chat_fn(image, question, history_state):
    """单次非流式图文问答"""
    if not question.strip():
        return history_state, history_state, "请输入问题"

    # 图片处理
    img_b64 = None
    if image is not None:
        img_b64 = pil_to_base64(image)

    # 构造历史（OpenAI 格式）
    messages = []
    for user_msg, assistant_msg in history_state:
        messages.append({"role": "user", "content": user_msg})
        if assistant_msg:
            messages.append({"role": "assistant", "content": assistant_msg})

    payload = {
        "question": question,
        "image_base64": img_b64,
        "history": messages,
    }

    data, err = api_post("/api/chat/", payload)
    if err:
        answer = f"❌ {err}"
    else:
        answer = data.get("answer", "（无回复）")

    new_history = history_state + [(question, answer)]
    return new_history, new_history, ""


def clear_chat():
    return [], [], ""


# ──────────────────────────── Tab 2：文生图 ────────────────────────────
def text2image_fn(prompt, negative_prompt, width, height, steps, guidance, seed_str):
    if not prompt.strip():
        return None, "❌ 请输入图像描述"

    seed = int(seed_str) if seed_str.strip().isdigit() else None
    payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": int(width),
        "height": int(height),
        "num_inference_steps": int(steps),
        "guidance_scale": float(guidance),
        "seed": seed,
    }
    data, err = api_post("/api/generate/text2image", payload)
    if err:
        return None, f"❌ {err}"

    img = base64_to_pil(data["image_base64"])
    info = f"✅ 生成完成 | seed={data['seed']} | 耗时 {data['elapsed_seconds']}s"
    return img, info


# ──────────────────────────── Tab 3：图生图 ────────────────────────────
def image2image_fn(image, prompt, negative_prompt, strength, steps, guidance, seed_str):
    if image is None:
        return None, "❌ 请上传源图片"
    if not prompt.strip():
        return None, "❌ 请输入目标描述"

    seed = int(seed_str) if seed_str.strip().isdigit() else None
    payload = {
        "prompt": prompt,
        "image_base64": pil_to_base64(image),
        "negative_prompt": negative_prompt,
        "strength": float(strength),
        "num_inference_steps": int(steps),
        "guidance_scale": float(guidance),
        "seed": seed,
    }
    data, err = api_post("/api/generate/image2image", payload)
    if err:
        return None, f"❌ {err}"

    img = base64_to_pil(data["image_base64"])
    info = f"✅ 生成完成 | seed={data['seed']} | 耗时 {data['elapsed_seconds']}s"
    return img, info


# ──────────────────────────── Tab 4：内容创作 ────────────────────────────
def create_content_fn(image, style, extra_req, language):
    if image is None:
        return "❌ 请上传图片", "", ""

    payload = {
        "image_base64": pil_to_base64(image),
        "style": style,
        "extra_requirements": extra_req,
        "language": language,
    }
    data, err = api_post("/api/create/copywriting", payload)
    if err:
        return f"❌ {err}", "", ""

    title = data.get("title", "")
    body = data.get("body", "")
    tags = " ".join(f"#{t}" for t in data.get("tags", []))
    return title, body, tags


# ──────────────────────────── 界面布局 ────────────────────────────
with gr.Blocks(
    title="智能图文内容创作助手",
    theme=gr.themes.Soft(primary_hue="blue"),
    css=".output-info { color: #666; font-size: 0.85em; }",
) as demo:
    gr.Markdown(
        """
        # 🎨 智能图文内容创作助手
        > **多模态 AI 应用** | Powered by Qwen-VL × Stable Diffusion × HuggingFace Diffusers
        """
    )

    with gr.Tabs():
        # ═══════════════ Tab 1：图文问答 ═══════════════
        with gr.Tab("💬 图文问答"):
            gr.Markdown("上传图片并提问，支持多轮对话（上下文记忆）")
            with gr.Row():
                with gr.Column(scale=1):
                    chat_image = gr.Image(label="上传图片（可选）", type="pil", height=300)
                    chat_question = gr.Textbox(
                        label="输入问题",
                        placeholder="例：这张图里有什么？帮我描述一下...",
                        lines=3,
                    )
                    with gr.Row():
                        chat_btn = gr.Button("发送 ▶", variant="primary")
                        clear_btn = gr.Button("清空对话 🗑")

                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(label="对话记录", height=450, bubble_full_width=False)

            chat_history_state = gr.State([])

            chat_btn.click(
                fn=chat_fn,
                inputs=[chat_image, chat_question, chat_history_state],
                outputs=[chatbot, chat_history_state, chat_question],
            )
            chat_question.submit(
                fn=chat_fn,
                inputs=[chat_image, chat_question, chat_history_state],
                outputs=[chatbot, chat_history_state, chat_question],
            )
            clear_btn.click(fn=clear_chat, outputs=[chatbot, chat_history_state, chat_question])

        # ═══════════════ Tab 2：文生图 ═══════════════
        with gr.Tab("🖼 文生图"):
            gr.Markdown("输入英文描述，使用 Stable Diffusion 生成图片")
            with gr.Row():
                with gr.Column(scale=1):
                    t2i_prompt = gr.Textbox(
                        label="图像描述（推荐英文）",
                        placeholder="A futuristic city at night, neon lights, cyberpunk style, 4k",
                        lines=4,
                    )
                    t2i_neg = gr.Textbox(
                        label="负面提示词（不希望出现的内容）",
                        placeholder="blurry, low quality, distorted, ugly",
                        lines=2,
                    )
                    with gr.Row():
                        t2i_w = gr.Slider(256, 768, value=512, step=64, label="宽度")
                        t2i_h = gr.Slider(256, 768, value=512, step=64, label="高度")
                    with gr.Row():
                        t2i_steps = gr.Slider(5, 50, value=20, step=1, label="推理步数")
                        t2i_guidance = gr.Slider(1.0, 20.0, value=7.5, step=0.5, label="引导系数")
                    t2i_seed = gr.Textbox(label="随机种子（留空则随机）", placeholder="42")
                    t2i_btn = gr.Button("生成图片 🎨", variant="primary")

                with gr.Column(scale=1):
                    t2i_output = gr.Image(label="生成结果", height=400)
                    t2i_info = gr.Textbox(label="生成信息", interactive=False, elem_classes="output-info")

            t2i_btn.click(
                fn=text2image_fn,
                inputs=[t2i_prompt, t2i_neg, t2i_w, t2i_h, t2i_steps, t2i_guidance, t2i_seed],
                outputs=[t2i_output, t2i_info],
            )

        # ═══════════════ Tab 3：图生图 ═══════════════
        with gr.Tab("🔄 图生图"):
            gr.Markdown("上传图片，描述目标效果，AI 进行风格变换")
            with gr.Row():
                with gr.Column(scale=1):
                    i2i_image = gr.Image(label="上传源图片", type="pil", height=250)
                    i2i_prompt = gr.Textbox(
                        label="目标描述（推荐英文）",
                        placeholder="Same scene but in cartoon style, vibrant colors",
                        lines=3,
                    )
                    i2i_neg = gr.Textbox(
                        label="负面提示词",
                        placeholder="blurry, low quality",
                        lines=2,
                    )
                    i2i_strength = gr.Slider(0.1, 1.0, value=0.75, step=0.05, label="变化强度（0=接近原图，1=完全重生）")
                    with gr.Row():
                        i2i_steps = gr.Slider(5, 50, value=20, step=1, label="推理步数")
                        i2i_guidance = gr.Slider(1.0, 20.0, value=7.5, step=0.5, label="引导系数")
                    i2i_seed = gr.Textbox(label="随机种子（留空则随机）", placeholder="42")
                    i2i_btn = gr.Button("生成 🔄", variant="primary")

                with gr.Column(scale=1):
                    i2i_output = gr.Image(label="生成结果", height=400)
                    i2i_info = gr.Textbox(label="生成信息", interactive=False, elem_classes="output-info")

            i2i_btn.click(
                fn=image2image_fn,
                inputs=[i2i_image, i2i_prompt, i2i_neg, i2i_strength, i2i_steps, i2i_guidance, i2i_seed],
                outputs=[i2i_output, i2i_info],
            )

        # ═══════════════ Tab 4：内容创作 ═══════════════
        with gr.Tab("✍ 内容创作"):
            gr.Markdown("上传图片，一键生成平台文案（小红书 / 朋友圈 / 产品介绍等）")
            with gr.Row():
                with gr.Column(scale=1):
                    cc_image = gr.Image(label="上传图片", type="pil", height=320)
                    cc_style = gr.Dropdown(
                        choices=["小红书", "朋友圈", "微博", "产品介绍", "旅游日记", "公众号推文", "抖音文案"],
                        value="小红书",
                        label="文案风格",
                    )
                    cc_extra = gr.Textbox(
                        label="额外要求（可选）",
                        placeholder="例：字数不超过 200 字，包含关键词：夏日、清凉",
                        lines=2,
                    )
                    cc_lang = gr.Radio(["zh", "en"], value="zh", label="输出语言")
                    cc_btn = gr.Button("生成文案 ✍", variant="primary")

                with gr.Column(scale=1):
                    cc_title = gr.Textbox(label="📌 标题", lines=2, interactive=False)
                    cc_body = gr.Textbox(label="📝 正文", lines=10, interactive=False)
                    cc_tags = gr.Textbox(label="🏷 标签", lines=2, interactive=False)

            cc_btn.click(
                fn=create_content_fn,
                inputs=[cc_image, cc_style, cc_extra, cc_lang],
                outputs=[cc_title, cc_body, cc_tags],
            )

    gr.Markdown(
        """
        ---
        💡 **使用说明**：
        - 首次使用文生图/图生图时，系统会自动下载 Stable Diffusion 模型（约 2-5 GB），请耐心等待
        - CPU 推理较慢（约 3-10 分钟/张），建议使用 GPU 环境（几秒到几十秒）
        - 图文问答和内容创作调用云端 Qwen-VL API，响应较快
        """
    )


if __name__ == "__main__":
    demo.launch(
        server_name=os.getenv("GRADIO_HOST", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_PORT", "7860")),
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
        show_api=False,
    )
