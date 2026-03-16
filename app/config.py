"""
配置管理 - Configuration Management
使用 pydantic-settings 从环境变量加载配置
"""
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # Alibaba Cloud Bailian
    dashscope_api_key: str = Field(..., env="DASHSCOPE_API_KEY")
    dashscope_base_url: str = Field(
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        env="DASHSCOPE_BASE_URL",
    )
    qwen_vl_model: str = Field("qwen-vl-plus", env="QWEN_VL_MODEL")
    qwen_text_model: str = Field("qwen-turbo", env="QWEN_TEXT_MODEL")

    # Stable Diffusion (local via diffusers)
    sd_model_id: str = Field("stabilityai/stable-diffusion-2-1-base", env="SD_MODEL_ID")
    sd_device: str = Field("cpu", env="SD_DEVICE")
    sd_use_half: bool = Field(False, env="SD_USE_HALF")

    # Server
    api_host: str = Field("0.0.0.0", env="API_HOST")
    api_port: int = Field(8000, env="API_PORT")

    # Gradio
    gradio_host: str = Field("0.0.0.0", env="GRADIO_HOST")
    gradio_port: int = Field(7860, env="GRADIO_PORT")
    gradio_share: bool = Field(False, env="GRADIO_SHARE")

    # File upload
    upload_dir: str = Field("./temp_uploads", env="UPLOAD_DIR")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
