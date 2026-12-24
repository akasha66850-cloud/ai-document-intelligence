from pathlib import Path
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    max_upload_size_mb: int = 20
    data_dir: Path = Path("data")
    ocr_min_char_threshold: int = 50
    ocr_languages: str = "eng+tam"
    ocr_dpi: int = 300
    ocr_max_image_dim: int = 4096
    ocr_page_timeout_seconds: int = 30
    ocr_low_confidence_threshold: float = 60.0
    ocr_user_page_limit: int = 50
    tesseract_cmd: str | None = None
    embedding_model_name: str = "BAAI/bge-m3"
    embedding_batch_size: int = 32
    groq_api_key: SecretStr | None = None
    llm_model: str = "openai/gpt-oss-120b"
    groq_vision_model: str = "qwen/qwen3.8-27b"
    llm_temperature: float = 0.2
    llm_timeout_seconds: int = 30
    rag_top_k: int = 5
    rag_max_context_tokens: int = 3000
    conversation_max_exchanges: int = 4
    conversation_max_history_tokens: int = 1200
    host: str = "127.0.0.1"
    port: int = 8000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


settings = Settings()
