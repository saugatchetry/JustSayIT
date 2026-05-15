from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # LM Studio
    lm_studio_base_url: str = "http://localhost:1234/v1"
    lm_studio_model: str = "qwen3-14b"
    lm_studio_timeout: int = 60

    # Whisper (faster-whisper)
    whisper_model: str = "large-v3-turbo"
    whisper_device: str = "cuda"
    whisper_compute_type: str = "float16"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # Feature flags
    llm_enhancement_enabled: bool = True

    # Audit logging
    audit_log_file: str = "logs/audit.jsonl"


settings = Settings()
