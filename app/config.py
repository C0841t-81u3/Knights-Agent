from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # OpenRouter
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1/chat/completions"
    app_referer: str = "https://github.com/your-org/knights-agent"
    app_title: str = "Knights-Agent"

    # Model tiers
    model_high: str = "qwen/qwen3-235b-a22b"
    model_medium: str = "qwen/qwen3-30b-a3b"
    model_low: str = "qwen/qwen3-8b"

    # Loop settings
    max_rounds: int = 6
    token_budget: int = 500_000
    sandbox_timeout: int = 60
    round_timeout: int = 300

    # Paths
    workspace_base: Path = Path("workspaces")
    memory_root: Path = Path("memory")

    # UI
    secret_key: str = "change-me-in-production"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()