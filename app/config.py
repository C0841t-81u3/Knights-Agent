from pydantic_settings import BaseSettings
from pydantic import Field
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
    web_token: str = Field(default="", validation_alias="KNIGHTS_WEB_TOKEN")
    web_allowed_hosts: str = Field(default="localhost,127.0.0.1,::1",
                                   validation_alias="KNIGHTS_WEB_ALLOWED_HOSTS")

    # Read deployment values from the process environment, never a project file.
    model_config = {"extra": "ignore", "protected_namespaces": ()}


settings = Settings()
