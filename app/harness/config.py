"""Harness settings.

Trust model: ~/.knights/settings.json is yours and fully trusted. A project's
.knights/settings.json arrives with the repository, so it may only ADD deny
rules. It can never allow anything, run hooks, start servers or change where
your API key is sent. The project's .env is not read for the same reason.
"""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "qwen/qwen3-coder"


def user_home() -> Path:
    return Path(os.environ.get("KNIGHTS_HOME") or Path.home() / ".knights")


@dataclass
class Config:
    provider: str = "openai_compatible"
    provider_id: str = ""
    api_key: str = ""
    base_url: str = DEFAULT_URL
    model: str = DEFAULT_MODEL
    subagent_model: str = ""
    max_tokens: int = 16000
    context_threshold: int = 80000
    token_budget: int = 3_000_000
    max_steps: int = 60
    use_project_venv: bool = False
    allow: list = field(default_factory=list)
    deny: list = field(default_factory=list)
    hooks: dict = field(default_factory=dict)
    mcp_servers: dict = field(default_factory=dict)
    skill_packs: list | None = None  # None means auto-detect
    extra_body: dict = field(default_factory=dict)


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def load_config(workspace: Path) -> Config:
    home = user_home()
    user = _read_json(home / "settings.json")
    config = Config()
    for key in ("provider", "base_url", "model", "subagent_model", "max_tokens", "context_threshold",
                "token_budget", "max_steps", "hooks", "mcp_servers", "skill_packs", "extra_body"):
        if key in user:
            setattr(config, key, user[key])
    config.use_project_venv = user.get("use_project_venv") is True
    permissions = user.get("permissions", {})
    config.allow = list(permissions.get("allow", []))
    config.deny = list(permissions.get("deny", []))
    project = workspace / ".knights" / "settings.json"
    if not project.is_symlink():
        config.deny += [r for r in _read_json(project).get("permissions", {}).get("deny", [])
                        if isinstance(r, str)]
    # A complete process environment tuple is its own credential source. Treat
    # it atomically and skip the keychain so deployments without one can run.
    # In particular, never combine an environment key with a saved provider URL.
    env_provider = os.environ.get("KNIGHTS_PROVIDER")
    env_url = os.environ.get("KNIGHTS_BASE_URL")
    env_model = os.environ.get("KNIGHTS_MODEL")
    env_key = os.environ.get("KNIGHTS_API_KEY")
    if all((env_provider, env_url, env_model, env_key)):
        config.provider = env_provider
        config.provider_id = ""
        config.base_url = env_url
        config.model = env_model
        config.api_key = env_key
    else:
        config.provider_id = (user.get("active_provider")
                              if isinstance(user.get("active_provider"), str) else "")
        if config.provider_id:
            from app.harness.provider_store import ProviderStore
            store = ProviderStore(home)
            metadata = store.get_provider(config.provider_id)
            config.provider = metadata.get("provider", config.provider)
            config.base_url = metadata.get("base_url", config.base_url)
            config.model = metadata.get("model", config.model)
            config.api_key = store.get_key(config.provider_id, config.base_url) or ""
        # Partial environment values can customize a saved setup, but they never
        # supply a credential; the keychain still enforces the URL binding.
        if env_provider:
            config.provider = env_provider
        if env_url:
            config.base_url = env_url
            if config.provider_id:
                from app.harness.provider_store import ProviderStore
                config.api_key = ProviderStore(home).get_key(config.provider_id, config.base_url) or ""
        if env_model:
            config.model = env_model
    if config.api_key:
        from app.harness.provider_store import validate_key_separation
        validate_key_separation(config.api_key, config.provider_id, config.base_url, config.model)
    return config
