"""Interactive, user-local provider setup for ``knights``."""
from __future__ import annotations

import asyncio
import getpass
from pathlib import Path
from typing import Callable

from app.harness.config import Config, user_home
from app.harness.providers import ProviderError, create_provider
from app.harness.provider_store import (
    ProviderStore,
    ProviderStoreError,
    redact_secret,
    validate_provider_id,
    validate_key_separation,
)

PROVIDER_TYPES = {
    "1": ("OpenAI Responses API", "openai_responses", "https://api.openai.com/v1/responses"),
    "2": ("Anthropic Messages API", "anthropic_messages", "https://api.anthropic.com/v1/messages"),
    "3": ("OpenAI-compatible chat", "openai_compatible", ""),
}
COMPAT_PRESETS = {
    "1": ("OpenRouter", "https://openrouter.ai/api/v1/chat/completions"),
    "2": ("Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"),
    "3": ("Ollama", "http://localhost:11434/v1/chat/completions"),
    "4": ("Custom gateway", ""),
}


def _safe_label(value: object, api_key: str = "") -> str:
    label = "".join(ch if ch.isprintable() else "?" for ch in str(value))
    return redact_secret(label, api_key)


def configure_provider(*, home: Path | None = None,
                       input_fn: Callable[[str], str] = input,
                       secret_fn: Callable[[str], str] = getpass.getpass,
                       output: Callable[[str], None] = print,
                       provider_factory: Callable = create_provider,
                       store_factory: Callable = ProviderStore) -> bool:
    """Prompt for a provider, discover/select a model, check it, and save it."""
    home = home or user_home()
    try:
        store = store_factory(home)
    except ProviderStoreError as exc:
        output(_safe_label(exc))
        return False
    output("Choose a provider adapter:")
    for key, (label, _, _) in PROVIDER_TYPES.items():
        output(f"  {key}. {label}")
    choice = input_fn("Provider [1-3]: ").strip()
    if choice not in PROVIDER_TYPES:
        output("Setup cancelled: choose 1, 2, or 3.")
        return False
    name, provider, default_url = PROVIDER_TYPES[choice]

    if provider == "openai_compatible":
        output("Choose a compatible endpoint:")
        for key, (label, _) in COMPAT_PRESETS.items():
            output(f"  {key}. {label}")
        preset = input_fn("Endpoint [1-4]: ").strip()
        if preset not in COMPAT_PRESETS:
            output("Setup cancelled: choose 1, 2, 3, or 4.")
            return False
        name, default_url = COMPAT_PRESETS[preset]
    default_id = "".join(ch.lower() if ch.isalnum() else "-" for ch in name).strip("-")
    provider_id = input_fn(f"Provider ID [{default_id}]: ").strip() or default_id
    try:
        provider_id = validate_provider_id(provider_id)
    except ProviderStoreError as exc:
        output(_safe_label(exc))
        return False
    base_url = input_fn(f"{name} endpoint URL [{default_url}]: ").strip() or default_url
    if not base_url:
        output("Setup cancelled: an endpoint URL is required.")
        return False

    key_hint = "API key (input hidden): " if provider != "openai_compatible" else (
        "API key (input hidden; leave blank for local no-auth endpoints): ")
    api_key = secret_fn(key_hint)
    if provider in {"openai_responses", "anthropic_messages"} and not api_key:
        output("Setup cancelled: this provider requires an API key.")
        return False
    try:
        validate_key_separation(api_key, provider_id, base_url, name)
    except ProviderStoreError as exc:
        output(_safe_label(exc))
        return False
    config = Config(provider=provider, base_url=base_url, api_key=api_key)
    try:
        client = provider_factory(config)
    except Exception as exc:
        output(_safe_label(exc, api_key))
        return False

    async def finish_setup() -> bool:
        try:
            try:
                models = await client.list_models()
            except ProviderError as exc:
                models = []
                output(f"Model discovery unavailable: {_safe_label(exc, api_key)}")
            if models:
                output("Available models:")
                visible = models[:80]
                for index, model_id in enumerate(visible, 1):
                    output(f"  {index}. {_safe_label(model_id, api_key)}")
                if len(models) > len(visible):
                    output(f"  Showing {len(visible)} of {len(models)} models; enter an ID to choose another.")
                selected = input_fn("Model number or exact model ID: ").strip()
                if selected.isdigit() and 1 <= int(selected) <= len(visible):
                    model = visible[int(selected) - 1]
                else:
                    model = selected
            else:
                model = input_fn("Enter the exact model ID: ").strip()
            if not model:
                output("Setup cancelled: a model ID is required.")
                return False

            check = input_fn("Send a short connection check? It may use provider credits [y/N]: ").strip().lower()
            if check in {"y", "yes"}:
                try:
                    await client.complete(model, [{"role": "user", "content": "Reply with OK."}],
                                          max_tokens=16)
                except ProviderError as exc:
                    output(f"Connection check failed: {_safe_label(exc, api_key)}")
                    if input_fn("Save these settings anyway? [y/N]: ").strip().lower() not in {"y", "yes"}:
                        return False
                else:
                    output("Connection check passed.")
            try:
                store.add(provider_id, provider, base_url, model, api_key, name=name)
            except ProviderStoreError as exc:
                output(_safe_label(exc, api_key))
                return False
            output("Provider settings and key saved. Run `knights` in a project to start.")
            return True
        finally:
            await client.close()

    return asyncio.run(finish_setup())
