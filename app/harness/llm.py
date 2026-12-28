"""Backward-compatible names for the default OpenAI-compatible adapter."""
from app.harness.providers import OpenAICompatibleChatAdapter, RETRY_STATUS, create_provider


class ModelClient(OpenAICompatibleChatAdapter):
    """Legacy class name retained for existing callers and tests."""


__all__ = ["ModelClient", "OpenAICompatibleChatAdapter", "RETRY_STATUS", "create_provider"]
