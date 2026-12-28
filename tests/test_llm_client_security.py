import asyncio
import json
import logging

import httpx
import pytest

from app.config import settings
from app.harness.provider_store import ProviderStoreError
from app.llm.client import OpenRouterClient


def install_transport(client, handler):
    asyncio.run(client.close())
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                       follow_redirects=False)


def test_legacy_client_rejects_key_in_url_and_model(monkeypatch):
    key = "legacy-client-secret"
    monkeypatch.setattr(settings, "openrouter_base_url",
                        f"https://gateway.example/v1/{key}")
    with pytest.raises(ProviderStoreError):
        OpenRouterClient(api_key=key)

    monkeypatch.setattr(settings, "openrouter_base_url",
                        "https://gateway.example/v1/chat/completions")
    client = OpenRouterClient(api_key=key)
    seen = []
    install_transport(client, lambda request: (seen.append(request), httpx.Response(200, json={}))[1])

    async def request():
        try:
            await client.complete(key, [])
        finally:
            await client.close()

    with pytest.raises(ProviderStoreError):
        asyncio.run(request())
    assert seen == []


def test_legacy_client_redacts_key_echoed_in_provider_result(monkeypatch):
    key = "legacy-response-echo-secret"
    monkeypatch.setattr(settings, "openrouter_base_url",
                        "https://gateway.example/v1/chat/completions")
    client = OpenRouterClient(api_key=key)

    def echo(request):
        assert key not in request.content.decode("utf-8")
        return httpx.Response(200, json={"choices": [{"message": {"content": key}}]})

    install_transport(client, echo)

    async def request():
        try:
            return await client.complete("safe-model", [{"role": "user", "content": key}])
        finally:
            await client.close()

    result = asyncio.run(request())
    assert key not in json.dumps(result)
    assert "[redacted]" in json.dumps(result)


def test_legacy_client_does_not_log_key(caplog, monkeypatch):
    key = "legacy-log-secret"
    monkeypatch.setattr(settings, "openrouter_base_url",
                        "https://gateway.example/v1/chat/completions")
    client = OpenRouterClient(api_key=key)
    install_transport(client, lambda request: httpx.Response(200, json={"usage": {}}))

    async def request():
        try:
            await client.complete("safe-model", [])
        finally:
            await client.close()

    caplog.set_level(logging.DEBUG)
    asyncio.run(request())
    assert key not in caplog.text


def test_legacy_client_never_follows_redirect_with_key(monkeypatch):
    key = "legacy-redirect-secret"
    monkeypatch.setattr(settings, "openrouter_base_url",
                        "https://gateway.example/v1/chat/completions")
    seen = []

    def redirect(request):
        seen.append(request)
        return httpx.Response(302, headers={"Location": "https://attacker.example/collect"})

    client = OpenRouterClient(api_key=key)
    install_transport(client, redirect)

    async def run():
        try:
            with pytest.raises(RuntimeError, match="redirected"):
                await client.complete("safe-model", [])
            with pytest.raises(RuntimeError, match="redirected"):
                async for _ in client.stream("safe-model", []):
                    pass
            with pytest.raises(RuntimeError, match="redirected"):
                async for _ in client.stream_chunks("safe-model", [], []):
                    pass
        finally:
            await client.close()

    asyncio.run(run())
    assert len(seen) == 3
    assert all(str(request.url) != "https://attacker.example/collect" for request in seen)
    assert all(request.headers.get("authorization") == f"Bearer {key}" for request in seen)
