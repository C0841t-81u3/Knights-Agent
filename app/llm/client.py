import httpx
import json
import asyncio
from typing import AsyncIterator, Optional
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from app.config import settings
from app.harness.provider_store import normalize_base_url, redact_secret, validate_key_separation


def _redact_value(value, secret: str):
    if not secret:
        return value
    if isinstance(value, str):
        return redact_secret(value, secret)
    if isinstance(value, list):
        return [_redact_value(item, secret) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item, secret) for item in value)
    if isinstance(value, dict):
        return {_redact_value(key, secret): _redact_value(item, secret)
                for key, item in value.items()}
    return value


class BudgetExceededError(Exception):
    pass


class OpenRouterClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        token_budget: Optional[int] = None,
    ):
        self.api_key = api_key or settings.openrouter_api_key
        self.base_url = normalize_base_url(settings.openrouter_base_url)
        validate_key_separation(self.api_key, self.base_url)
        self.token_budget = token_budget or settings.token_budget
        self.tokens_used = 0
        self._lock = asyncio.Lock()

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": settings.app_referer,
            "X-Title": settings.app_title,
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=180.0, follow_redirects=False)

    def _check_model(self, model: str) -> None:
        validate_key_separation(self.api_key, model)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=3, max=60),
        retry=retry_if_exception_type(httpx.HTTPStatusError),
    )
    async def complete(
        self,
        model: str,
        messages: list,
        tools: Optional[list] = None,
        response_format: Optional[dict] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs,
    ) -> dict:
        self._check_model(model)
        async with self._lock:
            if self.tokens_used >= self.token_budget:
                raise BudgetExceededError(
                    f"Token budget exceeded: {self.tokens_used}/{self.token_budget}"
                )

        payload: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
        if response_format:
            payload["response_format"] = response_format
        payload.update(kwargs)
        payload = _redact_value(payload, self.api_key)

        resp = await self._client.post(
            self.base_url,
            headers=self.headers,
            json=payload,
        )

        if resp.status_code == 429:
            resp.raise_for_status()  # triggers tenacity retry
        if 300 <= resp.status_code < 400:
            raise RuntimeError("Provider redirected the request. Set the final HTTPS URL directly.")
        if resp.status_code >= 400:
            raise RuntimeError(f"Provider request failed (HTTP {resp.status_code}).")
        data = _redact_value(resp.json(), self.api_key)

        usage = data.get("usage", {})
        async with self._lock:
            self.tokens_used += usage.get("total_tokens", 0)

        return data

    async def stream(
        self,
        model: str,
        messages: list,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        self._check_model(model)
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        payload = _redact_value(payload, self.api_key)
        pending = []
        async with self._client.stream(
            "POST",
            self.base_url,
            headers=self.headers,
            json=payload,
        ) as resp:
            if 300 <= resp.status_code < 400:
                raise RuntimeError("Provider redirected the request. Set the final HTTPS URL directly.")
            if resp.status_code >= 400:
                raise RuntimeError(f"Provider request failed (HTTP {resp.status_code}).")
            async for line in resp.aiter_lines():
                if line.startswith("data: ") and line[6:] != "[DONE]":
                    try:
                        chunk = json.loads(line[6:])
                        delta = chunk["choices"][0]["delta"].get("content", "")
                        if delta:
                            if self.api_key:
                                pending.append(delta)
                            else:
                                yield delta
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue
        if self.api_key:
            text = redact_secret("".join(pending), self.api_key)
            if text:
                yield text

    async def close(self):
        await self._client.aclose()

    async def stream_chunks(self, model: str, messages: list, tools: list) -> AsyncIterator[dict]:
        """Stream raw chat chunks, including tool-call deltas."""
        self._check_model(model)
        async with self._lock:
            if self.tokens_used >= self.token_budget:
                raise BudgetExceededError("Token budget exceeded")
        payload = {
            "model": model, "messages": messages, "tools": tools,
            "stream": True, "stream_options": {"include_usage": True},
            "temperature": 0.3, "max_tokens": 4096,
        }
        payload = _redact_value(payload, self.api_key)
        async with self._client.stream(
            "POST", self.base_url, headers=self.headers, json=payload
        ) as resp:
            if 300 <= resp.status_code < 400:
                raise RuntimeError("Provider redirected the request. Set the final HTTPS URL directly.")
            if resp.status_code >= 400:
                raise RuntimeError(f"Provider request failed (HTTP {resp.status_code}).")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise RuntimeError(redact_secret(str(chunk["error"]), self.api_key))
                if usage := chunk.get("usage"):
                    async with self._lock:
                        self.tokens_used += usage.get("total_tokens", 0)
                yield _redact_value(chunk, self.api_key)

    @property
    def budget_remaining(self) -> int:
        return max(0, self.token_budget - self.tokens_used)

    @property
    def budget_pct(self) -> float:
        return self.tokens_used / self.token_budget
