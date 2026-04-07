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


class BudgetExceededError(Exception):
    pass


class OpenRouterClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        token_budget: Optional[int] = None,
    ):
        self.api_key = api_key or settings.openrouter_api_key
        self.token_budget = token_budget or settings.token_budget
        self.tokens_used = 0
        self._lock = asyncio.Lock()

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": settings.app_referer,
            "X-Title": settings.app_title,
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=180.0)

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

        resp = await self._client.post(
            settings.openrouter_base_url,
            headers=self.headers,
            json=payload,
        )

        if resp.status_code == 429:
            resp.raise_for_status()  # triggers tenacity retry

        resp.raise_for_status()
        data = resp.json()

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
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        async with self._client.stream(
            "POST",
            settings.openrouter_base_url,
            headers=self.headers,
            json=payload,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("data: ") and line[6:] != "[DONE]":
                    try:
                        chunk = json.loads(line[6:])
                        delta = chunk["choices"][0]["delta"].get("content", "")
                        if delta:
                            yield delta
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue

    async def close(self):
        await self._client.aclose()

    @property
    def budget_remaining(self) -> int:
        return max(0, self.token_budget - self.tokens_used)

    @property
    def budget_pct(self) -> float:
        return self.tokens_used / self.token_budget
