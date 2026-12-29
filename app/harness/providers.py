"""Streaming provider interface and adapters for the interactive harness."""
from __future__ import annotations

import abc
import asyncio
import json
from typing import AsyncIterator, Protocol
from urllib.parse import urlsplit, urlunsplit

import httpx
from app.harness.provider_store import normalize_base_url, redact_secret, validate_key_separation

RETRY_STATUS = {408, 429, 500, 502, 503, 529}
RESPONSES_ENDPOINT = "/v1/responses"
ANTHROPIC_ENDPOINT = "/v1/messages"
CHAT_ENDPOINT = "/v1/chat/completions"


class ProviderError(RuntimeError):
    """Provider error that is safe to show without printing request secrets."""


class Provider(Protocol):
    async def stream_chunks(self, model: str, messages: list, tools: list) -> AsyncIterator[dict]: ...
    async def complete(self, model: str, messages: list, **kwargs) -> dict: ...
    async def list_models(self) -> list[str]: ...
    async def close(self) -> None: ...


def _endpoint_url(base_url: str, route: str) -> str:
    """Accept an API root or the full endpoint URL used in settings."""
    parsed = urlsplit(base_url)
    path = parsed.path.rstrip("/")
    full = route.rstrip("/")
    if path.endswith(full):
        endpoint_path = path
    elif full == CHAT_ENDPOINT and path.endswith("/chat/completions"):
        endpoint_path = path
    elif full.startswith("/v1/") and path.endswith("/v1"):
        endpoint_path = path + full[3:]
    elif full == CHAT_ENDPOINT and path.endswith("/v1beta/openai"):
        endpoint_path = path + "/chat/completions"
    elif path:
        endpoint_path = path + full
    else:
        endpoint_path = full
    return urlunsplit((parsed.scheme, parsed.netloc, endpoint_path, parsed.query, ""))


def _models_url(base_url: str, route: str) -> str:
    endpoint = urlsplit(_endpoint_url(base_url, route))
    path = endpoint.path.rstrip("/")
    # The configured base can include a gateway prefix such as /api/v1 or
    # /v1beta/openai. Remove only the operation suffix and retain that prefix.
    suffix = "/chat/completions" if route == CHAT_ENDPOINT else "/" + route.rsplit("/", 1)[-1]
    root = path[:-len(suffix)] if path.endswith(suffix) else path
    if not root:
        root = "/v1"
    model_path = root.rstrip("/") + "/models"
    return urlunsplit((endpoint.scheme, endpoint.netloc, model_path, endpoint.query, ""))


def _chunk(delta: dict | None = None, finish: str | None = None) -> dict:
    return {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


def _text_from_response(data: dict) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    pieces = []
    for item in data.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for block in item.get("content") or []:
            if isinstance(block, dict) and block.get("type") in {"output_text", "text"}:
                if isinstance(block.get("text"), str):
                    pieces.append(block["text"])
    return "".join(pieces)


def _models_from_payload(data: dict) -> list[str]:
    items = data.get("data")
    if not isinstance(items, list):
        items = data.get("models")
    if not isinstance(items, list):
        raise ProviderError("Provider returned an unsupported model-list response.")
    ids = []
    for item in items:
        if isinstance(item, str):
            ids.append(item)
        elif isinstance(item, dict):
            model_id = item.get("id") or item.get("name")
            if isinstance(model_id, str) and model_id:
                ids.append(model_id.removeprefix("models/"))
    return ids


class ProviderAdapter(abc.ABC):
    """Common HTTP lifecycle and safe error handling for provider adapters."""

    endpoint = ""
    model_cursor_param = "after"
    model_list_limit: int | None = None

    def __init__(self, config, transport=None, delay: float = 2.0):
        config.base_url = normalize_base_url(config.base_url)
        validate_key_separation(config.api_key, config.base_url)
        self.config = config
        self.delay = delay
        self.tokens_used = 0
        self.http = httpx.AsyncClient(
            headers={"Content-Type": "application/json", "X-Title": "Knights-Agent"},
            timeout=300,
            follow_redirects=False,
            transport=transport,
        )

    @property
    def request_url(self) -> str:
        return _endpoint_url(self.config.base_url, self.endpoint)

    @property
    def model_list_url(self) -> str:
        return _models_url(self.config.base_url, self.endpoint)

    def _headers(self) -> dict[str, str]:
        headers = {}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _check_budget(self) -> None:
        if self.tokens_used >= self.config.token_budget:
            raise ProviderError("Token budget for this run is used up (see token_budget).")

    def _check_model(self, model: str) -> None:
        validate_key_separation(self.config.api_key, model)

    def _http_error(self, response: httpx.Response) -> ProviderError:
        status = response.status_code
        if status in {401, 403}:
            detail = "Authentication failed; check the provider API key and access."
        elif status == 404:
            detail = "Endpoint or model not found; check the base URL and model ID."
        elif status == 429:
            detail = "Provider rate limit or quota reached."
        elif status == 400:
            detail = "Provider rejected the request; check model and tool support."
        else:
            detail = "Provider request failed."
        try:
            body = response.json()
        except (ValueError, json.JSONDecodeError):
            body = None
        message = None
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                message = error.get("message")
            elif isinstance(error, str):
                message = error
            if not isinstance(message, str):
                message = body.get("message")
        elif isinstance(body, str):
            message = body
        if not isinstance(message, str) or not message:
            if body is None and response.text:
                message = response.text
            else:
                message = ""
        message = " ".join("".join(char if char.isprintable() else " " for char in message).split())
        message = redact_secret(message, self.config.api_key)
        if len(message) > 240:
            message = message[:237] + "..."
        if message:
            detail += f": {message}"
        return ProviderError(f"{detail} (HTTP {status})")

    async def _post_json(self, payload: dict, *, headers: dict | None = None) -> dict:
        self._check_budget()
        for attempt in range(4):
            try:
                response = await self.http.post(self.request_url, json=payload,
                                                headers=headers or self._headers(),
                                                follow_redirects=False)
            except httpx.TransportError as exc:
                if attempt < 3:
                    await asyncio.sleep(self.delay * (2 ** attempt))
                    continue
                raise ProviderError("Could not connect to the provider endpoint.") from exc
            if response.status_code in RETRY_STATUS and attempt < 3:
                await asyncio.sleep(self.delay * (2 ** attempt))
                continue
            if 300 <= response.status_code < 400:
                raise ProviderError("Provider redirected the request. Set the final HTTPS URL directly.")
            if response.status_code >= 400:
                raise self._http_error(response)
            try:
                return response.json()
            except (ValueError, json.JSONDecodeError) as exc:
                raise ProviderError("Provider returned invalid JSON.") from exc
        raise ProviderError("Provider request failed after retries.")

    async def _get_models_page(self, cursor: str | None = None) -> dict:
        params = {"limit": self.model_list_limit} if self.model_list_limit else {}
        if cursor:
            params[self.model_cursor_param] = cursor
        try:
            response = await self.http.get(self.model_list_url, params=params,
                                           headers=self._headers(), follow_redirects=False)
        except httpx.TransportError as exc:
            raise ProviderError("Could not connect to the provider model-list endpoint.") from exc
        if 300 <= response.status_code < 400:
            raise ProviderError("Provider redirected the request. Set the final HTTPS URL directly.")
        if response.status_code >= 400:
            raise self._http_error(response)
        try:
            return response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise ProviderError("Provider returned invalid model-list JSON.") from exc

    async def list_models(self) -> list[str]:
        """Return model IDs; compatible paginated catalogs are read page by page."""
        data = await self._get_models_page()
        ids = _models_from_payload(data)
        # Anthropic's model catalog uses cursor pagination. Avoid assuming every
        # OpenAI-compatible gateway implements these optional fields.
        seen = set(ids)
        while data.get("has_more") and data.get("last_id"):
            data = await self._get_models_page(data["last_id"])
            page = _models_from_payload(data)
            ids.extend(model_id for model_id in page if model_id not in seen)
            seen.update(page)
        return ids

    async def _stream_events(self, payload: dict, *, headers: dict | None = None):
        self._check_budget()
        request_headers = headers or self._headers()
        for attempt in range(4):
            started = False
            try:
                async with self.http.stream("POST", self.request_url, json=payload,
                                            headers=request_headers, follow_redirects=False) as response:
                    if response.status_code in RETRY_STATUS and attempt < 3:
                        await response.aread()
                        await asyncio.sleep(self.delay * (2 ** attempt))
                        continue
                    if 300 <= response.status_code < 400:
                        raise ProviderError("Provider redirected the request. Set the final HTTPS URL directly.")
                    if response.status_code >= 400:
                        await response.aread()
                        raise self._http_error(response)
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw:
                            continue
                        if raw == "[DONE]":
                            return
                        try:
                            event = json.loads(raw)
                        except json.JSONDecodeError as exc:
                            raise ProviderError("Provider returned an invalid stream event.") from exc
                        started = True
                        yield event
                return
            except httpx.TransportError as exc:
                if started or attempt == 3:
                    raise ProviderError("Provider stream ended unexpectedly.") from exc
                await asyncio.sleep(self.delay * (2 ** attempt))

    async def close(self) -> None:
        await self.http.aclose()

    @abc.abstractmethod
    async def stream_chunks(self, model: str, messages: list, tools: list) -> AsyncIterator[dict]:
        raise NotImplementedError

    @abc.abstractmethod
    async def complete(self, model: str, messages: list, **kwargs) -> dict:
        raise NotImplementedError


class OpenAICompatibleChatAdapter(ProviderAdapter):
    """OpenAI Chat Completions adapter for Google, OpenRouter, Ollama and gateways."""

    endpoint = CHAT_ENDPOINT

    def _messages(self, messages: list) -> list:
        result = []
        for message in messages:
            item = {key: value for key, value in message.items()
                    if key in {"role", "content", "name", "tool_call_id", "tool_calls"}}
            if item.get("role") == "assistant" and isinstance(item.get("tool_calls"), list):
                calls = []
                for call in item["tool_calls"]:
                    calls.append({key: value for key, value in call.items()
                                  if key != "provider_data"})
                item["tool_calls"] = calls
            result.append(item)
        return result

    def _payload(self, model: str, messages: list, tools: list | None, stream: bool,
                 **kwargs) -> dict:
        self._check_model(model)
        payload = {"model": model, "messages": self._messages(messages),
                   **getattr(self.config, "extra_body", {})}
        if "api.openai.com" in self.request_url:
            payload["max_completion_tokens"] = self.config.max_tokens
        else:
            payload["max_tokens"] = self.config.max_tokens
        if tools:
            payload["tools"] = tools
        if stream:
            payload.update(stream=True, stream_options={"include_usage": True})
        payload.update(kwargs)
        return payload

    async def stream_chunks(self, model: str, messages: list, tools: list) -> AsyncIterator[dict]:
        payload = self._payload(model, messages, tools, True)
        async for event in self._stream_events(payload):
            if "error" in event:
                raise ProviderError("Provider returned a stream error.")
            usage = event.get("usage")
            if isinstance(usage, dict):
                self.tokens_used += usage.get("total_tokens", 0)
            yield event

    async def complete(self, model: str, messages: list, **kwargs) -> dict:
        data = await self._post_json(self._payload(model, messages, None, False, **kwargs))
        self.tokens_used += data.get("usage", {}).get("total_tokens", 0)
        return data


class OpenAIResponsesAdapter(ProviderAdapter):
    """OpenAI Responses API adapter with Responses-native tool history."""

    endpoint = RESPONSES_ENDPOINT
    model_list_limit = 100

    @staticmethod
    def _tools(tools: list | None) -> list:
        converted = []
        for tool in tools or []:
            fn = tool.get("function", {})
            item = {"type": "function", "name": fn.get("name", ""),
                    "parameters": fn.get("parameters", {"type": "object"})}
            for key in ("description", "strict"):
                if key in fn:
                    item[key] = fn[key]
            converted.append(item)
        return converted

    @staticmethod
    def _input(messages: list) -> tuple[str, list]:
        instructions, items = [], []
        for message in messages:
            role = message.get("role")
            if role == "system":
                if message.get("content"):
                    instructions.append(str(message["content"]))
            elif role == "assistant":
                stored = (message.get("provider_data") or {}).get("response_output")
                if isinstance(stored, list):
                    items.extend(stored)
                    continue
                if message.get("content"):
                    items.append({"role": "assistant", "content": message["content"]})
                for call in message.get("tool_calls") or []:
                    fn = call.get("function", {})
                    raw = (call.get("provider_data") or {}).get("response_item")
                    if isinstance(raw, dict):
                        item = dict(raw)
                        item["arguments"] = fn.get("arguments", item.get("arguments", "{}"))
                    else:
                        item = {"type": "function_call", "call_id": call.get("id", ""),
                                "name": fn.get("name", ""),
                                "arguments": fn.get("arguments", "{}")}
                    items.append(item)
            elif role == "tool":
                items.append({"type": "function_call_output",
                              "call_id": message.get("tool_call_id", ""),
                              "output": str(message.get("content", ""))})
            elif role in {"user", "developer"}:
                items.append({"role": role, "content": message.get("content", "")})
        return "\n\n".join(instructions), items

    def _payload(self, model: str, messages: list, tools: list | None, stream: bool,
                 **kwargs) -> dict:
        self._check_model(model)
        instructions, input_items = self._input(messages)
        if "max_tokens" in kwargs and "max_output_tokens" not in kwargs:
            kwargs["max_output_tokens"] = kwargs.pop("max_tokens")
        else:
            kwargs.pop("max_tokens", None)
        payload = {"model": model, "input": input_items,
                   "max_output_tokens": self.config.max_tokens,
                   **getattr(self.config, "extra_body", {})}
        if instructions:
            payload["instructions"] = instructions
        if tools:
            payload["tools"] = self._tools(tools)
        if stream:
            payload["stream"] = True
        payload.update(kwargs)
        return payload

    async def stream_chunks(self, model: str, messages: list, tools: list) -> AsyncIterator[dict]:
        payload = self._payload(model, messages, tools, True)
        call_started, argument_delta = set(), set()
        output_items: dict[int, dict] = {}
        finish = "stop"
        async for event in self._stream_events(payload):
            kind = event.get("type")
            if kind == "response.output_item.added":
                index = event.get("output_index", 0)
                item = event.get("item") or {}
                output_items[index] = item
                if item.get("type") == "function_call":
                    call_started.add(index)
                    yield _chunk({"tool_calls": [{"index": index,
                        "id": item.get("call_id") or item.get("id") or "",
                        "function": {"name": item.get("name", "")}}]})
            elif kind == "response.function_call_arguments.delta":
                index = event.get("output_index", 0)
                argument_delta.add(index)
                yield _chunk({"tool_calls": [{"index": index,
                    "function": {"arguments": event.get("delta", "")}}]})
            elif kind == "response.output_item.done":
                index = event.get("output_index", 0)
                item = event.get("item") or {}
                output_items[index] = item
                if item.get("type") == "function_call" and index not in call_started:
                    call_started.add(index)
                    yield _chunk({"tool_calls": [{"index": index,
                        "id": item.get("call_id") or item.get("id") or "",
                        "function": {"name": item.get("name", ""),
                                     "arguments": item.get("arguments", "")}}]})
                elif item.get("type") == "function_call" and index not in argument_delta:
                    # Some compatible servers omit argument delta events.
                    yield _chunk({"tool_calls": [{"index": index,
                        "function": {"arguments": item.get("arguments", "")}}]})
            elif kind == "response.output_text.delta":
                yield _chunk({"content": event.get("delta", "")})
            elif kind in {"response.failed", "error"}:
                raise ProviderError("OpenAI Responses API returned a stream error.")
            elif kind in {"response.completed", "response.incomplete"}:
                response = event.get("response") or {}
                items = response.get("output")
                if isinstance(items, list):
                    output_items = {i: item for i, item in enumerate(items)}
                if kind == "response.incomplete" or response.get("status") == "incomplete":
                    finish = "length"
                elif any(item.get("type") == "function_call"
                         for item in output_items.values() if isinstance(item, dict)):
                    finish = "tool_calls"
                self.tokens_used += (response.get("usage") or {}).get("total_tokens", 0)
                ordered = [output_items[i] for i in sorted(output_items)]
                yield _chunk({"provider_data": {"response_output": ordered}}, finish)
        # A stream without a terminal response must be treated as an error by Agent.

    async def complete(self, model: str, messages: list, **kwargs) -> dict:
        data = await self._post_json(self._payload(model, messages, None, False, **kwargs))
        self.tokens_used += (data.get("usage") or {}).get("total_tokens", 0)
        finish = "length" if data.get("status") == "incomplete" else "stop"
        return {"choices": [{"message": {"role": "assistant", "content": _text_from_response(data)},
                             "finish_reason": finish}], "usage": data.get("usage", {})}


class AnthropicMessagesAdapter(ProviderAdapter):
    """Anthropic Messages adapter that replays signed thinking blocks verbatim."""

    endpoint = ANTHROPIC_ENDPOINT
    model_cursor_param = "after_id"
    model_list_limit = 100
    api_version = "2026-10-21"

    def _headers(self) -> dict[str, str]:
        headers = {"anthropic-version": self.api_version}
        if self.config.api_key:
            headers["x-api-key"] = self.config.api_key
        return headers

    @staticmethod
    def _tools(tools: list | None) -> list:
        converted = []
        for tool in tools or []:
            fn = tool.get("function", {})
            converted.append({"name": fn.get("name", ""),
                              "description": fn.get("description", ""),
                              "input_schema": fn.get("parameters", {"type": "object"})})
        return converted

    @staticmethod
    def _messages(messages: list) -> tuple[str, list]:
        system, result, pending_results = [], [], []

        def flush_results():
            if pending_results:
                result.append({"role": "user", "content": list(pending_results)})
                pending_results.clear()

        for message in messages:
            role = message.get("role")
            if role == "system":
                if message.get("content"):
                    system.append(str(message["content"]))
            elif role == "tool":
                pending_results.append({"type": "tool_result",
                    "tool_use_id": message.get("tool_call_id", ""),
                    "content": str(message.get("content", ""))})
            elif role == "assistant":
                flush_results()
                stored = (message.get("provider_data") or {}).get("anthropic_content")
                if isinstance(stored, list):
                    content = stored
                else:
                    content = []
                    if message.get("content"):
                        content.append({"type": "text", "text": message["content"]})
                    for call in message.get("tool_calls") or []:
                        fn = call.get("function", {})
                        try:
                            arguments = json.loads(fn.get("arguments") or "{}")
                        except (TypeError, json.JSONDecodeError):
                            arguments = {}
                        content.append({"type": "tool_use", "id": call.get("id", ""),
                                        "name": fn.get("name", ""), "input": arguments})
                result.append({"role": "assistant", "content": content})
            elif role == "user":
                flush_results()
                result.append({"role": "user", "content": message.get("content", "")})
        flush_results()
        return "\n\n".join(system), result

    def _payload(self, model: str, messages: list, tools: list | None, stream: bool,
                 **kwargs) -> dict:
        self._check_model(model)
        system, turns = self._messages(messages)
        payload = {**getattr(self.config, "extra_body", {}), "model": model,
                   "max_tokens": self.config.max_tokens, "messages": turns}
        # Anthropic's automatic breakpoint follows the stable prefix as the
        # conversation grows, caching tools, system instructions, and history.
        payload.setdefault("cache_control", {"type": "ephemeral"})
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = self._tools(tools)
        if stream:
            payload["stream"] = True
        payload.update(kwargs)
        return payload

    async def stream_chunks(self, model: str, messages: list, tools: list) -> AsyncIterator[dict]:
        payload = self._payload(model, messages, tools, True)
        blocks: dict[int, dict] = {}
        tool_indices: dict[int, int] = {}
        tool_arguments: dict[int, str] = {}
        finish = "stop"
        async for event in self._stream_events(payload):
            kind = event.get("type")
            if kind == "message_start":
                self.tokens_used += ((event.get("message") or {}).get("usage") or {}).get(
                    "input_tokens", 0)
            elif kind == "content_block_start":
                index = event.get("index", 0)
                block = dict(event.get("content_block") or {})
                blocks[index] = block
                if block.get("type") == "tool_use":
                    call_index = len(tool_indices)
                    tool_indices[index] = call_index
                    yield _chunk({"tool_calls": [{"index": call_index,
                        "id": block.get("id", ""),
                        "function": {"name": block.get("name", "")}}]})
                elif block.get("type") == "text" and block.get("text"):
                    yield _chunk({"content": block["text"]})
            elif kind == "content_block_delta":
                index = event.get("index", 0)
                block = blocks.setdefault(index, {})
                delta = event.get("delta") or {}
                delta_type = delta.get("type")
                if delta_type == "text_delta":
                    block["text"] = block.get("text", "") + delta.get("text", "")
                    yield _chunk({"content": delta.get("text", "")})
                elif delta_type == "thinking_delta":
                    block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
                elif delta_type == "signature_delta":
                    block["signature"] = delta.get("signature", "")
                elif delta_type == "input_json_delta":
                    partial = delta.get("partial_json", "")
                    tool_arguments[index] = tool_arguments.get(index, "") + partial
                    if index in tool_indices:
                        yield _chunk({"tool_calls": [{"index": tool_indices[index],
                            "function": {"arguments": partial}}]})
            elif kind == "content_block_stop":
                index = event.get("index", 0)
                block = blocks.get(index, {})
                if block.get("type") == "tool_use":
                    raw_arguments = tool_arguments.get(index, "")
                    if raw_arguments:
                        try:
                            block["input"] = json.loads(raw_arguments)
                        except json.JSONDecodeError:
                            finish = "length"
                    else:
                        raw_arguments = json.dumps(block.get("input") or {}, separators=(",", ":"))
                        if index in tool_indices:
                            yield _chunk({"tool_calls": [{"index": tool_indices[index],
                                "function": {"arguments": raw_arguments}}]})
            elif kind == "message_delta":
                delta = event.get("delta") or {}
                usage = event.get("usage") or {}
                self.tokens_used += usage.get("output_tokens", 0)
                stop_reason = delta.get("stop_reason")
                if stop_reason == "max_tokens":
                    finish = "length"
                elif stop_reason == "tool_use":
                    finish = "tool_calls"
                else:
                    finish = "stop"
            elif kind == "error":
                raise ProviderError("Anthropic Messages API returned a stream error.")
            elif kind == "message_stop":
                content = [blocks[index] for index in sorted(blocks)]
                yield _chunk({"provider_data": {"anthropic_content": content}}, finish)

    async def complete(self, model: str, messages: list, **kwargs) -> dict:
        data = await self._post_json(self._payload(model, messages, None, False, **kwargs))
        usage = data.get("usage") or {}
        self.tokens_used += usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
        content = "".join(block.get("text", "") for block in data.get("content", [])
                         if isinstance(block, dict) and block.get("type") == "text")
        finish = "length" if data.get("stop_reason") == "max_tokens" else "stop"
        return {"choices": [{"message": {"role": "assistant", "content": content},
                             "finish_reason": finish}], "usage": usage}


def create_provider(config, transport=None, delay: float = 2.0) -> ProviderAdapter:
    """Create the configured adapter while keeping one interface for callers."""
    adapters = {
        "openai_responses": OpenAIResponsesAdapter,
        "anthropic_messages": AnthropicMessagesAdapter,
        "openai_compatible": OpenAICompatibleChatAdapter,
    }
    kind = getattr(config, "provider", "openai_compatible")
    try:
        adapter = adapters[kind]
    except KeyError as exc:
        raise ValueError(f"Unsupported provider adapter: {kind}") from exc
    return adapter(config, transport=transport, delay=delay)
