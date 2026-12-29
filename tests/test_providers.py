import asyncio
import json

import httpx
import pytest

from app.harness import cli as harness_cli
from app.harness import config_cli
from app.harness import providers as providers_module
from app.harness.cli import Session
from app.harness.config import Config
from app.harness.providers import (
    AnthropicMessagesAdapter,
    OpenAICompatibleChatAdapter,
    OpenAIResponsesAdapter,
    ProviderError,
    create_provider,
)
from app.harness.provider_setup import configure_provider
from app.harness.provider_store import ProviderStoreError


def sse(*events):
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"


@pytest.mark.parametrize("provider,base_url,expected_path,auth_header", [
    ("openai_responses", "https://api.openai.com/v1/responses", "/v1/models", "authorization"),
    ("anthropic_messages", "https://api.anthropic.com/v1/messages", "/v1/models", "x-api-key"),
    ("openai_compatible", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
     "/v1beta/openai/models", "authorization"),
])
def test_each_adapter_lists_models(provider, base_url, expected_path, auth_header):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"data": [{"id": "model-a"}, {"id": "model-b"}]})

    async def run():
        adapter = create_provider(Config(provider=provider, base_url=base_url, api_key="test-secret"),
                                  transport=httpx.MockTransport(handler), delay=0)
        try:
            assert await adapter.list_models() == ["model-a", "model-b"]
        finally:
            await adapter.close()

    asyncio.run(run())
    assert len(seen) == 1
    assert seen[0].url.path == expected_path
    assert seen[0].headers[auth_header] == ("Bearer test-secret" if auth_header == "authorization"
                                             else "test-secret")
    if provider == "anthropic_messages":
        assert seen[0].headers["anthropic-version"] == "2026-10-21"


def test_anthropic_requests_enable_automatic_prompt_caching():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        return httpx.Response(200, json={
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 12, "output_tokens": 1},
            "stop_reason": "end_turn",
        })

    async def run():
        adapter = AnthropicMessagesAdapter(
            Config(provider="anthropic_messages", base_url="https://api.anthropic.com/v1/messages"),
            transport=httpx.MockTransport(handler), delay=0)
        try:
            await adapter.complete("claude-model", [
                {"role": "system", "content": "Stable agent instructions."},
                {"role": "user", "content": "First turn."},
                {"role": "assistant", "content": "First answer."},
                {"role": "user", "content": "Follow-up."},
            ])
        finally:
            await adapter.close()

    asyncio.run(run())
    assert len(bodies) == 1
    assert bodies[0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.parametrize("provider,base_url,cursor_param", [
    ("openai_responses", "https://api.openai.com/v1/responses", "after"),
    ("anthropic_messages", "https://api.anthropic.com/v1/messages", "after_id"),
])
def test_model_listing_uses_provider_cursor_parameter(provider, base_url, cursor_param):
    seen = []

    def handler(request):
        seen.append(dict(request.url.params))
        if len(seen) == 1:
            return httpx.Response(200, json={"data": [{"id": "model-a"}],
                                             "has_more": True, "last_id": "cursor-1"})
        return httpx.Response(200, json={"data": [{"id": "model-b"}], "has_more": False})

    async def run():
        adapter = create_provider(Config(provider=provider, base_url=base_url),
                                  transport=httpx.MockTransport(handler), delay=0)
        try:
            assert await adapter.list_models() == ["model-a", "model-b"]
        finally:
            await adapter.close()

    asyncio.run(run())
    assert len(seen) == 2
    assert seen[1][cursor_param] == "cursor-1"


def _run_session(workspace, adapter, expected_requests):
    (workspace / "note.txt").write_text("The file was read.", encoding="utf-8")
    session = Session(workspace, Config(), client=adapter, ask=lambda *_: "y", emit=lambda *_: None)
    try:
        answer = asyncio.run(session.send("Read note.txt, then tell me what it says."))
    finally:
        asyncio.run(adapter.close())
    assert answer == "Done."
    assert len(expected_requests) == 2
    assert len([m for m in session.agent.messages if m.get("role") == "tool"]) == 1


def test_openai_responses_two_step_tool_cycle_preserves_output_items(tmp_path):
    seen = []
    full_call = {"type": "function_call", "id": "fc_item_1", "call_id": "call_1",
                 "name": "read_file", "arguments": '{"path":"note.txt"}', "status": "completed"}
    raw_reasoning = {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque-reasoning"}

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        if len(seen) == 1:
            assert body["tools"][0]["name"] == "read_file"
            return httpx.Response(200, text=sse(
                {"type": "response.output_item.added", "output_index": 1,
                 "item": {"type": "function_call", "id": "fc_item_1", "call_id": "call_1",
                          "name": "read_file", "arguments": ""}},
                {"type": "response.function_call_arguments.delta", "output_index": 1,
                 "delta": '{"path":"note.txt"}'},
                {"type": "response.output_item.done", "output_index": 1, "item": full_call},
                {"type": "response.completed", "response": {"status": "completed",
                    "output": [raw_reasoning, full_call], "usage": {"total_tokens": 9}}},
            ))
        assert raw_reasoning in body["input"]
        assert full_call in body["input"]
        assert any(item.get("type") == "function_call_output" and item.get("call_id") == "call_1"
                   for item in body["input"])
        return httpx.Response(200, text=sse(
            {"type": "response.output_text.delta", "delta": "Done."},
            {"type": "response.completed", "response": {"status": "completed",
                "output": [{"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "Done."}]}]}},
        ))

    adapter = OpenAIResponsesAdapter(Config(provider="openai_responses",
        base_url="https://api.openai.com/v1/responses", api_key="test-secret"),
        transport=httpx.MockTransport(handler), delay=0)
    _run_session(tmp_path, adapter, seen)


def test_anthropic_two_step_tool_cycle_replays_thinking_blocks(tmp_path):
    seen = []
    thinking = {"type": "thinking", "thinking": "private block", "signature": "signed-thinking"}
    tool_block = {"type": "tool_use", "id": "toolu_1", "name": "read_file",
                  "input": {"path": "note.txt"}}

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers["x-api-key"] == "test-secret"
        if len(seen) == 1:
            assert body["tools"][0]["name"] == "read_file"
            return httpx.Response(200, text=sse(
                {"type": "message_start", "message": {"usage": {"input_tokens": 8}}},
                {"type": "content_block_start", "index": 0,
                 "content_block": {"type": "thinking", "thinking": ""}},
                {"type": "content_block_delta", "index": 0,
                 "delta": {"type": "thinking_delta", "thinking": "private block"}},
                {"type": "content_block_delta", "index": 0,
                 "delta": {"type": "signature_delta", "signature": "signed-thinking"}},
                {"type": "content_block_stop", "index": 0},
                {"type": "content_block_start", "index": 1,
                 "content_block": {"type": "tool_use", "id": "toolu_1",
                                   "name": "read_file", "input": {}}},
                {"type": "content_block_delta", "index": 1,
                 "delta": {"type": "input_json_delta", "partial_json": '{"path":"note.txt"}'}},
                {"type": "content_block_stop", "index": 1},
                {"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                 "usage": {"output_tokens": 7}},
                {"type": "message_stop"},
            ))
        assistant = next(m for m in body["messages"] if m["role"] == "assistant")
        assert assistant["content"][0] == thinking
        assert assistant["content"][1] == tool_block
        assert any(block.get("type") == "tool_result" and block.get("tool_use_id") == "toolu_1"
                   for m in body["messages"] for block in (m["content"] if isinstance(m["content"], list) else []))
        return httpx.Response(200, text=sse(
            {"type": "message_start", "message": {"usage": {"input_tokens": 20}}},
            {"type": "content_block_start", "index": 0,
             "content_block": {"type": "text", "text": "Done."}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
             "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
        ))

    adapter = AnthropicMessagesAdapter(Config(provider="anthropic_messages",
        base_url="https://api.anthropic.com/v1/messages", api_key="test-secret"),
        transport=httpx.MockTransport(handler), delay=0)
    _run_session(tmp_path, adapter, seen)


def test_openai_compatible_two_step_tool_cycle_preserves_extra_tool_fields(tmp_path):
    seen = []
    signature = {"google": {"thought_signature": "opaque-google-signature"}}

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        if len(seen) == 1:
            assert body["tools"][0]["function"]["name"] == "read_file"
            return httpx.Response(200, text=sse(
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call-1",
                    "type": "function", "extra_content": signature,
                    "function": {"name": "read_file", "arguments": '{"path":"note.txt"}'}}]},
                    "finish_reason": "tool_calls"}]},
            ))
        assistant = next(m for m in body["messages"] if m["role"] == "assistant")
        assert assistant["tool_calls"][0]["extra_content"] == signature
        assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call-1"
                   for m in body["messages"])
        return httpx.Response(200, text=sse(
            {"choices": [{"delta": {"content": "Done."}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ))

    adapter = OpenAICompatibleChatAdapter(Config(provider="openai_compatible",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        api_key="test-secret"), transport=httpx.MockTransport(handler), delay=0)
    _run_session(tmp_path, adapter, seen)


def test_provider_echoed_key_is_redacted_when_shown_but_preserved_in_history(tmp_path):
    api_key = "echoed-test-provider-key"
    events = []

    def handler(request):
        return httpx.Response(200, text=sse(
            {"choices": [{"delta": {"content": api_key[:11]}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": api_key[11:] + " / " + api_key.replace("-", "%2D", 1)},
                           "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ))

    config = Config(provider="openai_compatible",
                    base_url="https://gateway.example/v1/chat/completions", api_key=api_key)
    adapter = OpenAICompatibleChatAdapter(config, transport=httpx.MockTransport(handler), delay=0)
    session = Session(tmp_path, config, client=adapter, emit=events.append)
    try:
        answer = asyncio.run(session.send("Hello."))
        session.save()
    finally:
        asyncio.run(adapter.close())

    saved_files = list((tmp_path / ".knights" / "sessions").glob("*.json"))
    assistant = next(m for m in session.agent.messages if m["role"] == "assistant")
    expected = f"{api_key} / {api_key.replace('-', '%2D', 1)}"
    assert api_key not in answer
    assert api_key.replace("-", "%2D", 1) not in answer
    assert api_key not in json.dumps(events)
    assert assistant["content"] == expected
    assert all(expected in path.read_text(encoding="utf-8") for path in saved_files)


def test_openai_connection_checks_use_sixteen_tokens_and_accept_incomplete(tmp_path):
    posts = []

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "gpt-test"}]})
        body = json.loads(request.content)
        posts.append(body)
        if body.get("max_output_tokens", 0) < 16:
            return httpx.Response(400, json={"error": {
                "type": "invalid_request_error", "param": "max_output_tokens",
                "message": "max_output_tokens must be at least 16"}})
        return httpx.Response(200, json={"id": "resp-check", "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"}, "output": [],
            "usage": {"input_tokens": 4, "output_tokens": 16}})

    def factory(config):
        return OpenAIResponsesAdapter(config, transport=httpx.MockTransport(handler), delay=0)

    config = Config(provider="openai_responses", base_url="https://api.openai.com/v1/responses",
                    model="gpt-test", api_key="test-secret")
    asyncio.run(config_cli._test_provider(config, factory))

    class Store:
        def add(self, *args, **kwargs):
            return None

    answers = iter(["1", "", "", "1", "y"])
    output = []
    assert configure_provider(
        home=tmp_path, input_fn=lambda _: next(answers), secret_fn=lambda _: "test-secret",
        output=output.append, provider_factory=factory, store_factory=lambda _: Store())
    assert len(posts) == 2
    assert all(body["max_output_tokens"] >= 16 for body in posts)
    assert output.count("Connection check passed.") == 1


@pytest.mark.parametrize("adapter,provider,base_url,error_body", [
    (OpenAIResponsesAdapter, "openai_responses", "https://api.openai.com/v1/responses",
     {"error": {"type": "invalid_request_error", "message": "placeholder"}}),
    (AnthropicMessagesAdapter, "anthropic_messages", "https://api.anthropic.com/v1/messages",
     {"type": "error", "error": {"type": "invalid_request_error", "message": "placeholder"}}),
    (OpenAICompatibleChatAdapter, "openai_compatible",
     "https://gateway.example/v1/chat/completions",
     {"error": {"type": "invalid_request_error", "message": "placeholder"}}),
])
def test_http_errors_show_short_redacted_provider_message(adapter, provider, base_url, error_body):
    secret = "provider-error-secret"
    message = f"Unsupported temperature for key {secret}\n\u001b[31mfield" + "x" * 400
    error_body["error"]["message"] = message

    def handler(request):
        return httpx.Response(400, json=error_body)

    client = adapter(Config(provider=provider, base_url=base_url, api_key=secret),
                     transport=httpx.MockTransport(handler), delay=0)

    async def fail():
        try:
            await client.complete("test-model", [{"role": "user", "content": "hi"}])
        finally:
            await client.close()

    with pytest.raises(ProviderError) as exc:
        asyncio.run(fail())
    detail = str(exc.value)
    assert "Unsupported temperature" in detail
    assert "[redacted]" in detail and secret not in detail
    assert len(detail) < 400
    assert all(character.isprintable() for character in detail)


def test_knights_models_redacts_key_echoed_by_model_catalog(monkeypatch, capsys):
    api_key = "catalog-test-provider-key"

    class EchoModelProvider:
        async def list_models(self):
            return ["good-model", api_key]

        async def close(self):
            return None

    monkeypatch.setattr(harness_cli, "load_config", lambda _: Config(api_key=api_key))
    monkeypatch.setattr(providers_module, "create_provider", lambda _: EchoModelProvider())
    harness_cli.main(["models"])
    output = capsys.readouterr().out
    assert api_key not in output
    assert "[redacted]" in output


@pytest.mark.parametrize("adapter,provider,base_url,body,text", [
    (OpenAIResponsesAdapter, "openai_responses", "https://api.openai.com/v1/responses",
     {"status": "completed", "output_text": "summary", "usage": {"total_tokens": 3}}, "summary"),
    (AnthropicMessagesAdapter, "anthropic_messages", "https://api.anthropic.com/v1/messages",
     {"content": [{"type": "text", "text": "summary"}], "stop_reason": "end_turn",
      "usage": {"input_tokens": 2, "output_tokens": 1}}, "summary"),
    (OpenAICompatibleChatAdapter, "openai_compatible", "https://openrouter.ai/api/v1/chat/completions",
     {"choices": [{"message": {"content": "summary"}, "finish_reason": "stop"}],
      "usage": {"total_tokens": 3}}, "summary"),
])
def test_each_adapter_supports_non_streaming_completion(adapter, provider, base_url, body, text):
    def handler(request):
        if provider == "openai_responses":
            assert json.loads(request.content)["max_output_tokens"] >= 16
        return httpx.Response(200, json=body)

    async def run():
        client = adapter(Config(provider=provider, base_url=base_url, api_key="test-secret"),
                         transport=httpx.MockTransport(handler), delay=0)
        try:
            response = await client.complete("model", [{"role": "user", "content": "hi"}],
                                             max_tokens=16 if provider == "openai_responses" else 12)
            assert response["choices"][0]["message"]["content"] == text
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("adapter,provider,base_url", [
    (OpenAIResponsesAdapter, "openai_responses", "https://api.openai.com/v1/responses"),
    (AnthropicMessagesAdapter, "anthropic_messages", "https://api.anthropic.com/v1/messages"),
    (OpenAICompatibleChatAdapter, "openai_compatible",
     "https://openrouter.ai/api/v1/chat/completions"),
])
def test_adapters_reject_key_in_request_url_or_model_before_network(adapter, provider, base_url):
    api_key = "adapter-request-secret"
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={})

    with pytest.raises(ProviderStoreError, match="key cannot appear"):
        adapter(Config(provider=provider,
                       base_url=base_url.replace("/v1", "/v1/" + api_key), api_key=api_key),
                transport=httpx.MockTransport(handler), delay=0)

    client = adapter(Config(provider=provider, base_url=base_url, api_key=api_key),
                     transport=httpx.MockTransport(handler), delay=0)

    async def request_with_secret_model():
        try:
            await client.complete(api_key, [{"role": "user", "content": "hi"}])
        finally:
            await client.close()

    with pytest.raises(ProviderStoreError, match="key cannot appear"):
        asyncio.run(request_with_secret_model())
    assert calls == []


def test_cli_model_override_cannot_print_or_send_provider_key(monkeypatch, capsys):
    api_key = "cli-model-override-secret"
    monkeypatch.setattr(harness_cli, "load_config", lambda _: Config(api_key=api_key))
    with pytest.raises(SystemExit):
        harness_cli.main(["--model", api_key])
    captured = capsys.readouterr()
    assert api_key not in captured.out and api_key not in captured.err


def test_setup_saves_provider_and_keeps_key_out_of_settings(tmp_path):
    prompts = iter(["3", "4", "gateway", "https://gateway.example/v1/chat/completions", "model-x", "n"])
    output = []
    saved = []

    class FakeProvider:
        async def list_models(self):
            return ["model-a"]

        async def complete(self, *args, **kwargs):
            raise AssertionError("connection check was declined")

        async def close(self):
            return None

    class FakeStore:
        def add(self, *args, **kwargs):
            saved.append((args, kwargs))

    assert configure_provider(
        home=tmp_path,
        input_fn=lambda _: next(prompts),
        secret_fn=lambda _: "test-secret-value",
        output=output.append,
        provider_factory=lambda _: FakeProvider(),
        store_factory=lambda _: FakeStore(),
    )
    assert saved == [(("gateway", "openai_compatible", "https://gateway.example/v1/chat/completions",
                       "model-x", "test-secret-value"), {"name": "Custom gateway"})]
    assert not (tmp_path / ".env").exists()
    assert not (tmp_path / "settings.json").exists()
    assert "test-secret-value" not in "\n".join(output)


def test_setup_redacts_key_echoed_by_provider_model_list(tmp_path):
    secret = "setup-catalog-test-secret"
    prompts = iter(["1", "", "", "model-x", "n"])
    output = []

    class EchoProvider:
        async def list_models(self):
            return [secret]

        async def close(self):
            return None

    class FakeStore:
        def add(self, *args, **kwargs):
            return None

    assert configure_provider(
        home=tmp_path,
        input_fn=lambda _: next(prompts),
        secret_fn=lambda _: secret,
        output=output.append,
        provider_factory=lambda _: EchoProvider(),
        store_factory=lambda _: FakeStore(),
    )
    assert secret not in "\n".join(output)
    assert "[redacted]" in "\n".join(output)
