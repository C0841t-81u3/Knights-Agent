import copy
import json

import pytest

from app.terminal import agent_turn, chat, dispatch
from app.weapons.approvals import ApprovalSession
from app.weapons.clawcode import ClawCodeAdapter


def chunk(delta, finish=None):
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def call(name, args, call_id="call_1", index=0):
    return {"index": index, "id": call_id, "function": {
        "name": name, "arguments": json.dumps(args)
    }}


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    async def stream_chunks(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        for part in next(self.responses):
            yield part


def adapter_at(path, answer="a"):
    adapter = ClawCodeAdapter({}, approvals=ApprovalSession(lambda *_: answer))
    adapter.set_workspace(path)
    return adapter


@pytest.mark.asyncio
async def test_streaming_loop_runs_tools_then_returns(tmp_path):
    (tmp_path / "a.txt").write_text("hello world")
    model = FakeModel([
        [chunk({"content": "Looking "}),
         chunk({"tool_calls": [call("read_file", {"path": "a.txt"})]}),
         chunk({}, "tool_calls")],
        [chunk({"tool_calls": [call("edit_file", {
            "path": "a.txt", "old": "world", "new": "there"
        }, "call_2")]}), chunk({}, "tool_calls")],
        [chunk({"content": "Done"}), chunk({"content": "!"}, "stop")],
    ])
    messages = [{"role": "user", "content": "edit"}]
    events = [event async for event in agent_turn(model, adapter_at(tmp_path), messages, "fake")]
    assert [e["content"] for e in events if e["type"] == "text"] == ["Looking ", "Done", "!"]
    assert (tmp_path / "a.txt").read_text() == "hello there"
    assert len(model.requests) == 3
    assert json.loads(model.requests[1]["messages"][-1]["content"])["output"] == "hello world"
    assert messages[-1] == {"role": "assistant", "content": "Done!"}
    assert {t["function"]["name"] for t in model.requests[0]["tools"]} == {
        "read_file", "list_files", "search_text", "edit_file", "write_file", "run_command"
    }


@pytest.mark.asyncio
async def test_fragmented_multiple_calls(tmp_path):
    model = FakeModel([
        [chunk({"tool_calls": [
            {"index": 0, "id": "a", "function": {"name": "write_file", "arguments": '{"path":'}},
            call("list_files", {}, "b", 1),
        ]}), chunk({"tool_calls": [{"index": 0, "function": {
            "arguments": '"x.txt","content":"ok"}'
        }}]}, "tool_calls")],
        [chunk({"content": "ok"}, "stop")],
    ])
    messages = []
    events = [e async for e in agent_turn(model, adapter_at(tmp_path), messages, "fake")]
    assert (tmp_path / "x.txt").read_text() == "ok"
    assert [e["name"] for e in events if e["type"] == "tool_result"] == ["write_file", "list_files"]
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["a", "b"]


@pytest.mark.asyncio
async def test_tools_reuse_permissions_and_exact_edits(tmp_path):
    (tmp_path / "a").write_text("one one")
    adapter = adapter_at(tmp_path, "n")
    assert not (await dispatch(adapter, "write_file", {"path": "b", "content": "x"}))["success"]
    assert not (await dispatch(adapter, "run_command", {"command": "touch b"}))["success"]
    assert not (await dispatch(adapter, "edit_file", {"path": "a", "old": "one", "new": "two"}))["success"]
    assert not (tmp_path / "b").exists()
    assert (await dispatch(adapter, "search_text", {"text": "one"}))["output"] == "a:1:one one"
    assert (await dispatch(adapter, "list_files", {}))["output"] == ["a"]
    assert not (await dispatch(adapter, "read_file", {"path": "../outside"}))["success"]


@pytest.mark.asyncio
async def test_command_output_streams(tmp_path):
    model = FakeModel([
        [chunk({"tool_calls": [call("run_command", {"command": "printf hello"})]}, "tool_calls")],
        [chunk({"content": "finished"}, "stop")],
    ])
    events = [e async for e in agent_turn(model, adapter_at(tmp_path), [], "fake")]
    assert "".join(e["content"] for e in events if e["type"] == "command_output") == "hello"


@pytest.mark.asyncio
async def test_incomplete_call_never_executes(tmp_path):
    model = FakeModel([[chunk({"tool_calls": [call("write_file", {"path": "x", "content": "bad"})]})]])
    with pytest.raises(RuntimeError, match="Incomplete"):
        _ = [e async for e in agent_turn(model, adapter_at(tmp_path), [], "fake")]
    assert not (tmp_path / "x").exists()


@pytest.mark.asyncio
async def test_chat_retains_conversation(tmp_path, monkeypatch, capsys):
    inputs = iter(["first", "second", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    model = FakeModel([
        [chunk({"content": "answer one"}, "stop")],
        [chunk({"content": "answer two"}, "stop")],
    ])
    await chat(model, tmp_path, "fake")
    assert model.requests[1]["messages"][-2:] == [
        {"role": "assistant", "content": "answer one"}, {"role": "user", "content": "second"}
    ]
    assert "answer two" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_terminal_redacts_provider_echo_before_output_and_session(tmp_path, monkeypatch, capsys):
    secret = "terminal-provider-echo-secret"
    model = FakeModel([
        [chunk({"content": secret[:12]}),
         chunk({"content": secret[12:] + " / " + secret.replace("-", "%2D", 1)}, "stop")],
    ])
    model.api_key = secret
    inputs = iter(["hello", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    await chat(model, tmp_path, "fake")

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert secret not in output
    assert secret.replace("-", "%2D", 1) not in output
    assert "[redacted]" in output
    saved = list((tmp_path / ".knights" / "sessions").glob("*.json"))
    assert saved
    assert all(secret not in path.read_text(encoding="utf-8") for path in saved)


@pytest.mark.asyncio
async def test_terminal_redacts_provider_error(tmp_path, monkeypatch, capsys):
    secret = "terminal-error-echo-secret"

    class BrokenModel(FakeModel):
        async def stream_chunks(self, **kwargs):
            raise RuntimeError(f"upstream returned {secret}")
            yield  # Make this an async generator.

    inputs = iter(["hello"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    model = BrokenModel([])
    model.api_key = secret

    await chat(model, tmp_path, "fake")

    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err
    assert "[redacted]" in captured.err


@pytest.mark.asyncio
async def test_stream_client_uses_mock_transport():
    import httpx
    from app.llm.client import OpenRouterClient

    def respond(request):
        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert payload["tools"]
        body = (
            'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{"total_tokens":7}}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    client = OpenRouterClient(api_key="fake")
    await client.close()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))

    try:
        chunks = [c async for c in client.stream_chunks("safe-model", [], [{"type": "function"}])]
        assert chunks[0]["choices"][0]["delta"]["content"] == "hi"
        assert client.tokens_used == 7
    finally:
        await client.close()
