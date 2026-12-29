import copy
import json

import httpx
import pytest

from app.conversation import (
    SUMMARY_PREFIX, SessionStore, context_size, message_groups,
    project_system_prompt, summarize_history,
)
from app.harness.config import Config
from app.harness.providers import AnthropicMessagesAdapter
from app.terminal import SYSTEM, agent_turn, chat
from tests.test_terminal import FakeModel, adapter_at, call, chunk


def tool_group():
    return [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "list_files", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "a", "content": "first"},
        {"role": "tool", "tool_call_id": "b", "content": "second"},
    ]


class SummaryModel(FakeModel):
    def __init__(self, summary="User requested a fix; files inspected.", responses=()):
        super().__init__(responses)
        self.summary = summary
        self.summaries = []

    async def complete(self, **kwargs):
        self.summaries.append(copy.deepcopy(kwargs))
        return {"choices": [{"message": {"content": self.summary}, "finish_reason": "stop"}]}


def test_project_instructions_and_session_roundtrip(tmp_path):
    assert project_system_prompt(tmp_path, "base") == "base"
    (tmp_path / "AGENTS.md").write_text("Use pytest.", encoding="utf-8")
    assert "Use pytest." in project_system_prompt(tmp_path, "base")
    store = SessionStore(tmp_path)
    sid = store.new_id()
    history = [{"role": "user", "content": "inspect"}, *tool_group(),
               {"role": "assistant", "content": "done"}]
    store.save(sid, [{"role": "system", "content": "old instructions"}, *history])
    assert store.load() == (sid, history)
    assert store.list_ids() == [sid]
    assert (store.directory / f"{sid}.json").stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError, match="Invalid session ID"):
        store.load("../escape")
    other = SessionStore(tmp_path / "other")
    with pytest.raises(FileNotFoundError):
        other.load(sid)


def test_interrupted_tools_are_repaired_without_reexecution(tmp_path):
    store = SessionStore(tmp_path)
    sid = store.new_id()
    store.save(sid, tool_group()[:2])
    _, history = store.load(sid)
    assert len(message_groups(history)) == 1
    assert history[-1]["tool_call_id"] == "b"
    assert "outcome unknown" in json.loads(history[-1]["content"])["output"]
    with pytest.raises(ValueError, match="without a matching call"):
        store.save(sid, [tool_group()[1]])
    with pytest.raises(ValueError, match="Missing tool results"):
        store.save(sid, [tool_group()[0], {"role": "user", "content": "next"}])


def test_session_rejects_external_directory_and_mismatched_workspace(tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (workspace / ".knights").symlink_to(external, target_is_directory=True)
    store = SessionStore(workspace)
    with pytest.raises(ValueError, match="inside the workspace"):
        store.save(store.new_id(), [])
    (workspace / ".knights").unlink()
    sid = store.new_id()
    store.save(sid, [])
    path = store.directory / f"{sid}.json"
    data = json.loads(path.read_text())
    data["workspace"] = str(external)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="workspace mismatch"):
        store.load(sid)


@pytest.mark.asyncio
async def test_compaction_keeps_tool_groups_and_latest_user():
    model = SummaryModel()
    messages = [
        {"role": "system", "content": "project rules"},
        {"role": "user", "content": "old task " + "x" * 4000},
        *tool_group(),
        {"role": "user", "content": "latest request"},
        *tool_group(),
        {"role": "assistant", "content": "working"},
    ]
    before = context_size(messages)
    assert await summarize_history(model, messages, "fake", threshold=300, keep_messages=2)
    assert context_size(messages) < before
    assert messages[0]["content"] == "project rules"
    assert messages[1]["content"].startswith(SUMMARY_PREFIX)
    assert {"role": "user", "content": "latest request"} in messages
    message_groups(messages[1:])
    assert len(model.summaries) == 1
    assert "tool_calls" in model.summaries[0]["messages"][1]["content"]


@pytest.mark.asyncio
async def test_compaction_never_splits_multiple_results_and_rejects_bad_summary():
    messages = [{"role": "user", "content": "x" * 4000},
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "continue"}, *tool_group()]
    original = copy.deepcopy(messages)
    with pytest.raises(ValueError, match="Empty or truncated"):
        await summarize_history(SummaryModel(""), messages, "fake", threshold=100, keep_messages=1)
    assert messages == original
    assert await summarize_history(SummaryModel("short"), messages, "fake", threshold=100, keep_messages=1)
    assert messages[-3:] == original[-3:]
    message_groups(messages)


@pytest.mark.asyncio
async def test_compaction_runs_before_next_model_request(tmp_path):
    model = SummaryModel("short summary", responses=[
        [chunk({"content": "done"}, "stop")]
    ])
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "old " + "x" * 4000},
                {"role": "assistant", "content": "done"}]
    # Force an old group to be eligible even with the default retention count.
    messages.extend({"role": "assistant", "content": str(i)} for i in range(10))
    events = [e async for e in agent_turn(model, adapter_at(tmp_path), messages, "fake",
                                          context_threshold=300)]
    assert events[-1]["content"] == "done"
    assert model.summaries
    assert any(str(m.get("content", "")).startswith(SUMMARY_PREFIX)
               for m in model.requests[0]["messages"])


@pytest.mark.asyncio
async def test_anthropic_compaction_omits_removed_sampling_parameters():
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        assert request.headers["anthropic-version"] == "2026-10-21"
        if any(key in body for key in ("temperature", "top_p", "top_k")):
            return httpx.Response(400, json={"type": "error", "error": {
                "type": "invalid_request_error",
                "message": "temperature, top_p, and top_k are not accepted in API version 2026-10-21",
            }})
        return httpx.Response(200, json={"content": [{"type": "text", "text": "short summary"}],
                                         "stop_reason": "end_turn",
                                         "usage": {"input_tokens": 10, "output_tokens": 2}})

    client = AnthropicMessagesAdapter(Config(
        provider="anthropic_messages", base_url="https://api.anthropic.com/v1/messages",
        api_key="test-secret"), transport=httpx.MockTransport(handler), delay=0)
    messages = [{"role": "system", "content": "system"},
                {"role": "user", "content": "old " + "x" * 4000},
                {"role": "assistant", "content": "finished"},
                {"role": "user", "content": "latest request"},
                {"role": "assistant", "content": "working"}]
    try:
        assert await summarize_history(client, messages, "claude-test", threshold=300, keep_messages=1)
    finally:
        await client.close()
    assert len(requests) == 1
    assert not ({"temperature", "top_p", "top_k"} & set(requests[0]))


@pytest.mark.asyncio
async def test_chat_resume_refreshes_instructions_and_saves(tmp_path, monkeypatch, capsys):
    (tmp_path / "AGENTS.md").write_text("First instruction")
    inputs = iter(["hello", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    first = FakeModel([[chunk({"content": "reply"}, "stop")]])
    await chat(first, tmp_path, "fake")
    store = SessionStore(tmp_path)
    sid, history = store.load()
    assert history[-1]["content"] == "reply"
    (tmp_path / "AGENTS.md").write_text("Updated instruction")
    inputs = iter(["/sessions", "/resume " + sid, "continue", "/save", "/exit"])
    second = FakeModel([[chunk({"content": "continued"}, "stop")]])
    await chat(second, tmp_path, "fake", resume=sid)
    sent = second.requests[0]["messages"]
    assert "Updated instruction" in sent[0]["content"]
    assert sent[1:3] == history
    assert store.load(sid)[1][-1]["content"] == "continued"
    assert "Resumed" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_resume_without_id_selects_previous_session(tmp_path, monkeypatch):
    store = SessionStore(tmp_path)
    sid = store.new_id()
    store.save(sid, [{"role": "user", "content": "previous"}])
    inputs = iter(["/resume", "continue", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    model = FakeModel([[chunk({"content": "done"}, "stop")]])
    await chat(model, tmp_path, "fake")
    assert model.requests[0]["messages"][1]["content"] == "previous"
    assert store.load(sid)[1][-1]["content"] == "done"
    assert (store.directory.parent / ".gitignore").read_text() == "/sessions/\n"
