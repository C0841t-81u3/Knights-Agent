import io
import json
import os
import zipfile
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app.orchestrator import coder, executor
from app.routers import artifacts, tasks
from app.terminal import agent_turn, dispatch
from app.weapons.approvals import ApprovalSession
from app.weapons.base import WeaponResult
from app.weapons.clawcode import ClawCodeAdapter
from app.weapons.openviking import OpenVikingAdapter
from tests.test_terminal import FakeModel, call, chunk


def adapter_at(path, prompt=lambda *_: "a"):
    adapter = ClawCodeAdapter({}, approvals=ApprovalSession(prompt))
    adapter.set_workspace(path)
    return adapter


def test_always_approval_does_not_cross_action_boundaries():
    answers = iter(["a", "n"])
    session = ApprovalSession(lambda *_: next(answers))
    assert session.allow("file write", "a")
    assert session.allow("file write", "b")
    assert not session.allow("shell command", "echo test")


def test_hardlinked_write_cannot_modify_outside_file(tmp_path):
    workspace = tmp_path / "work"
    adapter = adapter_at(workspace)
    outside = tmp_path / "outside"
    outside.write_text("private")
    os.link(outside, workspace / "linked")
    assert not adapter._write_file("linked", "changed").success
    assert outside.read_text() == "private"


def test_large_read_is_rejected_without_truncating_edit(tmp_path):
    adapter = adapter_at(tmp_path)
    (tmp_path / "large").write_text("x" * (1024 * 1024 + 1))
    assert not adapter._read_file("large").success


def test_read_workspace_text_handles_symlinked_root_without_following_escape(tmp_path):
    from app.safe_files import read_workspace_text

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "inside.md").write_text("inside")
    outside = tmp_path / "outside.md"
    outside.write_text("private")
    (workspace / "escape.md").symlink_to(outside)
    workspace_link = tmp_path / "workspace-link"
    try:
        workspace_link.symlink_to(workspace, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")

    assert read_workspace_text(workspace_link, workspace_link / "inside.md") == "inside"
    with pytest.raises(PermissionError):
        read_workspace_text(workspace_link, workspace_link / "escape.md")


@pytest.mark.asyncio
async def test_edit_detects_changes_during_approval(tmp_path):
    path = tmp_path / "file"
    path.write_text("old")
    def prompt(*_):
        path.write_text("new external change")
        return "y"
    result = await dispatch(adapter_at(tmp_path, prompt), "edit_file",
                            {"path": "file", "old": "old", "new": "replacement"})
    assert not result["success"]
    assert path.read_text() == "new external change"


@pytest.mark.asyncio
async def test_web_routes_reject_sibling_prefix_and_bad_task_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks.settings, "workspace_base", tmp_path / "workspaces")
    workspace = tmp_path / "workspaces" / "task"
    workspace.mkdir(parents=True)
    sibling = tmp_path / "workspaces" / "task-other"
    sibling.mkdir()
    (sibling / "secret.txt").write_text("secret")
    for handler in (tasks.get_file, artifacts.preview_file):
        with pytest.raises(HTTPException) as exc:
            await handler("task", "../task-other/secret.txt")
        assert exc.value.status_code == 403
    with pytest.raises(HTTPException):
        await artifacts.clear_workspace("..")
    assert (sibling / "secret.txt").exists()


@pytest.mark.asyncio
async def test_web_archives_do_not_follow_file_symlinks(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks.settings, "workspace_base", tmp_path / "workspaces")
    workspace = tmp_path / "workspaces" / "task"
    workspace.mkdir(parents=True)
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    (workspace / "leak.txt").symlink_to(outside)
    for handler in (tasks.download_workspace, artifacts.download_workspace_zip):
        response = await handler("task")
        data = b""
        async for part in response.body_iterator:
            data += part
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            assert "leak.txt" not in archive.namelist()


def test_memory_delete_cannot_escape_root(tmp_path):
    root = tmp_path / "memory"
    memory = OpenVikingAdapter({"memory_root": str(root)})
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "secret.json"
    target.write_text("{}")
    result = memory._delete("secret", "../outside")
    assert not result.success
    assert target.exists()


@pytest.mark.asyncio
async def test_duplicate_tool_ids_never_execute(tmp_path):
    model = FakeModel([[chunk({"tool_calls": [
        call("write_file", {"path": "a", "content": "x"}, "same", 0),
        call("write_file", {"path": "b", "content": "x"}, "same", 1),
    ]}, "tool_calls")]])
    with pytest.raises(RuntimeError, match="duplicate"):
        _ = [e async for e in agent_turn(model, adapter_at(tmp_path), [], "fake")]
    assert not (tmp_path / "a").exists()
    assert not (tmp_path / "b").exists()


@pytest.mark.asyncio
async def test_interactive_tool_rounds_are_bounded(tmp_path):
    response = [chunk({"tool_calls": [call("list_files", {})]}, "tool_calls")]
    model = FakeModel([response] * 20)
    with pytest.raises(RuntimeError, match="tool round limit"):
        _ = [e async for e in agent_turn(model, adapter_at(tmp_path), [], "fake")]
    assert len(model.requests) <= 16


@pytest.mark.asyncio
async def test_coder_does_not_execute_truncated_response(tmp_path):
    class Model:
        async def complete(self, **kwargs):
            return {"choices": [{"finish_reason": "length", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "a", "type": "function", "function": {
                        "name": "write_file", "arguments": json.dumps({"path": "a", "content": "x"})
                    }}]}}]}
    result = await coder.run("task", {}, {}, Model(), adapter_at(tmp_path))
    assert result["error"]
    assert not (tmp_path / "a").exists()


@pytest.mark.asyncio
async def test_failed_dependency_install_does_not_run_tests(tmp_path):
    adapter = adapter_at(tmp_path)
    adapter._bash_exec = AsyncMock(return_value=WeaponResult(
        weapon="clawcode", success=False, output="denied", metadata={"exit_code": -1}))
    # A complete venv avoids the creation step.
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "python").touch()
    (tmp_path / ".venv" / "pyvenv.cfg").touch()
    result = await executor.run({"dependencies": ["example"], "test_command": "echo test"}, adapter)
    assert not result.success
    assert adapter._bash_exec.await_count == 1


@pytest.mark.asyncio
async def test_web_requires_authentication_for_privileged_routes():
    import httpx
    from app.main import app
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://localhost") as client:
        response = await client.post("/tasks/task/approvals/request", json={"answer": "y"})
        assert response.status_code == 401
        response = await client.get("/tasks/task/download")
        assert response.status_code == 401
        response = await client.get("/health")
        assert response.status_code == 200
        response = await client.options("/tasks", headers={
            "Origin": "https://untrusted.example", "Access-Control-Request-Method": "POST"})
        assert "access-control-allow-origin" not in response.headers


@pytest.mark.asyncio
async def test_requested_round_limit_reaches_loop(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from app.orchestrator import meta_orchestrator as meta
    monkeypatch.setattr(meta.settings, "workspace_base", tmp_path)
    plan = SimpleNamespace(to_dict=lambda: {}, has=lambda _: False,
                           agency_persona="", use_mirofish=False, task_type="backend")
    monkeypatch.setattr(meta.tool_selector, "select", AsyncMock(return_value=plan))
    memory = SimpleNamespace(execute=AsyncMock(return_value=WeaponResult(
        weapon="memory", success=True, output=[])))
    orchestrator = meta.MetaOrchestrator.__new__(meta.MetaOrchestrator)
    orchestrator.client = None
    orchestrator.weapons = {"clawcode": adapter_at(tmp_path / "unused"), "openviking": memory}
    seen = []
    async def fake_loop(**kwargs):
        seen.append(kwargs.get("max_rounds"))
        yield {"type": "loop_done"}
    monkeypatch.setattr(meta, "run_loop", fake_loop)
    _ = [event async for event in orchestrator.run("task", "task", max_rounds=2)]
    assert seen == [2]


def test_project_instructions_cannot_read_outside_workspace(tmp_path):
    from app.conversation import project_system_prompt
    workspace = tmp_path / "project"
    workspace.mkdir()
    secret = tmp_path / "secret"
    secret.write_text("private instructions")
    (workspace / "AGENTS.md").symlink_to(secret)
    with pytest.raises((PermissionError, ValueError)):
        project_system_prompt(workspace, "base")


def test_project_skill_root_cannot_point_outside_workspace(tmp_path):
    from app.skills import SkillRegistry
    workspace = tmp_path / "project"
    workspace.mkdir()
    external = tmp_path / "external"
    skill = external / "secret" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: secret\ndescription: private metadata\n---\nprivate body")
    (workspace / ".agents").mkdir()
    (workspace / ".agents" / "skills").symlink_to(external, target_is_directory=True)
    assert "secret" not in SkillRegistry(workspace).skills


@pytest.mark.asyncio
async def test_unknown_stream_does_not_allocate_a_queue():
    with pytest.raises(HTTPException) as exc:
        await tasks.stream_task("unknown-security-test")
    assert exc.value.status_code == 404
    assert "unknown-security-test" not in tasks._event_queues


@pytest.mark.asyncio
async def test_event_publication_does_not_block_without_a_viewer():
    import asyncio
    queue = tasks._get_queue("security-queue-test")
    try:
        async def publish():
            for i in range(1001):
                await queue.put({"type": "test", "i": i})
        await asyncio.wait_for(publish(), timeout=0.2)
    finally:
        tasks._event_queues.pop("security-queue-test", None)


def test_prompt_cannot_become_empty_after_control_stripping():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        tasks.TaskRequest(prompt="\x00")


@pytest.mark.asyncio
async def test_multiple_stream_viewers_receive_same_event():
    import asyncio
    queue = tasks._get_queue("security-stream-test")
    await queue.put({"type": "approval_request", "request_id": "example"})
    first = (await tasks.stream_task("security-stream-test")).body_iterator
    second = (await tasks.stream_task("security-stream-test")).body_iterator
    try:
        a = await asyncio.wait_for(anext(first), 0.2)
        b = await asyncio.wait_for(anext(second), 0.2)
        assert a == b
    finally:
        await first.aclose()
        await second.aclose()
        tasks._event_queues.pop("security-stream-test", None)


@pytest.mark.asyncio
async def test_web_login_and_cross_origin_mutations():
    import httpx
    from app.main import app
    from app.web_security import TOKEN
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://localhost") as client:
        assert (await client.get("/")).status_code == 303
        assert (await client.post("/login", data={"token": "wrong"})).status_code == 401
        response = await client.post("/login", data={"token": TOKEN})
        assert response.status_code == 303
        assert "HttpOnly" in response.headers["set-cookie"]
        assert (await client.get("/")).status_code == 200
        assert (await client.post("/logout", headers={"Origin": "https://evil.example"})).status_code == 403
        assert (await client.post("/logout", headers={"Origin": "http://localhost"})).status_code == 303
        assert (await client.get("/tasks")).status_code == 401
        assert (await client.get("/health", headers={"Host": "evil.example"})).status_code == 400
        assert (await client.get("/weapons", headers={"Authorization": f"Bearer {TOKEN}"})).status_code == 200


def test_archive_size_is_bounded(tmp_path, monkeypatch):
    from app.routers import workspace_paths
    monkeypatch.setattr(workspace_paths, "MAX_ARCHIVE_BYTES", 100, raising=False)
    (tmp_path / "large.txt").write_bytes(b"x" * 101)
    with pytest.raises(HTTPException) as exc:
        workspace_paths.workspace_zip(tmp_path)
    assert exc.value.status_code == 413


def test_write_approval_cannot_be_redirected_by_symlink_swap(tmp_path):
    (tmp_path / "a").write_text("first")
    (tmp_path / "b").write_text("second")
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "a")
    def prompt(*_):
        link.unlink()
        link.symlink_to(tmp_path / "b")
        return "y"
    result = adapter_at(tmp_path, prompt)._write_file("link", "changed")
    assert not result.success
    assert (tmp_path / "a").read_text() == "first"
    assert (tmp_path / "b").read_text() == "second"


@pytest.mark.asyncio
async def test_promptfoo_cli_cannot_run_or_install_without_approval(monkeypatch):
    from types import SimpleNamespace
    from app.weapons import promptfoo
    commands = []
    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout='{"stats":{"failures":0}}')
    monkeypatch.setattr(promptfoo.subprocess, "run", run)
    adapter = promptfoo.PromptFooAdapter({}, None)
    result = await adapter.execute("task", {"mode": "cli"})
    assert not result.success
    assert commands == []


@pytest.mark.asyncio
async def test_failed_execution_cannot_be_overridden_by_model_score(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from app.orchestrator import loop
    monkeypatch.setattr(loop.planner, "run", AsyncMock(return_value={}))
    monkeypatch.setattr(loop.coder, "run", AsyncMock(return_value={"files_written": [], "tokens": 0}))
    execution = SimpleNamespace(success=False, combined_output="tests denied", to_dict=lambda: {"success": False})
    monkeypatch.setattr(loop.executor, "run", AsyncMock(return_value=execution))
    evaluation = SimpleNamespace(passed=True, score=9, tokens=0, summary="looks good",
                                 to_dict=lambda: {"passed": True})
    monkeypatch.setattr(loop.evaluator, "run", AsyncMock(return_value=evaluation))
    events = [e async for e in loop.run_loop("task", tmp_path, None, {}, {}, adapter_at(tmp_path),
                                             max_rounds=1)]
    assert next(e for e in events if e["type"] == "loop_done")["passed"] is False


def test_memory_listing_cannot_follow_category_symlink(tmp_path):
    root = tmp_path / "memory"
    memory = OpenVikingAdapter({"memory_root": str(root)})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.json").write_text('{"secret":"private"}')
    (root / "sessions").rmdir()
    (root / "sessions").symlink_to(outside, target_is_directory=True)
    result = memory._list_keys("sessions")
    assert not result.success
    assert not memory._retrieve("private", "sessions").output


def test_write_approval_shows_proposed_content(tmp_path):
    details = []
    def prompt(action, detail):
        details.append(detail)
        return "n"
    adapter = adapter_at(tmp_path, prompt)
    assert not adapter._write_file("config.py", "new_setting = True\n").success
    assert "config.py" in details[0]
    assert "new_setting = True" in details[0]


def test_automatic_file_tools_cannot_read_secrets_via_alias(tmp_path):
    adapter = adapter_at(tmp_path)
    (tmp_path / ".env").write_text("API_KEY=secret")
    (tmp_path / "alias").symlink_to(tmp_path / ".env")
    assert not adapter._read_file(".env").success
    assert not adapter._read_file("alias").success
    assert not adapter._write_file(".env", "changed").success
    assert (tmp_path / ".env").read_text() == "API_KEY=secret"


@pytest.mark.asyncio
async def test_web_preview_and_archives_exclude_sensitive_files(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks.settings, "workspace_base", tmp_path)
    workspace = tmp_path / "task"
    workspace.mkdir()
    (workspace / ".env").write_text("API_KEY=secret")
    (workspace / "alias").symlink_to(workspace / ".env")
    with pytest.raises(HTTPException) as exc:
        await tasks.get_file("task", "alias")
    assert exc.value.status_code == 403
    response = await tasks.download_workspace("task")
    data = b""
    async for part in response.body_iterator:
        data += part
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert ".env" not in archive.namelist()


@pytest.mark.asyncio
async def test_coder_rejects_tool_calls_without_finish_reason(tmp_path):
    class Model:
        async def complete(self, **kwargs):
            return {"choices": [{"finish_reason": None, "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "a", "type": "function", "function": {
                        "name": "write_file",
                        "arguments": json.dumps({"path": "a", "content": "x"}),
                    }}]}}]}
    result = await coder.run("task", {}, {}, Model(), adapter_at(tmp_path))
    assert result["error"]
    assert not (tmp_path / "a").exists()
