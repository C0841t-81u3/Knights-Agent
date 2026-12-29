import asyncio
import os
from unittest.mock import AsyncMock

import pytest

from app.orchestrator.executor import run
from app.weapons.approvals import ApprovalSession, WebApprovals
from app.weapons.base import WeaponResult
from app.weapons.clawcode import ClawCodeAdapter


def adapter_at(path, prompt=lambda *_: "n"):
    adapter = ClawCodeAdapter({}, approvals=ApprovalSession(prompt))
    adapter.set_workspace(path)
    return adapter


def test_sibling_and_symlink_escape_blocked(tmp_path):
    workspace = tmp_path / "work"
    sibling = tmp_path / "work-other"
    sibling.mkdir()
    (sibling / "secret").write_text("private")
    adapter = adapter_at(workspace, lambda *_: "y")
    (workspace / "link").symlink_to(sibling, target_is_directory=True)
    (workspace / "file-link").symlink_to(sibling / "secret")
    for path in ["../work-other/secret", "link/secret", "file-link"]:
        assert not adapter._read_file(path).success
        assert not adapter._write_file(path, "changed").success
    assert (sibling / "secret").read_text() == "private"
    (workspace / "inside").write_text("ok")
    (workspace / "inside-link").symlink_to(workspace / "inside")
    assert adapter._read_file("inside-link").output == "ok"


@pytest.mark.asyncio
async def test_default_and_denied_operations_do_nothing(tmp_path):
    adapter = adapter_at(tmp_path)
    assert not adapter._write_file("nested/file", "hello").success
    assert not (tmp_path / "nested").exists()
    result = await adapter._bash_exec("touch created")
    assert not result.success
    assert result.metadata["exit_code"] == -1
    assert not (tmp_path / "created").exists()


@pytest.mark.asyncio
async def test_each_action_asks_and_always_is_per_session(tmp_path):
    calls = []
    answers = iter(["y", "", "a", "y"])

    def prompt(action, detail):
        calls.append((action, detail))
        return next(answers)

    adapter = adapter_at(tmp_path, prompt)
    assert adapter._write_file("a", "ok").success
    assert not (await adapter._bash_exec("touch denied")).success
    assert (await adapter._bash_exec("touch allowed")).success
    assert adapter._write_file("b", "ok").success
    assert calls == [("file write", "a\n--- proposed content ---\nok"),
                     ("shell command", "touch denied"), ("shell command", "touch allowed"),
                     ("file write", "b\n--- proposed content ---\nok")]
    other = adapter_at(tmp_path)
    assert not other._write_file("c", "no").success


@pytest.mark.asyncio
async def test_dependency_install_uses_workspace_venv_and_asks(tmp_path):
    calls = []

    def prompt(action, detail):
        calls.append((action, detail))
        return "y"

    (tmp_path / "data.txt").write_text("test")
    adapter = adapter_at(tmp_path, prompt)
    commands = []

    async def fake_exec(command, timeout, **kwargs):
        commands.append(command)
        adapter.approvals.allow(kwargs.get("action", "shell command"), command)
        return WeaponResult(weapon="clawcode", success=True, output="", metadata={"exit_code": 0})

    adapter._bash_exec = fake_exec
    result = await run({"dependencies": ["example-package"]}, adapter)
    assert result.success
    assert "-m venv .venv" in commands[0]
    assert commands[1].startswith(".venv/bin/python -I -m pip install")
    assert [action for action, _ in calls] == ["shell command", "dependency install"]


@pytest.mark.asyncio
async def test_denied_venv_creation_stops_install(tmp_path):
    adapter = adapter_at(tmp_path)
    result = await run({"dependencies": ["example-package"]}, adapter)
    assert not result.success
    assert result.steps[-1].step == "create_venv"
    assert not (tmp_path / ".venv").exists()


@pytest.mark.asyncio
async def test_web_approval_response(tmp_path):
    queue = asyncio.Queue()
    broker = WebApprovals(asyncio.get_running_loop(), queue)
    session = ApprovalSession(broker.prompt)
    pending = asyncio.create_task(asyncio.to_thread(session.allow, "file write", "a"))
    event = await asyncio.wait_for(queue.get(), 5)
    assert event["type"] == "approval_request"
    assert not broker.respond(event["request_id"], "invalid")
    assert broker.respond(event["request_id"], "n")
    assert not await pending
    assert not broker.respond(event["request_id"], "y")


def test_unknown_tools_are_excluded_from_plans():
    from app.orchestrator.tool_selector import _parse_plan
    plan = _parse_plan({"weapons": [{"name": "unknown"}, {"name": "clawcode"}]})
    assert set(plan.weapon_names()) == {"clawcode", "openviking"}


@pytest.mark.asyncio
async def test_direct_pip_install_is_rejected(tmp_path):
    adapter = adapter_at(tmp_path, lambda *_: "a")
    result = await adapter._bash_exec("python -m pip install example-package")
    assert not result.success
    assert "workspace venv" in result.error


@pytest.mark.asyncio
async def test_direct_pip_install_needs_project_venv_first_on_path(tmp_path):
    adapter = adapter_at(tmp_path, lambda *_: "a")
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    fake_pip = venv_bin / "pip"
    fake_pip.write_text("#!/bin/sh\nexit 0\n")
    fake_pip.chmod(0o755)

    result = await adapter._bash_exec("pip install example-package",
                                      env={"PATH": f"/usr/bin{os.pathsep}{venv_bin}"})
    assert not result.success
    assert "first on PATH" in result.error

    result = await adapter._bash_exec("pip install example-package",
                                      env={"PATH": f"{venv_bin}{os.pathsep}/usr/bin"})
    assert result.success


@pytest.mark.asyncio
async def test_venv_symlink_and_incomplete_directory_rejected(tmp_path):
    workspace = tmp_path / "work"
    adapter = adapter_at(workspace, lambda *_: "a")
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / ".venv").symlink_to(outside, target_is_directory=True)
    result = await run({"dependencies": ["example-package"]}, adapter)
    assert not result.success
    assert result.steps[-1].step == "create_venv"
    assert not list(outside.iterdir())
    (workspace / ".venv").unlink()
    (workspace / ".venv").mkdir()
    result = await run({"dependencies": ["example-package"]}, adapter)
    assert not result.success
    assert "incomplete" in result.steps[-1].output
