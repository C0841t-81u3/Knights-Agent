import asyncio
import threading

import pytest

from app.terminal import dispatch
from app.weapons.approvals import ApprovalSession
from app.weapons.clawcode import ClawCodeAdapter


@pytest.mark.asyncio
async def test_cancelled_write_cannot_run_after_approval(tmp_path):
    entered, release, done = threading.Event(), threading.Event(), threading.Event()

    def prompt(*_):
        entered.set()
        assert release.wait(5)
        return "a"

    adapter = ClawCodeAdapter({}, approvals=ApprovalSession(prompt))
    adapter.set_workspace(tmp_path)
    original = adapter._write_file

    def tracked(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            done.set()

    adapter._write_file = tracked
    task = asyncio.create_task(dispatch(adapter, "write_file", {"path": "file", "content": "data"}))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        assert await asyncio.to_thread(done.wait, 5)
    assert not (tmp_path / "file").exists()
    assert not adapter.approvals.allowed_actions


@pytest.mark.asyncio
async def test_timeout_does_not_wait_for_detached_stdout(tmp_path):
    import shlex
    import sys
    import time

    adapter = ClawCodeAdapter({}, approvals=ApprovalSession(lambda *_: "y"))
    adapter.set_workspace(tmp_path)
    script = ("import subprocess,sys; "
              "subprocess.Popen([sys.executable,'-c','import time; time.sleep(2)'], "
              "start_new_session=True)")
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"
    start = time.monotonic()
    result = await adapter._bash_exec(command, timeout=0.2)
    assert not result.success
    assert time.monotonic() - start < 1.5


def test_session_load_rejects_hardlinked_files(tmp_path):
    import json
    import os
    from app.conversation import SessionStore

    store = SessionStore(tmp_path / "project")
    store.workspace.mkdir()
    session_id = store.new_id()
    store.save(session_id, [])
    external = tmp_path / "external.json"
    external.write_text(json.dumps({
        "version": 1, "workspace": str(store.workspace), "id": session_id,
        "messages": [{"role": "user", "content": "private"}],
    }))
    path = store.directory / f"{session_id}.json"
    path.unlink()
    os.link(external, path)
    with pytest.raises((PermissionError, ValueError)):
        store.load(session_id)


def test_session_save_respects_load_limit(tmp_path, monkeypatch):
    from app import conversation
    monkeypatch.setattr(conversation, "MAX_SESSION_BYTES", 128)
    store = conversation.SessionStore(tmp_path)
    with pytest.raises(ValueError, match="limit"):
        store.save(store.new_id(), [{"role": "user", "content": "x" * 200}])
    assert not store.list_ids()


def test_safe_files_imports_in_fresh_interpreter():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "-c", "import app.safe_files"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
