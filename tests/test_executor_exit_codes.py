import pytest

from app.orchestrator.executor import run
from app.weapons.clawcode import ClawCodeAdapter
from app.weapons.approvals import ApprovalSession


@pytest.mark.asyncio
@pytest.mark.parametrize("test_command", [None, "python -m pytest test_example.py -q"])
async def test_failing_pytest_is_reported_as_failed(tmp_path, test_command):
    (tmp_path / "test_example.py").write_text("def test_failure():\n    assert 1 == 2\n")
    adapter = ClawCodeAdapter({}, approvals=ApprovalSession(lambda *_: "a"))
    adapter.set_workspace(tmp_path)

    result = await run({"test_command": test_command}, adapter, timeout=30)

    step = next(s for s in result.steps if s.step in {"pytest", "test_suite"})
    assert not result.success
    assert not step.success
    assert step.exit_code == 1
    assert "1 failed" in step.output
    assert next(s for s in result.to_dict()["steps"] if s["step"] == step.step)["exit_code"] == 1


@pytest.mark.asyncio
async def test_passing_pytest_is_reported_as_success(tmp_path):
    (tmp_path / "test_example.py").write_text("def test_pass():\n    assert 1 == 1\n")
    adapter = ClawCodeAdapter({}, approvals=ApprovalSession(lambda *_: "a"))
    adapter.set_workspace(tmp_path)

    result = await run({}, adapter, timeout=30)

    step = next(s for s in result.steps if s.step == "pytest")
    assert result.success
    assert step.success
    assert step.exit_code == 0
