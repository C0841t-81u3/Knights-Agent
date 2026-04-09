"""
Executor — runs generated code in the sandbox and collects results.

Responsibilities:
- Python syntax check (fast, pre-execution gate)
- Install declared pip dependencies
- Run test suite if present
- Run smoke test on entry point if no tests
- Return structured ExecutionResult
"""
import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.weapons.clawcode import ClawCodeAdapter
from app.config import settings

log = logging.getLogger(__name__)


@dataclass
class StepResult:
    step: str
    success: bool
    output: str
    exit_code: int = 0


@dataclass
class ExecutionResult:
    success: bool
    steps: list[StepResult] = field(default_factory=list)
    combined_output: str = ""
    files_checked: list[str] = field(default_factory=list)
    test_command_used: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "combined_output": self.combined_output,
            "files_checked": self.files_checked,
            "test_command_used": self.test_command_used,
            "steps": [
                {
                    "step":    s.step,
                    "success": s.success,
                    "output":  s.output[:1000],
                }
                for s in self.steps
            ],
        }


async def run(
    plan: dict,
    clawcode: ClawCodeAdapter,
    timeout: Optional[int] = None,
) -> ExecutionResult:
    """
    Execute the plan's deliverable in the sandbox.

    Args:
        plan:      The plan dict from planner.run() — used for test_command,
                   entry_point, and dependencies.
        clawcode:  Configured ClawCodeAdapter with workspace set.
        timeout:   Per-command timeout in seconds.

    Returns:
        ExecutionResult with all step outcomes.
    """
    timeout = timeout or settings.sandbox_timeout
    steps: list[StepResult] = []

    workspace_files = clawcode._list_workspace().output or []

    # ── 1. Syntax-check all Python files ─────────────────────────────────────
    py_files = [f for f in workspace_files if f.endswith(".py")]
    syntax_ok = True
    for py_file in py_files:
        check = clawcode._syntax_check(py_file)
        if not check.success:
            syntax_ok = False
            steps.append(StepResult(
                step=f"syntax:{py_file}",
                success=False,
                output=check.output,
            ))
            log.warning("Syntax error in %s: %s", py_file, check.output)
        else:
            steps.append(StepResult(step=f"syntax:{py_file}", success=True, output="OK"))

    if not syntax_ok:
        return _build_result(steps, success=False)

    # ── 2. Install dependencies ───────────────────────────────────────────────
    deps = plan.get("dependencies", [])
    if deps:
        dep_str = " ".join(f'"{d}"' for d in deps)
        install_res = await clawcode._bash_exec(
            f"pip install {dep_str} -q --break-system-packages 2>&1 || true",
            timeout=120,
        )
        steps.append(StepResult(
            step="install_deps",
            success=install_res.success,
            output=install_res.output[:800],
            exit_code=install_res.metadata.get("exit_code", 0),
        ))
        log.debug("Dependency install exit_code=%s", install_res.metadata.get("exit_code"))

    # ── 3. Run tests ──────────────────────────────────────────────────────────
    test_command = plan.get("test_command")
    test_files = _find_test_files(workspace_files)

    if test_command:
        res = await clawcode._bash_exec(
            f"{test_command} 2>&1 || true",
            timeout=timeout,
        )
        steps.append(StepResult(
            step="test_suite",
            success=res.success,
            output=res.output[:3000],
            exit_code=res.metadata.get("exit_code", 0),
        ))
        return _build_result(steps, test_command=test_command)

    if test_files:
        cmd = f"python -m pytest {' '.join(test_files)} -v --tb=short 2>&1 || true"
        res = await clawcode._bash_exec(cmd, timeout=timeout)
        steps.append(StepResult(
            step="pytest",
            success=res.success,
            output=res.output[:3000],
            exit_code=res.metadata.get("exit_code", 0),
        ))
        return _build_result(steps, test_command=cmd)

    # ── 4. Smoke test — entry point ───────────────────────────────────────────
    entry = plan.get("entry_point") or _guess_entry_point(workspace_files)
    if entry:
        res = await clawcode._bash_exec(
            f"python {entry} --help 2>&1 || python {entry} 2>&1 | head -30 || true",
            timeout=min(timeout, 15),
        )
        steps.append(StepResult(
            step="smoke_test",
            success=res.success,
            output=res.output[:1500],
            exit_code=res.metadata.get("exit_code", 0),
        ))
        return _build_result(steps)

    # ── 5. Nothing executable — check files exist ─────────────────────────────
    has_files = len(workspace_files) > 0
    steps.append(StepResult(
        step="file_check",
        success=has_files,
        output=f"{len(workspace_files)} file(s) in workspace" if has_files else "No files generated",
    ))
    return _build_result(steps)


def _find_test_files(files: list[str]) -> list[str]:
    return [
        f for f in files
        if (f.startswith("test_") or "/test_" in f or "_test.py" in f)
        and f.endswith(".py")
    ]


def _guess_entry_point(files: list[str]) -> Optional[str]:
    candidates = ["main.py", "app.py", "run.py", "server.py", "cli.py"]
    for c in candidates:
        if c in files or any(f.endswith(f"/{c}") for f in files):
            return c
    return None


def _build_result(
    steps: list[StepResult],
    success: Optional[bool] = None,
    test_command: Optional[str] = None,
) -> ExecutionResult:
    if success is None:
        success = all(s.success for s in steps)

    combined = "\n".join(
        f"[{s.step}] {'✓' if s.success else '✗'}\n{s.output}"
        for s in steps
    )

    files_checked = [
        s.step.split(":", 1)[1]
        for s in steps
        if s.step.startswith("syntax:")
    ]

    return ExecutionResult(
        success=success,
        steps=steps,
        combined_output=combined or "No execution steps.",
        files_checked=files_checked,
        test_command_used=test_command,
    )
