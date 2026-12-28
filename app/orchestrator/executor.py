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
import shlex
import sys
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
                    "exit_code": s.exit_code,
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
        try:
            venv = clawcode._safe_path(".venv")
        except PermissionError as exc:
            steps.append(StepResult("create_venv", False, str(exc), -1))
            return _build_result(steps)
        try:
            bin_dir = clawcode._safe_path(".venv/bin")
            cfg = clawcode._safe_path(".venv/pyvenv.cfg")
        except PermissionError as exc:
            steps.append(StepResult("create_venv", False, str(exc), -1))
            return _build_result(steps)
        if venv.exists() and not (cfg.is_file() and (bin_dir / "python").exists()):
            steps.append(StepResult("create_venv", False, "Existing .venv is incomplete", -1))
            return _build_result(steps)
        if not venv.exists():
            create_res = await clawcode._bash_exec(
                f"{shlex.quote(sys.executable)} -m venv .venv", timeout=120,
            )
            steps.append(StepResult(
                "create_venv", create_res.success, create_res.output[:800] or create_res.error,
                create_res.metadata.get("exit_code", 0 if create_res.success else -1),
            ))
            if not create_res.success:
                return _build_result(steps)
        dep_str = " ".join(shlex.quote(d) for d in deps)
        install_res = await clawcode._bash_exec(
            f".venv/bin/python -I -m pip install -q -- {dep_str} 2>&1",
            timeout=120, action="dependency install",
        )
        steps.append(StepResult(
            step="install_deps",
            success=install_res.success,
            output=(install_res.output or install_res.error)[:800],
            exit_code=install_res.metadata.get("exit_code", 0 if install_res.success else -1),
        ))
        log.debug("Dependency install exit_code=%s", install_res.metadata.get("exit_code"))
        if not install_res.success:
            return _build_result(steps)

    # ── 3. Run tests ──────────────────────────────────────────────────────────
    test_command = plan.get("test_command")
    test_files = _find_test_files(workspace_files)

    if test_command:
        res = await clawcode._bash_exec(
            f"{test_command} 2>&1",
            timeout=timeout,
        )
        steps.append(StepResult(
            step="test_suite",
            success=res.success,
            output=res.output[:3000],
            exit_code=res.metadata.get("exit_code", 0 if res.success else -1),
        ))
        return _build_result(steps, test_command=test_command)

    if test_files:
        cmd = f"python -m pytest {' '.join(shlex.quote(f) for f in test_files)} -v --tb=short 2>&1"
        res = await clawcode._bash_exec(cmd, timeout=timeout)
        steps.append(StepResult(
            step="pytest",
            success=res.success,
            output=res.output[:3000],
            exit_code=res.metadata.get("exit_code", 0 if res.success else -1),
        ))
        return _build_result(steps, test_command=cmd)

    # ── 4. Smoke test — entry point ───────────────────────────────────────────
    entry = plan.get("entry_point") or _guess_entry_point(workspace_files)
    if entry:
        quoted_entry = shlex.quote(entry)
        res = await clawcode._bash_exec(
            f"python {quoted_entry} --help 2>&1 || python {quoted_entry} 2>&1",
            timeout=min(timeout, 15),
        )
        steps.append(StepResult(
            step="smoke_test",
            success=res.success,
            output=res.output[:1500],
            exit_code=res.metadata.get("exit_code", 0 if res.success else -1),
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
