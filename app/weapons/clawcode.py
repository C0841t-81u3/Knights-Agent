"""
ClawCode weapon — the core runtime harness.

Provides: file I/O, bash execution, subprocess sandbox, syntax checking,
and the canonical tool definitions used by the coder's agentic loop.

All file operations enforce path-traversal protection.
All bash commands run in a stripped environment with configurable timeouts.
"""
import ast
import asyncio
import json
import logging
from pathlib import Path
from typing import Optional

from app.weapons.base import WeaponAdapter, WeaponResult

log = logging.getLogger(__name__)

# Commands that are never allowed regardless of context
_BLOCKED_PATTERNS = [
    "rm -rf /",
    ":(){ :|:& };:",   # fork bomb
    "dd if=/dev/zero",
    "mkfs",
    "> /dev/sda",
    "chmod -R 777 /",
]


class ClawCodeAdapter(WeaponAdapter):
    name = "clawcode"
    description = (
        "Core runtime: file I/O, bash execution, subprocess sandbox, "
        "syntax checking, and tool harness for the AI loop."
    )
    capabilities = ["execution", "files", "bash", "sandbox", "runtime"]

    # ── Canonical tool definitions for OpenRouter function-calling ─────────────
    TOOL_DEFINITIONS = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write content to a file in the workspace. Creates parent directories as needed.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path":    {"type": "string", "description": "Relative file path inside the workspace"},
                        "content": {"type": "string", "description": "Complete file content to write"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path inside the workspace"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash_exec",
                "description": (
                    "Execute a bash command in the workspace sandbox. "
                    "Use for: pip install, running tests, checking output, linting. "
                    "stdout and stderr are merged. Exit code is returned in metadata."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Bash command to execute"},
                        "timeout": {"type": "integer", "description": "Timeout in seconds (default 30)", "default": 30},
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_workspace",
                "description": "List all files currently in the workspace.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]

    def __init__(self, config: dict, client=None):
        super().__init__(config)
        self.client = client         # OpenRouterClient (optional, unused internally)
        self.workspace: Optional[Path] = None

    def set_workspace(self, workspace: Path):
        """Must be called before any file or bash operations."""
        self.workspace = workspace
        self.workspace.mkdir(parents=True, exist_ok=True)
        log.debug("ClawCode workspace set: %s", workspace)

    # ── WeaponAdapter.execute dispatch ────────────────────────────────────────

    async def execute(self, task: str, context: dict) -> WeaponResult:
        action = context.get("action", "list_workspace")
        if action == "write_file":
            return self._write_file(context["path"], context["content"])
        elif action == "read_file":
            return self._read_file(context["path"])
        elif action == "bash_exec":
            return await self._bash_exec(
                context["command"], context.get("timeout", 30)
            )
        elif action == "list_workspace":
            return self._list_workspace()
        elif action == "syntax_check":
            return self._syntax_check(context["path"])
        return WeaponResult(weapon=self.name, success=False, output="", error=f"Unknown action: {action}")

    # ── Synchronous tool dispatch (called by coder loop) ─────────────────────

    def dispatch_tool_call(self, name: str, args: dict) -> WeaponResult:
        if name == "write_file":
            return self._write_file(args["path"], args["content"])
        elif name == "read_file":
            return self._read_file(args["path"])
        elif name == "list_workspace":
            return self._list_workspace()
        return WeaponResult(weapon=self.name, success=False, output="", error=f"Unknown tool: {name}")

    async def dispatch_tool_call_async(self, name: str, args: dict) -> WeaponResult:
        if name == "bash_exec":
            return await self._bash_exec(args["command"], args.get("timeout", 30))
        return self.dispatch_tool_call(name, args)

    # ── Core operations ───────────────────────────────────────────────────────

    def _safe_path(self, rel: str) -> Path:
        if not self.workspace:
            raise RuntimeError("ClawCode workspace not set. Call set_workspace() first.")
        resolved = (self.workspace / rel).resolve()
        if not str(resolved).startswith(str(self.workspace.resolve())):
            raise PermissionError(f"Path traversal blocked: '{rel}'")
        return resolved

    def _write_file(self, rel_path: str, content: str) -> WeaponResult:
        try:
            path = self._safe_path(rel_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            log.debug("write_file: %s (%d bytes)", rel_path, len(content))
            return WeaponResult(
                weapon=self.name,
                success=True,
                output=f"Written: {rel_path} ({len(content):,} bytes)",
                artifacts=[rel_path],
            )
        except PermissionError as e:
            return WeaponResult(weapon=self.name, success=False, output="", error=str(e))
        except Exception as e:
            log.error("write_file error for %s: %s", rel_path, e)
            return WeaponResult(weapon=self.name, success=False, output="", error=str(e))

    def _read_file(self, rel_path: str) -> WeaponResult:
        try:
            path = self._safe_path(rel_path)
            if not path.exists():
                return WeaponResult(weapon=self.name, success=False, output="", error=f"File not found: {rel_path}")
            content = path.read_text(encoding="utf-8", errors="replace")
            return WeaponResult(weapon=self.name, success=True, output=content)
        except PermissionError as e:
            return WeaponResult(weapon=self.name, success=False, output="", error=str(e))
        except Exception as e:
            log.error("read_file error for %s: %s", rel_path, e)
            return WeaponResult(weapon=self.name, success=False, output="", error=str(e))

    def _list_workspace(self) -> WeaponResult:
        if not self.workspace:
            return WeaponResult(weapon=self.name, success=False, output="", error="No workspace set")
        files = [
            str(p.relative_to(self.workspace))
            for p in self.workspace.rglob("*")
            if p.is_file()
            and not any(part.startswith(".") for part in p.parts[len(self.workspace.parts):])
            and "__pycache__" not in str(p)
        ]
        return WeaponResult(weapon=self.name, success=True, output=sorted(files))

    async def _bash_exec(self, command: str, timeout: int = 30) -> WeaponResult:
        if not self.workspace:
            return WeaponResult(weapon=self.name, success=False, output="", error="No workspace set")

        # Block dangerous patterns
        for pattern in _BLOCKED_PATTERNS:
            if pattern in command:
                log.warning("Blocked dangerous command pattern: %s", pattern)
                return WeaponResult(
                    weapon=self.name,
                    success=False,
                    output="",
                    error=f"Command blocked: contains forbidden pattern '{pattern}'",
                )

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(self.workspace),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env={
                    "PATH": "/usr/local/bin:/usr/bin:/bin:/usr/local/sbin",
                    "HOME": str(self.workspace),
                    "PYTHONPATH": str(self.workspace),
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=float(timeout))
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                return WeaponResult(
                    weapon=self.name,
                    success=False,
                    output=f"Command timed out after {timeout}s",
                    error=f"Timeout after {timeout}s",
                    metadata={"command": command, "exit_code": -1},
                )

            output = stdout.decode("utf-8", errors="replace")
            success = proc.returncode == 0
            log.debug("bash_exec exit=%d cmd=%s", proc.returncode, command[:60])
            return WeaponResult(
                weapon=self.name,
                success=success,
                output=output,
                metadata={"exit_code": proc.returncode, "command": command},
            )

        except Exception as e:
            log.error("bash_exec exception: %s", e)
            return WeaponResult(weapon=self.name, success=False, output="", error=str(e))

    def _syntax_check(self, rel_path: str) -> WeaponResult:
        try:
            path = self._safe_path(rel_path)
            if path.suffix != ".py":
                return WeaponResult(weapon=self.name, success=True, output=f"Skipped (not .py): {rel_path}")
            source = path.read_text(encoding="utf-8", errors="replace")
            ast.parse(source, filename=rel_path)
            return WeaponResult(weapon=self.name, success=True, output=f"Syntax OK: {rel_path}")
        except SyntaxError as e:
            return WeaponResult(
                weapon=self.name,
                success=False,
                output=f"Syntax error in {rel_path}: line {e.lineno} — {e.msg}",
                error=str(e),
            )
        except Exception as e:
            return WeaponResult(weapon=self.name, success=False, output="", error=str(e))

    # ── Utility helpers used by other modules ─────────────────────────────────

    def get_workspace_tree(self) -> str:
        """Return a formatted workspace file tree for prompt injection."""
        result = self._list_workspace()
        if not result.success or not result.output:
            return "(empty workspace)"
        return "\n".join(f"  {f}" for f in result.output)

    def files_summary(self, files: list[str]) -> str:
        """Return a bullet list of files for prompt/eval context."""
        if not files:
            return "  (no files generated)"
        return "\n".join(f"  - {f}" for f in sorted(set(files)))
