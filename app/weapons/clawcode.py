"""
ClawCode weapon — the core runtime harness.

Provides: file I/O, bash execution, subprocess execution, syntax checking,
and the canonical tool definitions used by the coder's agentic loop.

File tools check resolved paths against the workspace. Shell commands run with
the host process permissions and are not isolated.
All bash commands run in a stripped environment with configurable timeouts.
"""
import ast
import asyncio
import codecs
import json
import logging
import os
import re
import signal
import stat
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from app.weapons.base import WeaponAdapter, WeaponResult
from app.weapons.approvals import ApprovalSession

log = logging.getLogger(__name__)
MAX_FILE_BYTES = 1024 * 1024
MAX_COMMAND_OUTPUT_BYTES = 1024 * 1024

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
        "Core runtime: file I/O, bash execution, subprocess execution, "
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
                    "Execute a bash command in the workspace. "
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

    def __init__(self, config: dict, client=None, approvals=None):
        super().__init__(config)
        self.approvals = approvals if approvals is not None else ApprovalSession()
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
            return await self.write_file_async(context["path"], context["content"])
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

    @classmethod
    def validate_tool_call(cls, name, args) -> None:
        schema = next((t["function"]["parameters"] for t in cls.TOOL_DEFINITIONS
                       if t["function"]["name"] == name), None)
        if schema is None or not isinstance(args, dict):
            raise ValueError("Unknown tool or invalid arguments")
        if not set(schema.get("required", [])).issubset(args) or not set(args).issubset(schema["properties"]):
            raise ValueError("Missing or unexpected tool arguments")
        for key, value in args.items():
            kind = schema["properties"][key]["type"]
            if (kind == "string" and not isinstance(value, str)) or (kind == "integer" and type(value) is not int):
                raise ValueError("Invalid tool argument type")
        if "timeout" in args and not 1 <= args["timeout"] <= 300:
            raise ValueError("Timeout must be between 1 and 300 seconds")

    def dispatch_tool_call(self, name: str, args: dict) -> WeaponResult:
        try:
            self.validate_tool_call(name, args)
        except ValueError as exc:
            return WeaponResult(weapon=self.name, success=False, output="", error=str(exc))
        if name == "write_file":
            return self._write_file(args["path"], args["content"])
        elif name == "read_file":
            return self._read_file(args["path"])
        elif name == "list_workspace":
            return self._list_workspace()
        return WeaponResult(weapon=self.name, success=False, output="", error=f"Unknown tool: {name}")

    async def dispatch_tool_call_async(self, name: str, args: dict) -> WeaponResult:
        try:
            self.validate_tool_call(name, args)
        except ValueError as exc:
            return WeaponResult(weapon=self.name, success=False, output="", error=str(exc))
        if name == "bash_exec":
            return await self._bash_exec(args["command"], args.get("timeout", 30))
        if name == "write_file":
            return await self.write_file_async(args["path"], args["content"])
        return await asyncio.to_thread(self.dispatch_tool_call, name, args)

    async def write_file_async(self, path: str, content: str, *, expected: str | None = None):
        cancelled = threading.Event()
        try:
            return await asyncio.to_thread(self._write_file, path, content,
                                           expected=expected, cancelled=cancelled)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    # ── Core operations ───────────────────────────────────────────────────────

    def _safe_path(self, rel: str) -> Path:
        if not self.workspace:
            raise RuntimeError("ClawCode workspace not set. Call set_workspace() first.")
        resolved = (self.workspace / rel).resolve()
        if not resolved.is_relative_to(self.workspace.resolve()):
            raise PermissionError(f"Path traversal blocked: '{rel}'")
        return resolved

    def _tool_path(self, rel: str) -> Path:
        resolved = self._safe_path(rel)
        root = self.workspace.resolve()
        lexical = Path(rel)
        if lexical.is_absolute():
            lexical = lexical.relative_to(root)
        for parts in (lexical.parts, resolved.relative_to(root).parts):
            lowered = [part.lower() for part in parts]
            for part in lowered:
                if (part in {".git", ".ssh", ".aws", ".npmrc", ".pypirc", "credentials.json"}
                        or part == ".env"
                        or (part.startswith(".env.") and part not in {
                            ".env.example", ".env.sample", ".env.template"})
                        or part.endswith((".pem", ".key"))):
                    raise PermissionError("Sensitive file access is blocked")
            if any(lowered[i:i + 2] == [".knights", "sessions"] for i in range(len(lowered) - 1)):
                raise PermissionError("Session file access is blocked")
        return resolved

    @contextmanager
    def _open_file(self, rel: str, *, write: bool = False, create: bool = False, canonical: bool = False):
        """Open regular files through directory descriptors without following raced symlinks."""
        root = self.workspace.resolve()
        path = Path(rel) if canonical else self._safe_path(rel)
        if not path.is_absolute() or ".." in path.parts or not path.is_relative_to(root):
            raise PermissionError("Invalid canonical path")
        parts = path.relative_to(root).parts
        if not parts:
            raise PermissionError("Workspace directory is not a file")
        if not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd:
            raise PermissionError("Secure file access is unavailable on this platform")
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for part in parts[:-1]:
                if write:
                    try:
                        os.mkdir(part, dir_fd=directory)
                    except FileExistsError:
                        pass
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                os.close(directory)
                directory = child
            flags = os.O_NOFOLLOW | os.O_NONBLOCK
            flags |= os.O_RDWR if write else os.O_RDONLY
            if write and create:
                flags |= os.O_CREAT
            fd = os.open(parts[-1], flags, 0o600, dir_fd=directory)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise PermissionError("Only regular files without hard links are supported")
                with os.fdopen(fd, "r+b" if write else "rb", closefd=False) as file:
                    yield file
            finally:
                os.close(fd)
        finally:
            os.close(directory)

    def _write_file(self, rel_path: str, content: str, *, expected: str | None = None,
                    cancelled: threading.Event | None = None) -> WeaponResult:
        try:
            path = self._tool_path(rel_path)
            if len(content.encode("utf-8")) > MAX_FILE_BYTES:
                raise ValueError("File exceeds the 1 MiB write limit")
            detail = f"{rel_path}\n--- proposed content ---\n{content}"
            if not self.approvals.allow("file write", detail, cancelled=cancelled):
                return WeaponResult(weapon=self.name, success=False, output="File write denied")
            if cancelled is not None and cancelled.is_set():
                return WeaponResult(weapon=self.name, success=False, output="File write cancelled")
            if self._tool_path(rel_path) != path:
                raise PermissionError("File target changed during approval")
            with self._open_file(str(path), write=True, create=expected is None, canonical=True) as file:
                if expected is not None and file.read(MAX_FILE_BYTES + 1) != expected.encode("utf-8"):
                    raise ValueError("File changed since it was read; re-read before editing")
                data = content.encode("utf-8")
                if cancelled is not None and cancelled.is_set():
                    return WeaponResult(weapon=self.name, success=False, output="File write cancelled")
                file.seek(0)
                file.write(data)
                file.truncate()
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
            path = self._tool_path(rel_path)
            with self._open_file(str(path), canonical=True) as file:
                data = file.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                raise ValueError("File exceeds the 1 MiB read limit")
            content = data.decode("utf-8")
            return WeaponResult(weapon=self.name, success=True, output=content)
        except PermissionError as e:
            return WeaponResult(weapon=self.name, success=False, output="", error=str(e))
        except Exception as e:
            log.error("read_file error for %s: %s", rel_path, e)
            return WeaponResult(weapon=self.name, success=False, output="", error=str(e))

    def _list_workspace(self) -> WeaponResult:
        if not self.workspace:
            return WeaponResult(weapon=self.name, success=False, output="", error="No workspace set")
        files = []
        for p in self.workspace.rglob("*"):
            relative = p.relative_to(self.workspace)
            if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                continue
            try:
                resolved = self._tool_path(str(relative))
                info = resolved.stat()
                if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    files.append(str(relative))
            except (OSError, RuntimeError):
                continue
        return WeaponResult(weapon=self.name, success=True, output=sorted(files))

    async def _bash_exec(self, command: str, timeout: int = 30, *, action: str = "shell command", on_output=None, env: dict | None = None) -> WeaponResult:
        if not self.workspace:
            return WeaponResult(weapon=self.name, success=False, output="", error="No workspace set")

        # Installs are only allowed when the workspace venv is explicitly first on PATH.
        venv_bin = (self.workspace / ".venv" / "bin").resolve()
        path_entries = (env or {}).get("PATH", "").split(os.pathsep)
        has_venv = (bool(path_entries and path_entries[0])
                    and Path(path_entries[0]).resolve() == venv_bin
                    and (venv_bin / "pip").exists())
        if action != "dependency install" and not has_venv and re.search(r"\bpip(?:\d+(?:\.\d+)*)?\s+install\b", command):
            return WeaponResult(
                weapon=self.name, success=False, output="",
                error=("Put the project .venv/bin first on PATH before installing." if env is not None
                       else "Declare dependencies in the plan for workspace venv installation."),
                metadata={"exit_code": -1},
            )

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

        if not await self.approvals.allow_async(action, command):
            return WeaponResult(weapon=self.name, success=False, output=f"{action} denied", metadata={"exit_code": -1})

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(self.workspace),
                start_new_session=os.name == "posix",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env if env is not None else {
                    "PATH": os.pathsep.join((str(Path(sys.executable).parent), "/usr/local/bin", "/usr/bin", "/bin", "/usr/local/sbin")),
                    "HOME": str(self.workspace),
                    "PYTHONPATH": str(self.workspace),
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            async def collect():
                parts = []
                decoder = codecs.getincrementaldecoder("utf-8")("replace")
                remaining = MAX_COMMAND_OUTPUT_BYTES
                truncated = False
                while chunk := await proc.stdout.read(4096):
                    kept = chunk[:remaining]
                    remaining -= len(kept)
                    truncated |= len(kept) < len(chunk)
                    if kept:
                        parts.append(kept)
                    if on_output and (text := decoder.decode(kept)):
                        await on_output(text)
                if on_output and (tail := decoder.decode(b"", final=True)):
                    await on_output(tail)
                if truncated:
                    marker = b"\n[command output truncated]\n"
                    parts.append(marker)
                    if on_output:
                        await on_output(marker.decode())
                await proc.wait()
                return b"".join(parts)

            try:
                stdout = await asyncio.wait_for(collect(), timeout=float(timeout))
            except asyncio.TimeoutError:
                await self._stop_and_close(proc)
                return WeaponResult(
                    weapon=self.name,
                    success=False,
                    output=f"Command timed out after {timeout}s",
                    error=f"Timeout after {timeout}s",
                    metadata={"command": command, "exit_code": -1},
                )
            except asyncio.CancelledError:
                await self._stop_and_close(proc)
                raise
            except Exception:
                await self._stop_and_close(proc)
                raise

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

    @staticmethod
    async def _stop_and_close(proc):
        ClawCodeAdapter._stop_process(proc)
        # A detached descendant may retain stdout indefinitely. Close the
        # subprocess transport rather than waiting for pipe EOF.
        proc._transport.close()
        try:
            await asyncio.wait_for(proc.wait(), timeout=1)
        except asyncio.TimeoutError:
            log.warning("Subprocess did not exit after termination")

    @staticmethod
    def _stop_process(proc):
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            pass

    def _syntax_check(self, rel_path: str) -> WeaponResult:
        try:
            path = self._safe_path(rel_path)
            if path.suffix != ".py":
                return WeaponResult(weapon=self.name, success=True, output=f"Skipped (not .py): {rel_path}")
            read = self._read_file(rel_path)
            if not read.success:
                return read
            source = read.output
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
