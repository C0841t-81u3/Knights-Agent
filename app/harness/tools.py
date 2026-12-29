"""Built-in tools. File and shell safety comes from ClawCodeAdapter."""
import asyncio
import difflib
import os
import re
from fnmatch import fnmatchcase
from pathlib import Path

from app.weapons.approvals import ApprovalSession
from app.weapons.clawcode import MAX_FILE_BYTES, ClawCodeAdapter

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build",
             ".pytest_cache", ".mypy_cache"}
SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|^KNIGHTS_", re.I)
MAX_OUTPUT = 30000
S, I, B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}


def schema(name, description, properties, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(required), "additionalProperties": False}}}


TODO_ITEMS = {"type": "array", "items": {"type": "object", "properties": {
    "content": S, "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}},
    "required": ["content", "status"]}}

SCHEMAS = [
    schema("read_file", "Read a UTF-8 file. Lines are prefixed with 'number<TAB>'; the prefix "
           "is not part of the file. Use offset/limit for large files.",
           {"path": S, "offset": I, "limit": I}, ["path"]),
    schema("list_files", "List files, optionally matching a glob such as 'src/*.py' or '*.ts'.",
           {"pattern": S}),
    schema("search_text", "Search file contents with a regular expression.",
           {"regex": S, "pattern": S}, ["regex"]),
    schema("edit_file", "Replace exact text in a file you have read. 'old' must be unique "
           "unless replace_all is true.", {"path": S, "old": S, "new": S, "replace_all": B},
           ["path", "old", "new"]),
    schema("write_file", "Create a file, or overwrite one you have read.",
           {"path": S, "content": S}, ["path", "content"]),
    schema("run_command", "Run a shell command in the project. Timeout in seconds (max 600).",
           {"command": S, "timeout": I}, ["command"]),
    schema("todo_write", "Replace your task list. Use it for work with three or more steps; "
           "keep exactly one item in_progress.", {"todos": TODO_ITEMS}, ["todos"]),
]

TYPES = {"string": str, "integer": int, "boolean": bool, "array": list, "object": dict}


def validate(parameters: dict, args) -> str:
    """Return an error message, or an empty string when the arguments are valid."""
    if not isinstance(args, dict):
        return "Arguments must be a JSON object"
    missing = set(parameters.get("required", [])) - set(args)
    if missing:
        return f"Missing arguments: {', '.join(sorted(missing))}"
    properties = parameters.get("properties", {})
    if parameters.get("additionalProperties") is False and set(args) - set(properties):
        return f"Unexpected arguments: {', '.join(sorted(set(args) - set(properties)))}"
    for key, value in args.items():
        kind = TYPES.get(properties.get(key, {}).get("type"))
        if kind and (not isinstance(value, kind) or (kind is int and isinstance(value, bool))):
            return f"Argument {key} has the wrong type"
    return ""


class Toolbox:
    def __init__(self, workspace: Path, *, use_project_venv: bool = False):
        self.workspace = workspace.resolve()
        self.use_project_venv = use_project_venv is True
        # The harness gate has already approved anything that reaches the adapter.
        self.adapter = ClawCodeAdapter({}, approvals=ApprovalSession(lambda *_: "y"))
        self.adapter.set_workspace(self.workspace)
        self.seen: dict[str, str] = {}   # path -> content the model last saw
        self.todos: list = []

    # -- helpers ---------------------------------------------------------
    def relative(self, path: str) -> str:
        """Normalise a path so './a' and 'x/../a' match the same rules."""
        resolved = (self.workspace / path).resolve()
        if resolved.is_relative_to(self.workspace):
            return resolved.relative_to(self.workspace).as_posix()
        return path

    def _read(self, path: str) -> str:
        result = self.adapter._read_file(path)
        if not result.success:
            raise ValueError(result.error)
        return result.output

    def files(self, pattern: str = "", denied=lambda _: False):
        for root, dirs, names in os.walk(self.workspace):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for name in sorted(names):
                relative = (Path(root) / name).relative_to(self.workspace).as_posix()
                if pattern and not (fnmatchcase(relative, pattern) or fnmatchcase(name, pattern)):
                    continue
                try:
                    self.adapter._tool_path(relative)
                except (OSError, ValueError, RuntimeError):
                    continue
                if not denied(relative):
                    yield relative

    def proposed(self, name: str, args: dict) -> tuple[str, str]:
        """Work out a file change. Returns (old, new), raising if it is invalid."""
        path = self.relative(args["path"])
        exists = (self.workspace / path).exists()
        old = self._read(path) if exists else ""
        if exists and self.seen.get(path) != old:
            raise ValueError("Read the file first (it is unread or changed since you read it)")
        if name == "write_file":
            return old, args["content"]
        if not exists:
            raise ValueError("File not found")
        count = old.count(args["old"]) if args["old"] else 0
        if count == 0 or (count > 1 and not args.get("replace_all")):
            raise ValueError(f"'old' matched {count} times; it must match exactly once")
        return old, old.replace(args["old"], args["new"])

    def diff(self, name: str, args: dict) -> str:
        old, new = self.proposed(name, args)
        path = self.relative(args["path"])
        return "".join(difflib.unified_diff(
            old.splitlines(True), new.splitlines(True), f"a/{path}", f"b/{path}"))

    # -- tools -----------------------------------------------------------
    async def run(self, name: str, args: dict, *, on_output=None, denied=lambda _t, _p: False):
        if name == "read_file":
            path = self.relative(args["path"])
            content = await asyncio.to_thread(self._read, path)
            self.seen[path] = content
            lines = content.splitlines()
            start = max(args.get("offset", 1), 1)
            limit = max(args.get("limit", 2000), 1)
            shown, size, number = [], 0, start - 1
            for number, line in enumerate(lines[start - 1:start - 1 + limit], start):
                entry = f"{number}\t{line[:2000]}"
                size += len(entry) + 1
                if size > MAX_OUTPUT - 200:
                    number -= 1
                    break
                shown.append(entry)
            if number < len(lines):
                shown.append(f"[{len(lines) - number} more lines; continue with offset={number + 1}]")
            return True, "\n".join(shown) or "(empty)"
        if name == "list_files":
            def collect():
                found = list(self.files(args.get("pattern", ""),
                                        lambda p: denied("list_files", p)))
                extra = f"\n[{len(found) - 500} more]" if len(found) > 500 else ""
                return "\n".join(found[:500]) + extra
            return True, await asyncio.to_thread(collect) or "No matching files"
        if name == "search_text":
            try:
                regex = re.compile(args["regex"])
            except re.error as exc:
                return False, f"Invalid regex: {exc}"

            def search():
                matches = []
                for path in self.files(args.get("pattern", ""), lambda p: denied("read_file", p)):
                    try:
                        if (self.workspace / path).stat().st_size > MAX_FILE_BYTES:
                            continue
                        text = self._read(path)
                    except (OSError, ValueError):
                        continue
                    for number, line in enumerate(text.splitlines(), 1):
                        if regex.search(line[:2000]):
                            matches.append(f"{path}:{number}:{line[:300]}")
                            if len(matches) >= 200:
                                return "\n".join(matches) + "\n[more matches omitted]"
                return "\n".join(matches)
            return True, await asyncio.to_thread(search) or "No matches"
        if name in {"write_file", "edit_file"}:
            path = self.relative(args["path"])
            old, new = await asyncio.to_thread(self.proposed, name, args)
            expected = old if (self.workspace / path).exists() else None
            result = await self.adapter.write_file_async(path, new, expected=expected)
            if result.success:
                self.seen[path] = new
            return result.success, result.output or result.error
        if name == "run_command":
            timeout = min(max(args.get("timeout", 120), 1), 600)
            env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
            local = self.workspace / ".venv" / "bin"
            if self.use_project_venv and local.is_dir():
                env["PATH"] = f"{local}{os.pathsep}{env.get('PATH', '')}"
            result = await self.adapter._bash_exec(args["command"], timeout,
                                                   on_output=on_output, env=env)
            code = result.metadata.get("exit_code")
            text = result.output or result.error or ""
            return result.success, f"{text}\n[exit code {code}]" if code is not None else text
        if name == "todo_write":
            todos = args["todos"]
            if any(not isinstance(t, dict) or not isinstance(t.get("content"), str)
                   or t.get("status") not in {"pending", "in_progress", "completed"}
                   for t in todos):
                return False, "Each todo needs content and a valid status"
            self.todos = todos
            return True, self.render_todos()
        return False, "Unknown tool"

    def render_todos(self) -> str:
        marks = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}
        return "\n".join(f"{marks[t['status']]} {t['content']}" for t in self.todos) or "(empty)"
