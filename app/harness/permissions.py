"""One permission gate for every tool call, including subagents and MCP."""
import re
from fnmatch import fnmatchcase

READ_TOOLS = {"read_file", "list_files", "search_text", "todo_write", "load_skill", "task"}
EDIT_TOOLS = {"write_file", "edit_file"}
MODES = ("default", "accept-edits", "plan")
SHELL_META = re.compile(r"[;&|`$()<>\n\r]")
SHELL_SPLIT = re.compile(r"&&|\|\||[;|&\n()`]")


def parse_rule(rule: str) -> tuple[str, str | None]:
    match = re.fullmatch(r"([\w*-]+)(?:\((.*)\))?", rule.strip(), re.S)
    if not match:
        raise ValueError(f"Invalid permission rule: {rule!r}")
    return match[1], match[2]


class Permissions:
    def __init__(self, mode="default", allow=(), deny=(), ask=None):
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.allow_rules = [parse_rule(r) for r in allow]
        self.deny_rules = [parse_rule(r) for r in deny]
        self.ask = ask          # callable(title, detail) -> "y" | "n" | "a"
        self.session: set[tuple] = set()

    def denied(self, tool: str, target: str) -> bool:
        # Deny rules also check each part of a compound command (best effort).
        parts = [target]
        if tool == "run_command":
            parts += [p.strip() for p in SHELL_SPLIT.split(target) if p.strip()]
        return any(fnmatchcase(tool, name) and (pattern is None or
                   any(fnmatchcase(p, pattern) for p in parts))
                   for name, pattern in self.deny_rules)

    def _allowed(self, tool: str, target: str) -> bool:
        for name, pattern in self.allow_rules:
            if not fnmatchcase(tool, name):
                continue
            if pattern is None:
                return True
            # "pytest*" must not also allow "pytest; rm -rf ~".
            if tool == "run_command" and target != pattern and SHELL_META.search(target):
                continue
            if fnmatchcase(target, pattern):
                return True
        return False

    def check(self, tool: str, target: str, detail: str, *,
              display_target: str | None = None) -> tuple[bool, str]:
        """Return (allowed, reason)."""
        if self.denied(tool, target):
            return False, "Blocked by a deny rule"
        if tool in READ_TOOLS:
            return True, ""
        if self.mode == "plan":
            return False, "Plan mode is read-only. Present the plan instead."
        if self._allowed(tool, target):
            return True, ""
        if tool in EDIT_TOOLS:
            if self.mode == "accept-edits":
                return True, ""
            key = ("edits",)
        else:
            key = (tool, target) if tool == "run_command" else (tool,)
        if key in self.session:
            return True, ""
        if self.ask is None:
            return False, "Needs approval, and no one can be asked (non-interactive)"
        answer = self.ask(f"{tool}: {display_target if display_target is not None else target}",
                          detail).strip().lower()
        if answer in {"a", "always"}:
            self.session.add(key)
            return True, ""
        if answer in {"y", "yes"}:
            return True, ""
        return False, "The user denied this operation"
