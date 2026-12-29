"""The agent loop: model -> tool calls -> results -> repeat until no tool calls."""
import asyncio
import json
import os

from app.conversation import message_groups, summarize_history
from app.harness.provider_store import redact_secret, secret_variants
from app.harness.tools import MAX_OUTPUT, SCHEMAS, S, schema, validate

MAX_CALLS = 24
MAX_CHARS = 1024 * 1024


def _redact_secret(value, secret: str):
    """Redact long provider keys from text that will be shown to the user."""
    if not secret or len(secret) < 12:
        return value
    if isinstance(value, str):
        return redact_secret(value, secret)
    if isinstance(value, list):
        return [_redact_secret(item, secret) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_secret(item, secret) for item in value)
    if isinstance(value, dict):
        return {_redact_secret(key, secret): _redact_secret(item, secret)
                for key, item in value.items()}
    return value


class _StreamingRedactor:
    """Redact a provider key across text chunks while emitting safe prefixes."""

    def __init__(self, secret: str):
        self.patterns = secret_variants(secret) if secret and len(secret) >= 12 else ()
        self.pending = ""

    def push(self, text: str, *, final: bool = False) -> str:
        safe = self.pending + text
        for pattern in self.patterns:
            safe = safe.replace(pattern, "[redacted]")
        if final or not self.patterns:
            self.pending = ""
            return safe
        overlap = 0
        for pattern in self.patterns:
            for size in range(min(len(pattern) - 1, len(safe)), overlap, -1):
                if safe.endswith(pattern[:size]):
                    overlap = size
                    break
        boundary = len(safe) - overlap
        result, self.pending = safe[:boundary], safe[boundary:]
        return result


def repair(messages: list) -> None:
    """Give interrupted tool calls a result so the history stays valid."""
    messages[:] = [m for g in message_groups(messages, allow_pending=True) for m in g]


class Agent:
    def __init__(self, *, client, config, toolbox, permissions, system, agents=None,
                 skills=None, mcp=None, emit=lambda event: None, checkpoint=lambda: None,
                 tools=None, depth=0, model=None):
        self.client, self.config, self.toolbox = client, config, toolbox
        self.permissions, self.agents, self.skills, self.mcp = permissions, agents or {}, skills, mcp
        self.emit = lambda event: emit(_redact_secret(event, config.api_key))
        self.checkpoint, self.depth = checkpoint, depth
        self.only = tools
        self.model = model or config.model
        self.messages = [{"role": "system", "content": system}]

    def schemas(self) -> list:
        schemas = list(SCHEMAS)
        if self.skills is not None:
            schemas.append(schema("load_skill", "Read a skill's instructions, or one of the "
                                  "Markdown files that belong to it.",
                                  {"name": S, "resource": S}, ["name"]))
        if self.agents and self.depth == 0:
            listing = "; ".join(f"{a.name}: {a.description}" for a in self.agents.values())
            schemas.append(schema("task", f"Run a subagent with its own context. Types: {listing}",
                                  {"agent": S, "prompt": S}, ["agent", "prompt"]))
        if self.mcp:
            schemas += self.mcp.schemas
        if self.only is not None:
            schemas = [s for s in schemas if s["function"]["name"] in self.only]
        return schemas

    async def turn(self, text: str) -> str:
        self.messages.append({"role": "user", "content": text})
        self._checkpoint()
        try:
            answer = await self._loop()
            return _redact_secret(answer, self.config.api_key) if self.depth == 0 else answer
        finally:
            repair(self.messages)
            self._checkpoint()

    def _checkpoint(self) -> None:
        self.checkpoint()

    async def compact(self, threshold: int | None = None) -> bool:
        changed = await summarize_history(self.client, self.messages, self.model,
                                          threshold=threshold or self.config.context_threshold)
        return changed

    async def _loop(self) -> str:
        for _ in range(self.config.max_steps):
            try:
                await self.compact()
            except Exception as exc:       # a failed summary must not end the turn
                self.emit({"type": "notice", "text": f"Compaction failed: {exc}"})
            try:
                text, calls, provider_data = await self._model_step()
            except Exception as exc:
                message = _redact_secret(str(exc), self.config.api_key)
                if message != str(exc):
                    raise RuntimeError(message) from None
                raise
            message = {"role": "assistant", "content": text or None}
            if calls:
                message["tool_calls"] = calls
            if provider_data is not None:
                message["provider_data"] = provider_data
            self.messages.append(message)
            self._checkpoint()
            if not calls:
                return text
            for call in calls:
                ok, output = await self._call(call["function"]["name"],
                                              call["function"]["arguments"])
                self.messages.append({"role": "tool", "tool_call_id": call["id"],
                                      "content": json.dumps({"success": ok, "output": output})})
                self._checkpoint()
        raise RuntimeError(f"Stopped after {self.config.max_steps} steps. Say 'continue' to go on.")

    async def _model_step(self) -> tuple[str, list, dict | None]:
        text, calls, finish, size, provider_data = [], {}, None, 0, None
        display_redactor = _StreamingRedactor(self.config.api_key)
        try:
            async for chunk in self.client.stream_chunks(self.model, self.messages, self.schemas()):
                if not chunk.get("choices"):
                    continue
                choice = chunk["choices"][0]
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if "provider_data" in delta:
                    provider_data = delta["provider_data"]
                if content := delta.get("content"):
                    size += len(content)
                    if size > MAX_CHARS:
                        raise RuntimeError("Model response exceeds the size limit")
                    text.append(content)
                    if self.depth == 0 and (visible := display_redactor.push(content)):
                        self.emit({"type": "text", "text": visible})
                for part in delta.get("tool_calls") or []:
                    call = calls.setdefault(part.get("index", 0), {
                        "id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    call["id"] = call["id"] or part.get("id") or ""
                    fn = part.get("function") or {}
                    call["function"]["name"] += fn.get("name") or ""
                    call["function"]["arguments"] += fn.get("arguments") or ""
                    for key, value in part.items():
                        if key not in {"index", "id", "type", "function"}:
                            old = call.get(key)
                            if isinstance(old, dict) and isinstance(value, dict):
                                call[key] = {**old, **value}
                            elif key not in call:
                                call[key] = value
                    for key, value in fn.items():
                        if key not in {"name", "arguments"} and key not in call["function"]:
                            call["function"][key] = value
                    size += len(fn.get("arguments") or "")
                    if size > MAX_CHARS:
                        raise RuntimeError("Model response exceeds the size limit")
                if len(calls) > MAX_CALLS:
                    raise RuntimeError("Model response exceeds the size limit")
        finally:
            if self.depth == 0 and (visible := display_redactor.push("", final=True)):
                self.emit({"type": "text", "text": visible})
        if finish == "length":
            raise RuntimeError("Model response was cut off; no tools were run. Raise max_tokens.")
        if finish is None:
            raise RuntimeError("Model stream ended early; no tools were run")
        ordered = [calls[i] for i in sorted(calls)]
        ids = {c["id"] for c in ordered}
        if len(ids) != len(ordered) or any(not c["id"] or not c["function"]["name"]
                                           for c in ordered):
            raise RuntimeError("Invalid tool calls from the model; no tools were run")
        response_text = "".join(text)
        return response_text, ordered, provider_data

    async def _call(self, name: str, raw: str) -> tuple[bool, str]:
        try:
            args = json.loads(raw or "{}")
        except json.JSONDecodeError:
            return False, "Arguments were not valid JSON"
        if _contains_secret(args, self.config.api_key):
            return False, "Tool arguments contain the provider key; no tools were run"
        available = {s["function"]["name"]: s["function"] for s in self.schemas()}
        if name not in available:
            return False, f"Unknown or unavailable tool: {name}"
        is_mcp = bool(self.mcp) and name in self.mcp.tools
        if is_mcp:
            if not isinstance(args, dict):
                return False, "Arguments must be a JSON object"
        elif error := validate(available[name]["parameters"], args):
            return False, error
        label = "" if self.depth == 0 else "subagent "
        try:
            target = (args.get("command") if name == "run_command"
                      else self.toolbox.relative(args["path"]) if "path" in args
                      else json.dumps(args)[:200] if is_mcp else "")
            self.emit({"type": "tool", "name": label + name, "target": target})
            blocked = await self._hooks("pre_tool", name, args)
            if blocked is not None:
                return False, f"Blocked by hook: {blocked}"
            if name in {"write_file", "edit_file"}:
                detail = self.toolbox.diff(name, args)     # fails early if invalid
            else:
                detail = json.dumps(args, indent=2)
            local_venv_bin = self.toolbox.workspace / ".venv" / "bin"
            if name == "run_command" and self.toolbox.use_project_venv and local_venv_bin.is_dir():
                detail += (f"\nPATH starts with {local_venv_bin}; project virtualenv commands "
                           "can take precedence over system commands.")
            allowed, reason = self.permissions.check(
                name, target, _redact_secret(detail, self.config.api_key),
                display_target=_redact_secret(target, self.config.api_key))
            if not allowed:
                return False, reason
            if name == "task":
                ok, output = await self._subagent(args["agent"], args["prompt"])
            elif name == "load_skill":
                ok, output = True, self.skills.load(args["name"], args.get("resource"),
                                               by_user=False)
            elif is_mcp:
                ok, output = await self.mcp.call(name, args)
            else:
                streamed_output = []

                async def show(part):
                    streamed_output.append(part)

                ok, output = await self.toolbox.run(name, args, on_output=show,
                                                    denied=self.permissions.denied)
                if streamed_output:
                    self.emit({"type": "output", "text": "".join(streamed_output)})
            note = await self._hooks("post_tool", name, args)
            if note:
                output += f"\n[post_tool hook]\n{note}"
        except Exception as exc:
            ok, output = False, f"{type(exc).__name__}: {exc}"
        if name != "load_skill" and len(output) > MAX_OUTPUT:
            # Keep the end too: test summaries and errors usually live there.
            output = output[:MAX_OUTPUT // 2] + "\n[... truncated ...]\n" + output[-MAX_OUTPUT // 2:]
        self.emit({"type": "result", "name": label + name, "ok": ok, "output": output})
        return ok, output

    async def _subagent(self, kind: str, prompt: str) -> tuple[bool, str]:
        agent = self.agents.get(kind)
        if agent is None:
            return False, f"Unknown agent. Choose from: {', '.join(self.agents)}"
        child = Agent(client=self.client, config=self.config, toolbox=type(self.toolbox)(
                          self.toolbox.workspace,
                          use_project_venv=self.toolbox.use_project_venv),
                      permissions=self.permissions, skills=self.skills, mcp=self.mcp,
                      emit=self.emit, tools=agent.tools, depth=1,
                      model=self.config.subagent_model or self.model,
                      system=self.messages[0]["content"] + "\n\n## Your role\n" + agent.prompt)
        return True, await child.turn(prompt) or "(no report)"

    async def _hooks(self, event: str, tool: str, args: dict) -> str | None:
        """Run your own hooks. pre_tool: exit 2 blocks. post_tool: failures are reported."""
        from fnmatch import fnmatchcase
        notes = []
        for hook in self.config.hooks.get(event, []):
            if not any(fnmatchcase(tool, p) for p in hook.get("match", "*").split("|")):
                continue
            proc = await asyncio.create_subprocess_shell(
                hook["command"], cwd=str(self.toolbox.workspace), env=dict(os.environ),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT)
            payload = json.dumps({"event": event, "tool": tool, "args": args}).encode()
            try:
                out, _ = await asyncio.wait_for(proc.communicate(payload), hook.get("timeout", 60))
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return f"hook timed out: {hook['command']}"
            message = out.decode("utf-8", "replace")[:4000]
            if event == "pre_tool" and proc.returncode == 2:
                return message or hook["command"]
            if event == "post_tool" and proc.returncode != 0:
                notes.append(message)
        return "\n".join(notes) if notes else None


def _contains_secret(value, secret: str) -> bool:
    """Detect a long provider key in tool arguments without changing the arguments."""
    if not secret or len(secret) < 12:
        return False
    if isinstance(value, str):
        return _redact_secret(value, secret) != value
    if isinstance(value, (list, tuple)):
        return any(_contains_secret(item, secret) for item in value)
    if isinstance(value, dict):
        return any(_contains_secret(key, secret) or _contains_secret(item, secret)
                   for key, item in value.items())
    return False
