"""Interactive, single-loop terminal agent."""
import argparse
import asyncio
import json
import sys
from pathlib import Path

from app.config import settings
from app.conversation import SessionStore, project_system_prompt, summarize_history
from app.harness.provider_store import redact_secret, validate_key_separation
from app.skills import SkillRegistry
from app.weapons.clawcode import ClawCodeAdapter


def tool_schema(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False},
    }}


STRING = {"type": "string"}
MAX_TOOL_ROUNDS = 16
MAX_CALLS_PER_ROUND = 16
MAX_RESPONSE_CHARS = 1024 * 1024


def _redact_value(value, secret: str):
    if not secret:
        return value
    if isinstance(value, str):
        return redact_secret(value, secret)
    if isinstance(value, list):
        return [_redact_value(item, secret) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item, secret) for item in value)
    if isinstance(value, dict):
        return {_redact_value(key, secret): _redact_value(item, secret)
                for key, item in value.items()}
    return value
TOOLS = [
    tool_schema("read_file", "Read a UTF-8 file.", {"path": STRING}, ["path"]),
    tool_schema("list_files", "List workspace files.", {}, []),
    tool_schema("search_text", "Find literal text in workspace files.",
                {"text": STRING}, ["text"]),
    tool_schema("edit_file", "Replace exactly one occurrence of old with new.",
                {"path": STRING, "old": STRING, "new": STRING}, ["path", "old", "new"]),
    tool_schema("write_file", "Write or replace a file.",
                {"path": STRING, "content": STRING}, ["path", "content"]),
    tool_schema("run_command", "Run a shell command after approval.",
                {"command": STRING}, ["command"]),
]
SKILL_TOOL = tool_schema(
    "load_skill",
    "Read a skill's instructions by name. Optionally read a Markdown resource "
    "under its references/ directory after loading the skill.",
    {"name": STRING, "resource": STRING}, ["name"],
)

SYSTEM = """You are a coding assistant working in the current directory.
Use the available tools to inspect and modify files. Read files before editing.
Edits, writes and commands require user approval. Respect denied operations.
Declare dependencies to the user if needed. Do not install into system Python.
"""


async def dispatch(adapter: ClawCodeAdapter, name: str, args: dict, on_output=None, *, skills=None) -> dict:
    """Execute a validated tool call through the existing permission checks."""
    available = [*TOOLS, SKILL_TOOL] if skills is not None else TOOLS
    schema = next((t["function"]["parameters"] for t in available
                   if t["function"]["name"] == name), None)
    if schema is None:
        return {"success": False, "output": "Unknown tool"}
    if (not isinstance(args, dict) or not set(schema["required"]).issubset(args)
            or not set(args).issubset(schema["properties"])
            or any(not isinstance(v, str) for v in args.values())):
        return {"success": False, "output": "Invalid tool arguments"}
    try:
        if name == "load_skill":
            content = await asyncio.to_thread(skills.load, args["name"], args.get("resource"))
            return {"success": True, "output": content}
        elif name == "read_file":
            result = await asyncio.to_thread(adapter._read_file, args["path"])
        elif name == "list_files":
            result = await asyncio.to_thread(adapter._list_workspace)
        elif name == "write_file":
            result = await adapter.write_file_async(args["path"], args["content"])
        elif name == "run_command":
            result = await adapter._bash_exec(args["command"], on_output=on_output)
        elif name == "edit_file":
            read = await asyncio.to_thread(adapter._read_file, args["path"])
            if not read.success:
                result = read
            elif not args["old"] or read.output.count(args["old"]) != 1:
                return {"success": False, "output": "Old string must occur exactly once"}
            else:
                content = read.output.replace(args["old"], args["new"], 1)
                result = await adapter.write_file_async(args["path"], content, expected=read.output)
        else:
            listing = await asyncio.to_thread(adapter._list_workspace)
            matches = []
            if not args["text"]:
                return {"success": False, "output": "Search text cannot be empty"}
            for path in listing.output or []:
                read = await asyncio.to_thread(adapter._read_file, path)
                if read.success:
                    for number, line in enumerate(read.output.splitlines(), 1):
                        if args["text"] in line:
                            matches.append(f"{path}:{number}:{line[:500]}")
                            if len(matches) >= 200:
                                return {"success": True, "output": "\n".join(matches),
                                        "truncated": True}
            return {"success": listing.success, "output": "\n".join(matches)}
        return {"success": result.success, "output": result.output or result.error,
                "metadata": result.metadata}
    except (OSError, ValueError, RuntimeError) as exc:
        return {"success": False, "output": str(exc)}


async def agent_turn(client, adapter, messages, model, *, checkpoint=None, context_threshold=24000,
                     skills=None):
    """Yield text and tool events until the model returns without tool calls."""
    secret = getattr(client, "api_key", "")

    def save_checkpoint():
        messages[:] = _redact_value(messages, secret)
        if checkpoint:
            checkpoint()

    for _ in range(MAX_TOOL_ROUNDS):
        if await summarize_history(client, messages, model, threshold=context_threshold):
            save_checkpoint()
        text = []
        calls = {}
        finish = None
        response_chars = 0
        tools = [*TOOLS, SKILL_TOOL] if skills is not None else TOOLS
        async for chunk in client.stream_chunks(model=model, messages=messages, tools=tools):
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            if content := delta.get("content"):
                response_chars += len(content)
                if response_chars > MAX_RESPONSE_CHARS:
                    raise RuntimeError("Model response exceeds size limit")
                text.append(content)
                if not secret:
                    yield {"type": "text", "content": content}
            for part in delta.get("tool_calls") or []:
                if len(calls) >= MAX_CALLS_PER_ROUND and part["index"] not in calls:
                    raise RuntimeError("Too many tool calls in one response")
                index = part["index"]
                call = calls.setdefault(index, {"id": "", "type": "function",
                                               "function": {"name": "", "arguments": ""}})
                call["id"] += part.get("id") or ""
                fn = part.get("function") or {}
                call["function"]["name"] += fn.get("name") or ""
                call["function"]["arguments"] += fn.get("arguments") or ""
                if len(call["function"]["arguments"]) > MAX_RESPONSE_CHARS:
                    raise RuntimeError("Tool arguments exceed size limit")
        if finish == "length":
            raise RuntimeError("Model response was truncated; no tools were executed")
        response_text = redact_secret("".join(text), secret)
        message = {"role": "assistant", "content": response_text or None}
        if secret and response_text:
            yield {"type": "text", "content": response_text}
        if not calls:
            messages.append(message)
            save_checkpoint()
            return
        ordered = _redact_value([calls[i] for i in sorted(calls)], secret)
        if finish not in {"tool_calls", "stop"} or any(
            not c["id"] or not c["function"]["name"] for c in ordered
        ):
            raise RuntimeError("Incomplete tool call; no tools were executed")
        if len({c["id"] for c in ordered}) != len(ordered):
            raise RuntimeError("duplicate tool call IDs; no tools were executed")
        message["tool_calls"] = ordered
        messages.append(message)
        save_checkpoint()
        for call in ordered:
            fn = call["function"]
            yield {"type": "tool_start", "name": fn["name"], "arguments": fn["arguments"]}
            try:
                args = json.loads(fn["arguments"])
            except json.JSONDecodeError:
                result = {"success": False, "output": "Invalid JSON arguments"}
            else:
                if fn["name"] == "run_command":
                    queue = asyncio.Queue()

                    async def execute_command():
                        try:
                            return await dispatch(adapter, fn["name"], args, queue.put)
                        finally:
                            await queue.put(None)

                    task = asyncio.create_task(execute_command())
                    command_output = []
                    try:
                        while (part := await queue.get()) is not None:
                            if secret:
                                command_output.append(part)
                            else:
                                yield {"type": "command_output", "content": part}
                        result = await task
                    finally:
                        if not task.done():
                            task.cancel()
                            await asyncio.gather(task, return_exceptions=True)
                    if secret and (output := redact_secret("".join(command_output), secret)):
                        yield {"type": "command_output", "content": output}
                else:
                    result = await dispatch(adapter, fn["name"], args, skills=skills)
            output = result.get("output")
            result = _redact_value(result, secret)
            output = result.get("output")
            if fn["name"] != "load_skill" and isinstance(output, str) and len(output) > 25000:
                result = {**result, "output": output[:25000], "truncated": True}
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, default=str)})
            save_checkpoint()
            yield {"type": "tool_result", "name": fn["name"],
                   "result": _redact_value(result, secret)}
    raise RuntimeError("Interactive tool round limit reached")


async def chat(client, workspace: Path, model: str, *, resume=None, context_threshold=24000):
    secret = getattr(client, "api_key", "")

    def clean(value):
        return redact_secret(str(value), secret)

    adapter = ClawCodeAdapter({})
    adapter.set_workspace(workspace)
    skills = SkillRegistry(workspace)
    store = SessionStore(workspace)
    if resume:
        session_id, history = store.load(resume)
    else:
        session_id, history = store.new_id(), []
    messages = [{"role": "system", "content": project_system_prompt(workspace, SYSTEM) + skills.catalog()},
                *history]

    def checkpoint():
        messages[:] = _redact_value(messages, getattr(client, "api_key", ""))
        store.save(session_id, messages)

    checkpoint()
    print(clean(f"Knights · {workspace} · session {session_id}"), flush=True)
    print("/save, /sessions, /resume [id|latest], /exit", flush=True)
    while True:
        try:
            user = await asyncio.to_thread(input, "you> ")
        except (EOFError, KeyboardInterrupt):
            return
        if user.strip() == "/exit":
            return
        command = user.strip().split()
        if command and command[0] in {"/save", "/sessions", "/resume"}:
            try:
                if command == ["/save"]:
                    checkpoint()
                    print(clean(f"Saved {session_id}"), flush=True)
                elif command == ["/sessions"]:
                    print(clean("\n".join(store.list_ids()) or "No saved sessions"), flush=True)
                elif command[0] == "/resume" and len(command) <= 2:
                    requested = command[1] if len(command) == 2 else "latest"
                    if requested == "latest":
                        # The current session is already open. Prefer the latest other one.
                        others = [sid for sid in store.list_ids() if sid != session_id]
                        requested = others[0] if others else session_id
                    loaded_id, history = store.load(requested)
                    system = project_system_prompt(workspace, SYSTEM) + skills.catalog()
                    session_id = loaded_id
                    messages[:] = [{"role": "system", "content": system}, *history]
                    checkpoint()
                    print(clean(f"Resumed {session_id}"), flush=True)
                else:
                    print("Usage: /save | /sessions | /resume [id|latest]", flush=True)
            except (OSError, ValueError) as exc:
                print(f"Session error: {clean(exc)}", file=sys.stderr, flush=True)
            continue
        if not user.strip():
            continue
        messages.append({"role": "user", "content": user})
        checkpoint()
        print("agent> ", end="", flush=True)
        streamed_command = False
        try:
            async for event in agent_turn(client, adapter, messages, model,
                                          checkpoint=checkpoint, context_threshold=context_threshold,
                                          skills=skills):
                if event["type"] == "text":
                    print(event["content"], end="", flush=True)
                elif event["type"] == "command_output":
                    streamed_command = True
                    print(event["content"], end="", flush=True)
                elif event["type"] == "tool_start":
                    streamed_command = False
                    print(f"\n[{event['name']}] {event['arguments']}", flush=True)
                elif event["type"] == "tool_result":
                    result = event["result"]
                    if event["name"] == "run_command" and streamed_command:
                        print(f"\n[{'ok' if result['success'] else 'failed'}]", flush=True)
                        continue
                    print(f"[{'ok' if result['success'] else 'failed'}] "
                          f"{str(result.get('output', ''))[:2000]}", flush=True)
        except Exception as exc:
            print(f"\nError: {redact_secret(str(exc), getattr(client, 'api_key', ''))}",
                  file=sys.stderr, flush=True)
            return
        print(flush=True)


def main():
    parser = argparse.ArgumentParser(description="Interactive coding agent for the current directory")
    parser.add_argument("--model", default=settings.model_medium)
    parser.add_argument("--resume", nargs="?", const="latest", metavar="SESSION_ID",
                        help="Resume a saved session (latest if no ID is given)")
    parser.add_argument("--context-threshold", type=int, default=24000, metavar="TOKENS",
                        help="Approximate token count that triggers history summarization")
    args = parser.parse_args()
    if args.context_threshold < 1:
        parser.error("--context-threshold must be positive")
    if not settings.openrouter_api_key:
        parser.error("Set OPENROUTER_API_KEY in the process environment")
    try:
        validate_key_separation(settings.openrouter_api_key, args.model)
    except RuntimeError as exc:
        parser.error(str(exc))

    async def run():
        from app.llm.client import OpenRouterClient
        client = OpenRouterClient()
        try:
            await chat(client, Path.cwd(), args.model, resume=args.resume,
                       context_threshold=args.context_threshold)
        finally:
            await client.close()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Session error: {redact_secret(str(exc), settings.openrouter_api_key)}\n")


if __name__ == "__main__":
    main()
