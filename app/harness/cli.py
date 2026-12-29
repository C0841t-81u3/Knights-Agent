"""`knights`: the interactive harness."""
import argparse
import asyncio
import signal
import sys
from pathlib import Path

from app.conversation import SessionStore
from app.harness.agent import Agent, repair
from app.harness.config import load_config, user_home
from app.harness.context import SYSTEM, load_agents, load_commands, load_instructions
from app.harness.importer import add_skill
from app.harness.providers import create_provider
from app.harness.mcp import MCPHub
from app.harness.permissions import MODES, Permissions
from app.harness.provider_store import redact_secret
from app.harness.tools import Toolbox
from app.skills import SkillRegistry

HELP = """/help                 this list
/mode [default|accept-edits|plan]   change permissions (/plan is a shortcut)
/init                 write an AGENTS.md for this project
/remember <note>      add a note to .knights/memory.md
/compact              summarise older history now
/clear                start a new session
/sessions  /resume [id]   saved sessions
knights setup          configure a provider and model
knights config ...     JSON provider commands: add, test, list, models, remove
knights models         list models for the active provider
/skills  /agents  /cost  /todos  /exit
/<skill> [request]    run a skill; /<command> [args] runs .knights/commands/<command>.md"""

INIT_PROMPT = ("Inspect this project and write a short AGENTS.md: how to install, run and test "
               "it, the layout, and conventions you can see. Only state what you verified in "
               "the files. If AGENTS.md exists, read it and improve it.")


def clean(text: str) -> str:
    """Stop model or command output from sending terminal control codes."""
    return "".join(c if c.isprintable() or c in "\n\t" else "?" for c in text)


def ask_user(title: str, detail: str) -> str:
    if not sys.stdin.isatty():
        return "n"
    print(f"\n--- Allow {clean(title)} ?\n{clean(detail)}", flush=True)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        return input("[y]es / [N]o / [a]lways this session: ")
    except (EOFError, KeyboardInterrupt):
        raise asyncio.CancelledError
    finally:
        signal.signal(signal.SIGINT, previous)


def printer():
    streamed = {"output": False}

    def emit(event):
        kind = event["type"]
        if kind == "text":
            print(clean(event["text"]), end="", flush=True)
        elif kind == "output":
            streamed["output"] = True
            print(clean(event["text"]), end="", flush=True)
        elif kind == "tool":
            streamed["output"] = False
            print(clean(f"\n> {event['name']} {event['target'][:200]}"), flush=True)
        elif kind == "result":
            if event["name"].endswith("todo_write"):
                print(clean(event["output"]), flush=True)
            elif not event["ok"]:
                detail = "" if streamed["output"] else event["output"][:600]
                print(clean(f"  failed {detail}"), flush=True)
        elif kind == "notice":
            print(clean(event["text"]), flush=True)
    return emit


class Session:
    def __init__(self, workspace: Path, config, *, client=None, mode="default",
                 ask=ask_user, emit=None):
        self.workspace, self.config, self.home = workspace.resolve(), config, user_home()
        self.client = client or create_provider(config)
        self.permissions = Permissions(mode, config.allow, config.deny, ask)
        self.emit = emit or printer()
        packs = config.skill_packs
        if packs is None:    # design skills only where there is a frontend
            frontend = any((self.workspace / f).is_file() for f in ("package.json", "index.html"))
            packs = ["design"] if frontend else []
        self.skills = SkillRegistry(self.workspace, home=self.home, packs=packs)
        self.agents = load_agents(self.workspace, self.home)
        self.commands = load_commands(self.workspace, self.home)
        self.mcp = MCPHub()
        self.store = SessionStore(self.workspace)
        self.new()

    def system(self) -> str:
        mode = ("\nYou are in PLAN MODE: investigate, then present a numbered plan. "
                "Do not try to change anything.") if self.permissions.mode == "plan" else ""
        return "\n\n".join(p for p in (
            SYSTEM + mode, f"Project directory: {self.workspace}",
            load_instructions(self.workspace, self.home), self.skills.catalog()) if p)

    def new(self, history=None, session_id=None):
        self.id = session_id or self.store.new_id()
        self.agent = Agent(client=self.client, config=self.config,
                           toolbox=Toolbox(self.workspace,
                                           use_project_venv=self.config.use_project_venv),
                           permissions=self.permissions, system=self.system(), agents=self.agents,
                           skills=self.skills, mcp=self.mcp, emit=self.emit, checkpoint=self.save)
        self.agent.messages += history or []

    def save(self):
        if len(self.agent.messages) > 1:
            self.store.save(self.id, self.agent.messages)

    async def send(self, text: str) -> str:
        self.agent.messages[0] = {"role": "system", "content": self.system()}
        return await self.agent.turn(text)

    async def command(self, line: str) -> str | None:
        """Handle a slash command. Returns text to print."""
        name, _, rest = line[1:].partition(" ")
        rest = rest.strip()
        if name == "help":
            return HELP
        if name in {"mode", "plan"}:
            mode = "plan" if name == "plan" else rest
            if mode not in MODES:
                return f"Mode is {self.permissions.mode}. Choose: {', '.join(MODES)}"
            self.permissions.mode = mode
            return f"Mode: {mode}"
        if name == "remember" and rest:
            adapter = self.agent.toolbox.adapter
            path = ".knights/memory.md"
            read = adapter._read_file(path)
            result = await adapter.write_file_async(
                path, (read.output if read.success else "") + f"- {rest}\n")
            return "Remembered" if result.success else result.error
        if name == "compact":
            return "Compacted" if await self.agent.compact(1) else "Nothing to compact yet"
        if name == "clear":
            self.new()
            return f"New session {self.id}"
        if name == "sessions":
            return "\n".join(self.store.list_ids()) or "No saved sessions"
        if name == "resume":
            others = [i for i in self.store.list_ids() if i != self.id]
            if not rest and not others:
                return "No other session to resume"
            session_id, history = self.store.load(rest or others[0])
            self.new(history, session_id)
            return f"Resumed {session_id}"
        if name == "skills":
            return "\n".join(f"/{s.name}: {s.description[:90]}" for s in self.skills.skills.values())
        if name == "agents":
            return "\n".join(f"{a.name}: {a.description}" for a in self.agents.values())
        if name == "cost":
            return f"Tokens used this run: {self.client.tokens_used:,}"
        if name == "todos":
            return self.agent.toolbox.render_todos()
        if name == "init":
            await self.send(INIT_PROMPT)
            return ""
        if name in self.commands:
            await self.send(self.commands[name].replace("$ARGUMENTS", rest))
            return ""
        if name in self.skills.skills:
            await self.send(f"Follow this skill.\n\n{self.skills.load(name)}\n\nRequest: {rest}")
            return ""
        return f"Unknown command /{name}. Try /help"


def repl(session: Session, runner: asyncio.Runner):
    print(f"Knights · {session.config.model} · {session.workspace}\n/help for commands", flush=True)
    while True:
        try:
            line = input(f"\n{session.permissions.mode} > ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if line in {"/exit", "/quit"}:
            return
        if not line:
            continue
        try:
            if line.startswith("/"):
                if output := runner.run(session.command(line)):
                    print(clean(output))
            else:
                runner.run(session.send(line))
                print()
        except (KeyboardInterrupt, asyncio.CancelledError):
            repair(session.agent.messages)
            session.save()
            print("\nInterrupted. The session is kept.")
        except Exception as exc:       # one failed turn must not lose the session
            detail = redact_secret(str(exc), session.config.api_key)
            print(f"\nError: {detail}", file=sys.stderr, flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["config"]:
        from app.harness.config_cli import run_config_command
        return run_config_command(argv[1:], home=user_home())
    parser = argparse.ArgumentParser(prog="knights", description="Coding agent for this folder")
    parser.add_argument("words", nargs="*", help="add-skill <folder> | eval <folder>")
    parser.add_argument("-p", "--print", dest="prompt", help="run one prompt and exit")
    parser.add_argument("--model")
    parser.add_argument("--mode", choices=MODES, default="default")
    parser.add_argument("--resume", nargs="?", const="latest", metavar="ID")
    args = parser.parse_args(argv)
    config = None
    try:
        if args.words[:1] == ["add-skill"] and len(args.words) == 2:
            print(add_skill(Path(args.words[1]), user_home()))
            return
        if args.words[:1] == ["setup"]:
            if len(args.words) != 1:
                parser.error("Use `knights setup` without additional arguments.")
            if not sys.stdin.isatty():
                parser.error("Provider setup needs an interactive terminal.")
            from app.harness.provider_setup import configure_provider
            if not configure_provider():
                sys.exit(1)
            return
        config = load_config(Path.cwd())
        if args.words[:1] == ["models"]:
            if len(args.words) != 1:
                parser.error("Use `knights models` without additional arguments.")
            from app.harness.providers import ProviderError, create_provider
            provider = create_provider(config)

            async def list_and_close():
                try:
                    return await provider.list_models()
                finally:
                    await provider.close()

            try:
                models = asyncio.run(list_and_close())
                if not models:
                    print("No models were returned by the configured provider.")
                else:
                    for model_id in models:
                            print(clean(redact_secret(model_id, config.api_key)))
            except ProviderError as exc:
                parser.exit(1, f"Error: {clean(redact_secret(str(exc), config.api_key))}\n")
            return
        config.model = args.model or config.model
        if config.api_key:
            from app.harness.provider_store import validate_key_separation
            validate_key_separation(config.api_key, config.provider_id,
                                    config.base_url, config.model)
        if not config.api_key and "openrouter.ai" in config.base_url:
            parser.error("No provider key is saved for this URL. Use `knights config add` and pipe the key to stdin.")
        if args.words[:1] == ["eval"] and len(args.words) == 2:
            from app.harness.evals import run_suite
            sys.exit(0 if asyncio.run(run_suite(Path(args.words[1]), config)) else 1)
        if args.words:
            parser.error("Unknown command. Use -p for a one-off prompt.")
        with asyncio.Runner() as runner:
            session = Session(Path.cwd(), config, mode=args.mode,
                              ask=None if args.prompt else ask_user)
            try:
                if args.resume:
                    session_id, history = session.store.load(args.resume)
                    session.new(history, session_id)
                runner.run(session.mcp.start(config.mcp_servers))
                for error in session.mcp.errors:
                    print(redact_secret(error, config.api_key), file=sys.stderr)
                if args.prompt:
                    runner.run(session.send(args.prompt))
                    print()
                else:
                    repl(session, runner)
            finally:
                runner.run(session.mcp.close())
                runner.run(session.client.close())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError) as exc:
        secret = config.api_key if config is not None else ""
        parser.exit(1, f"Error: {redact_secret(str(exc), secret)}\n")


if __name__ == "__main__":
    sys.exit(main())
