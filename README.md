# Knights-Agent

A meta-agent harness that controls 6 specialist AI tools to tackle any software development task. Powered by OpenRouter + Qwen3.x. Self-hostable, no local GPU required.

---

## `knights`: the coding harness

A Claude Code style agent that works in whatever folder you start it in.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
knights setup
cd ~/your-project && knights
```

`knights setup` lets you choose OpenAI Responses, Anthropic Messages, or an OpenAI-compatible
endpoint such as Google Gemini, OpenRouter, Ollama, or a custom gateway. Keys are stored in the
OS keychain and bound to the configured endpoint. `knights config add`, `test`, `list`, `use`,
`models`, and `remove` provide JSON output. The add command reads its key from stdin. Run `knights models`
to list models for the active provider.

| Feature | How to use it |
|---|---|
| Tools: read, list, search, edit, write, shell, todos | automatic |
| Permissions with diffs | `y`, `n` or `a`; `/mode accept-edits`, `/plan` |
| Project instructions and memory | `AGENTS.md`, `CLAUDE.md`, `/init`, `/remember` |
| Subagents | explore, reviewer, general; add your own in `.knights/agents/*.md` |
| Skills | `/skills`, `/<skill>`, `knights add-skill <folder>` |
| Custom commands | `.knights/commands/<name>.md`, `$ARGUMENTS` |
| Sessions and compaction | `/resume`, `--resume`, `/compact` |
| Providers and models | `knights setup`, `knights models` |
| One-off runs | `knights -p "fix the failing test" --mode accept-edits` |
| Measure quality | `knights eval path/to/Knights-Agent/evals` |

Your settings live in `~/.knights/settings.json` (every key is optional):

```json
{
  "model": "qwen/qwen3-coder",
  "use_project_venv": false,
  "permissions": {"allow": ["run_command(pytest*)"], "deny": ["run_command(rm -rf*)"]},
  "hooks": {"post_tool": [{"match": "edit_file|write_file", "command": "ruff check ."}]},
  "mcp_servers": {"name": {"command": "your-mcp-server", "args": []}}
}
```

`provider` selects `openai_responses`, `anthropic_messages`, or `openai_compatible`.
`base_url` accepts the selected API endpoint URL. For compatible chat, the endpoint must support
streaming and function tools.
Set `use_project_venv` to `true` to put the project's `.venv/bin` first on command PATH;
command approvals show this when it is active. This setting is read only from your user settings.
A project's `.knights/settings.json` can only add deny rules.

**This is not a sandbox.** An approved command runs with your user's access. Deny rules
for shell commands are best effort. Use a container for code you do not trust.

The design skill pack loads when a project has `package.json` or `index.html`
(or set `"skill_packs": ["design"]`, or `[]` to turn it off).
The web app and task pipeline are separate and work as before.

---

## Quick start

**1. Clone and configure**

```bash
git clone https://github.com/your-org/knights-agent
cd knights-agent
```

For the interactive `knights` harness, configure a provider with `knights setup` or the JSON
commands below. Provider keys go to the OS keychain. For the separate web app and batch CLI,
provide `OPENROUTER_API_KEY` through the process environment or your deployment secret manager;
project `.env` files are not loaded.

**2. Run with Docker (recommended)**

Set `OPENROUTER_API_KEY` in the shell from your deployment secret manager. Compose does not
read a project `.env` file for this secret.

```bash
COMPOSE_DISABLE_ENV_FILE=1 docker compose build
COMPOSE_DISABLE_ENV_FILE=1 docker compose run --rm --service-ports -e OPENROUTER_API_KEY knights-agent
# Open http://localhost:8000
```

**3. Run locally**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
# Open http://localhost:8000
```

**4. CLI mode**

```bash
python -m app.cli "build a FastAPI REST API for a blog with SQLite and auth"
python -m app.cli "create a SaaS landing page with pricing and waitlist" --verbose
```

**5. Interactive terminal**

Install the command into your activated virtual environment from this repository.

```bash
python -m pip install -e .
cd /path/to/your/project
knights
```

Configure a provider once with `knights setup`. For machine-readable management, use:

```text
knights config add --id work --provider openai_compatible --base-url https://gateway.example/v1/chat/completions --model provider/model
knights config test --id work
knights config list
knights config use --id work
knights config models --id work
knights config remove --id work
```

`knights config add` reads one key line from stdin; the key is never accepted as an argument.
Use `knights --model MODEL_ID` to select a model for one run. Type `/exit` to quit.
The terminal agent reads and edits the current directory. Writes and commands
use the existing approval prompts. Choose `a` to approve the current action
type for the session.
The root `AGENTS.md`, when present, is loaded into the agent's instructions
on startup and whenever a session is resumed.

The terminal discovers skills from the bundled `prompt-master` skill and
project folders `.agents/skills/<name>/SKILL.md` and
`.knights/skills/<name>/SKILL.md`. Each file needs YAML front matter with
`name` and `description`. Project skills override bundled skills with the
same name, and `.knights/skills` takes precedence over `.agents/skills`.
Only names and descriptions enter the initial model context. The model can
call `load_skill` to read the full instructions and request Markdown files
under that skill's `references/` directory as needed.
The bundled skill's MIT notice is in
`app/builtin_skills/prompt-master/LICENSE`.

Sessions are saved automatically under `.knights/sessions/` in the project.
Use `knights --resume` to open the latest session or
`knights --resume SESSION_ID` to select one. In the terminal, `/sessions`
lists IDs, `/resume [SESSION_ID|latest]` switches sessions, and `/save`
checkpoints the current session. Within the terminal, `/resume` selects the
most recently saved other session when one exists. Session files can contain source code and
other private data. Keep them local.

When history exceeds approximately 24,000 tokens, the agent asks the model
to summarize older messages. Recent messages and complete tool call/result
groups are retained. Set `--context-threshold TOKENS` to adjust the trigger.
The estimate uses character counts, so it may differ from the model's token
count. If a session stopped during a tool call, the missing result is marked
as unknown on resume. Check the actual state before retrying the operation.
The web interface continues to use the existing orchestration pipeline.

---

## The specialist tools

| Weapon | Role | When activated |
|---|---|---|
| **claw-code** | Runtime core — file I/O, bash, execution | Always |
| **OpenViking** | Hierarchical filesystem memory | Always |
| **Agency** | 144 specialist AI personas | Any coding/design task |
| **Impeccable** | Design-system-compliant UI generation | Frontend/fullstack tasks |
| **MiroFish** | Swarm intelligence — parallel branch planning | Complex/ambiguous tasks |
| **PromptFoo** | Automated eval, quality scoring | Quality-critical deliverables |
| **NanoChat** | Fast minimal inference for cheap sub-tasks | Simple steps |

The orchestrator (Qwen3-235B) selects and orders weapons dynamically for each task. You never configure this manually.

---

## Architecture

```
User task → Web UI → Meta-orchestrator (Qwen3-235B)
                           │
                    Weapon selection
                           │
          ┌────────────────┼────────────────┐
       MiroFish          Agency         Impeccable
      (planning)        (persona)       (design)
          │                │                │
          └────────────────┴────────────────┘
                           │
                     AI Loop engine
                  Plan → Code → Execute
                       → Evaluate → Reflect
                           │
                     OpenRouter API
                  Qwen3-235B / 30B / 8B
                           │
                  claw-code (file/bash tools)
                  OpenViking (memory in/out)
                  PromptFoo (eval gate)
```

---

## Model routing

| Step | Model | Why |
|---|---|---|
| Orchestration, planning, evaluation | `qwen3-235b-a22b` | Needs full reasoning |
| Code generation, design, writing | `qwen3-30b-a3b` | Strong at generation, cheaper |
| Reflection, tool dispatch, summarise | `qwen3-8b` | Fast, very cheap |

Automatic fallback: 235B → 30B → 8B on rate limit or failure. Token budget enforced per session (default 500k tokens, ~$0.50 at Qwen3 pricing on OpenRouter).

---

## Configuration

The separate web app and batch CLI read settings from the process environment:

| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | (required for web app and batch CLI) | OpenRouter key supplied by the runtime environment |
| `MODEL_HIGH` | `qwen/qwen3-235b-a22b` | Planner/evaluator model |
| `MODEL_MEDIUM` | `qwen/qwen3-30b-a3b` | Coder/designer model |
| `MODEL_LOW` | `qwen/qwen3-8b` | Reflector/tool model |
| `MAX_ROUNDS` | `6` | Max iterations per task |
| `TOKEN_BUDGET` | `500000` | Tokens per session hard cap |
| `SANDBOX_TIMEOUT` | `60` | Seconds per bash execution |
| `WORKSPACE_BASE` | `workspaces/` | Where task files are written |
| `MEMORY_ROOT` | `memory/` | OpenViking memory root |

---

## Project structure

```
knights-agent/
├── app/
│   ├── main.py                  # FastAPI entry point
│   ├── config.py                # All settings via pydantic-settings
│   ├── cli.py                   # Command-line runner
│   ├── llm/
│   │   ├── client.py            # Async OpenRouter HTTP client
│   │   ├── router.py            # Cost-aware model selection
│   │   └── prompts.py           # All prompt templates
│   ├── weapons/
│   │   ├── base.py              # WeaponAdapter ABC + WeaponResult
│   │   ├── agency.py            # 144 specialist personas
│   │   ├── promptfoo.py         # Eval + red-teaming
│   │   ├── mirofish.py          # Swarm planning
│   │   └── adapters.py          # Impeccable, OpenViking, ClawCode
│   ├── orchestrator/
│   │   ├── meta_orchestrator.py # Brain: weapon selection + pipeline
│   │   └── loop.py              # AI loop: plan→code→exec→eval→reflect
│   ├── db/
│   │   └── models.py            # SQLModel: Task, EventLog
│   ├── routers/
│   │   └── tasks.py             # FastAPI routes + SSE streaming
│   └── ui/
│       ├── templates/           # Jinja2 HTML (base, index, task)
│       └── static/              # CSS + JS
├── tests/
│   └── test_suite.py            # Full pytest suite
├── workspaces/                  # Per-task file output
├── memory/                      # OpenViking persistent memory
├── .env.example
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Running tests

```bash
pytest tests/ -v
```

---

## Adding a new weapon

1. Create `app/weapons/my_weapon.py` extending `WeaponAdapter`
2. Implement `async def execute(self, task, context) -> WeaponResult`
3. Add to `WEAPON_SELECTION_PROMPT` in `app/llm/prompts.py`
4. Instantiate in `build_weapons()` in `app/orchestrator/meta_orchestrator.py`
5. Add to `app/weapons/__init__.py`

That's it. The orchestrator will automatically consider it for task routing.

---

## Security notes

- File tools resolve paths and reject paths outside the workspace, including symlink escapes.
- File tools and web downloads exclude common secret files, Git metadata, and saved sessions.
  The filename checks cannot identify every secret. File reads and writes are limited to 1 MiB.
- Shell commands, file writes, and dependency installs require approval. Always approval applies to every operation of that type for the current session. Noninteractive CLI runs deny by default.
- Dependency installs use the task workspace's `.venv`.
- These checks do not provide a full sandbox. Approved shell commands can access the host with the process's permissions. Path checks can also be subject to filesystem races.
- The web interface requires a token. Set `KNIGHTS_WEB_TOKEN` to a random
  value of at least 24 characters, or use the temporary token printed at startup.
  Sign in at `/login` or send it as an `Authorization: Bearer` token for API
  requests. The temporary token changes on restart.
- Web requests accept only localhost hosts by default. Set
  `KNIGHTS_WEB_ALLOWED_HOSTS` to a comma-separated list of trusted hostnames
  when deploying behind a trusted proxy. Use HTTPS for remote access and
  restrict network access. The token grants full access to all tasks and approvals.
- Docker deployment uses a non-root user.

---

## License

You may choose any one of MIT, Apache-2.0, GPL-3.0-only, or BSD-3-Clause for this project.
The license expression and complete texts are in [LICENSE](LICENSE) and `LICENSES/`.
