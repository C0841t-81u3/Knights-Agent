# Knights-Agent

A meta-agent harness that controls 8 specialist AI weapons to tackle any software development task. Powered by OpenRouter + Qwen3.x. Self-hostable, no local GPU required.

---

## Quick start

**1. Clone and configure**

```bash
git clone https://github.com/your-org/knights-agent
cd knights-agent
cp .env.example .env
# Edit .env — add your OPENROUTER_API_KEY
```

**2. Run with Docker (recommended)**

```bash
docker compose up --build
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

---

## The 8 weapons

| Weapon | Role | When activated |
|---|---|---|
| **claw-code** | Runtime core — file I/O, bash, sandbox | Always |
| **OpenViking** | Hierarchical filesystem memory | Always |
| **Agency** | 144 specialist AI personas | Any coding/design task |
| **Impeccable** | Design-system-compliant UI generation | Frontend/fullstack tasks |
| **MiroFish** | Swarm intelligence — parallel branch planning | Complex/ambiguous tasks |
| **PromptFoo** | Automated eval, quality scoring | Quality-critical deliverables |
| **Heretic** | Prompt transformation for max technical depth | Security/low-level tasks |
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

All config lives in `.env`:

| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | (required) | Your OpenRouter key |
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
│   │   └── adapters.py          # NanoChat, Impeccable, Heretic, OpenViking, ClawCode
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
├── workspaces/                  # Per-task sandboxed file output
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

- All generated code runs in a sandboxed subprocess with a stripped environment
- Path traversal is blocked on all file operations
- The OpenRouter API key lives only in `.env`, never returned to the UI
- Prompt injection from tool output is isolated using XML delimiters
- Docker deployment uses a non-root user

---

## License

MIT
