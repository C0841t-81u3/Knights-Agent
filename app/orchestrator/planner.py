"""
Planner — decomposes a natural-language task into a structured execution plan.

Produces a JSON plan consumed by the coder, executor, and evaluator.
Uses Qwen3-235B (high tier) for best decomposition quality.
"""
import json
import logging
from typing import Optional

from app.llm.client import OpenRouterClient
from app.llm.router import model_for_step
from app.llm.prompts import PLANNER_PROMPT

log = logging.getLogger(__name__)

# Schema the planner must return
PLAN_SCHEMA = {
    "steps": [
        {
            "id": "step_N",
            "description": "what to do",
            "tool": "write_file | bash_exec | web_search | memory_store",
            "expected_output": "what success looks like",
        }
    ],
    "files_to_create": ["relative/path/to/file.py"],
    "dependencies": ["pip-package or tool name"],
    "test_command": "pytest tests/ -v  OR  null",
    "entry_point": "main.py  OR  null",
    "estimated_rounds": 1,
}

_SYSTEM = f"""
{PLANNER_PROMPT}

The plan must conform exactly to this JSON schema:
{json.dumps(PLAN_SCHEMA, indent=2)}

Rules:
- steps must be ordered and each have a unique id (step_1, step_2, …).
- files_to_create lists every file that will be written (relative paths only).
- dependencies lists only external packages not in stdlib.
- test_command is the exact shell command to validate the deliverable, or null.
- entry_point is the main runnable file, or null.
- estimated_rounds is your honest guess (1–4).
- Return ONLY the JSON object. No prose, no markdown fences.
""".strip()


async def run(
    task: str,
    context: dict,
    client: OpenRouterClient,
    model_override: Optional[str] = None,
) -> dict:
    """
    Generate a structured plan for the given task.

    Args:
        task:           The user's natural-language task string.
        context:        Accumulated context dict (memory, weapon plan, prior reflection).
        client:         OpenRouterClient instance.
        model_override: Optional model string to override the default.

    Returns:
        A validated plan dict. Falls back to a safe minimal plan on failure.
    """
    model = model_override or model_for_step("plan")

    # Build rich context block
    context_parts = []
    if wp := context.get("weapon_plan"):
        context_parts.append(f"<weapon_plan>\n{json.dumps(wp, indent=2)}\n</weapon_plan>")
    if mem := context.get("memory"):
        context_parts.append(f"<memory>\n{_truncate(str(mem), 1200)}\n</memory>")
    if mf := context.get("mirofish"):
        context_parts.append(f"<swarm_plan>\n{_truncate(str(mf), 800)}\n</swarm_plan>")
    if ag := context.get("agency"):
        context_parts.append(f"<persona_guidance>\n{_truncate(str(ag), 600)}\n</persona_guidance>")
    if reflection := context.get("last_reflection"):
        context_parts.append(f"<prior_reflection>\n{reflection}\n</prior_reflection>")
    if round_n := context.get("round"):
        context_parts.append(f"<round>{round_n}</round>")

    context_block = "\n\n".join(context_parts)
    user_msg = f"Task: {task}\n\n{context_block}" if context_block else f"Task: {task}"

    try:
        resp = await client.complete(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            response_format={"type": "json_object"},
            temperature=0.2,
            max_tokens=2048,
        )
        raw = resp["choices"][0]["message"]["content"]
        plan = json.loads(raw)
        return _validate_plan(plan)

    except json.JSONDecodeError as e:
        log.warning("Planner returned non-JSON: %s", e)
        return _fallback_plan(task)
    except Exception as e:
        log.error("Planner failed: %s", e)
        return _fallback_plan(task, error=str(e))


def _validate_plan(plan: dict) -> dict:
    """Ensure required keys exist and types are correct."""
    plan.setdefault("steps", [])
    plan.setdefault("files_to_create", [])
    plan.setdefault("dependencies", [])
    plan.setdefault("test_command", None)
    plan.setdefault("entry_point", None)
    plan.setdefault("estimated_rounds", 2)

    # Ensure steps have required fields
    for i, step in enumerate(plan["steps"]):
        step.setdefault("id", f"step_{i+1}")
        step.setdefault("description", "Implement the task")
        step.setdefault("tool", "write_file")
        step.setdefault("expected_output", "Working code")

    return plan


def _fallback_plan(task: str, error: str = "") -> dict:
    """Minimal safe plan used when the LLM call fails."""
    return {
        "steps": [
            {
                "id": "step_1",
                "description": f"Implement: {task}",
                "tool": "write_file",
                "expected_output": "Working implementation",
            }
        ],
        "files_to_create": [],
        "dependencies": [],
        "test_command": None,
        "entry_point": None,
        "estimated_rounds": 2,
        "_fallback": True,
        "_error": error,
    }


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"
