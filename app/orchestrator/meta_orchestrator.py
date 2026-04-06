# app/orchestrator/meta_orchestrator.py
import json
from app.llm.client import OpenRouterClient
from app.weapons.base import WeaponAdapter, WeaponResult
from app.orchestrator.loop import run_loop

WEAPON_SELECTION_PROMPT = """
You are the Knights-agent meta-orchestrator. You have access to 8 weapons:

1. agency      — 144 specialist AI agent personas (engineering, design, devops, marketing)
2. promptfoo   — automated eval, red-teaming, regression testing
3. mirofish    — swarm intelligence for complex planning and prediction
4. nanochat    — minimal inference pipeline for simple/fast sub-tasks
5. impeccable  — high-quality frontend/UI/UX generation with design system
6. heretic     — decensoring layer for unrestricted technical depth
7. openviking  — persistent hierarchical memory (skills, patterns, prior sessions)
8. clawcode    — core runtime: file I/O, bash execution, tool harness

Given the user task, return a JSON plan with:
{
  "task_type": "frontend|backend|fullstack|research|eval",
  "complexity": "low|medium|high",
  "weapons": [
    {"name": "weapon_name", "role": "what this weapon does in this task", "order": 1},
    ...
  ],
  "persona": "agency persona key if using agency weapon",
  "reasoning": "brief explanation of why these weapons were chosen"
}

Only include weapons that genuinely help. Never include all 8 for a simple task.
"""

class MetaOrchestrator:
    def __init__(self, client: OpenRouterClient, weapons: dict[str, WeaponAdapter]):
        self.client = client
        self.weapons = weapons

    async def plan(self, task: str) -> dict:
        resp = await self.client.complete(
            model="qwen/qwen3-235b-a22b",
            messages=[
                {"role": "system", "content": WEAPON_SELECTION_PROMPT},
                {"role": "user",   "content": f"Task: {task}"}
            ],
            response_format={"type": "json_object"}
        )
        return json.loads(resp["choices"][0]["message"]["content"])

    async def run(self, task: str, workspace: str):
        weapon_plan = await self.plan(task)
        yield {"type": "weapon_plan", "data": weapon_plan}

        # Load relevant memory from OpenViking first
        if "openviking" in self.weapons:
            mem = await self.weapons["openviking"].execute(task, {"action": "retrieve", "query": task})
            context = {"memory": mem.output, "weapon_plan": weapon_plan}
        else:
            context = {"weapon_plan": weapon_plan}

        # Apply Heretic if complexity is high and task is technical
        if weapon_plan.get("complexity") == "high":
            if "heretic" in self.weapons:
                task = await self._apply_heretic(task)

        # Run pre-loop weapons (MiroFish for planning, Agency for persona setup)
        for w in sorted(weapon_plan["weapons"], key=lambda x: x["order"]):
            if w["name"] in ("mirofish", "agency") and w["order"] <= 2:
                result = await self.weapons[w["name"]].execute(task, context)
                context[w["name"]] = result.output
                yield {"type": "weapon_result", "weapon": w["name"], "data": result.output}

        # Run the core AI loop
        async for event in run_loop(task, workspace, self.client, context, weapon_plan):
            yield event

        # Post-loop: PromptFoo eval, OpenViking storage
        if "promptfoo" in self.weapons:
            eval_result = await self.weapons["promptfoo"].execute(task, context)
            yield {"type": "eval_result", "data": eval_result.output}

        if "openviking" in self.weapons:
            await self.weapons["openviking"].execute(task, {
                "action": "store",
                "key": task[:40].replace(" ", "_"),
                "value": {"task": task, "plan": weapon_plan, "context_keys": list(context.keys())}
            })

    async def _apply_heretic(self, task: str) -> str:
        if "heretic" not in self.weapons:
            return task
        result = await self.weapons["heretic"].execute(task, {})
        return result.output if result.success else task