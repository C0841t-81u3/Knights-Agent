import json
import uuid
import asyncio
from pathlib import Path
from typing import AsyncIterator

from app.llm.client import OpenRouterClient
from app.llm.router import model_for_step
from app.llm.prompts import WEAPON_SELECTION_PROMPT
from app.weapons import (
    AgencyAdapter, PromptFooAdapter, MiroFishAdapter,
    NanoChatAdapter, ImpeccableAdapter, HereticAdapter,
    OpenVikingAdapter, ClawCodeAdapter,
)
from app.orchestrator.loop import run_loop
from app.config import settings


def build_weapons(client: OpenRouterClient) -> dict:
    """Instantiate all 8 weapon adapters."""
    cfg = {"memory_root": str(settings.memory_root)}
    return {
        "agency":      AgencyAdapter(cfg, client),
        "promptfoo":   PromptFooAdapter(cfg, client),
        "mirofish":    MiroFishAdapter({"num_branches": 3}, client),
        "nanochat":    NanoChatAdapter(cfg, client),
        "impeccable":  ImpeccableAdapter(cfg, client),
        "heretic":     HereticAdapter(cfg),
        "openviking":  OpenVikingAdapter(cfg),
        "clawcode":    ClawCodeAdapter(cfg, client),
    }


class MetaOrchestrator:
    def __init__(self, client: OpenRouterClient):
        self.client = client
        self.weapons = build_weapons(client)

    async def select_weapons(self, task: str) -> dict:
        """Ask Qwen3-235B to reason about which weapons to deploy."""
        try:
            resp = await self.client.complete(
                model=model_for_step("weapon_select"),
                messages=[
                    {"role": "system", "content": WEAPON_SELECTION_PROMPT},
                    {"role": "user", "content": f"Task:\n{task}"},
                ],
                response_format={"type": "json_object"},
                temperature=0.2,
                max_tokens=1024,
            )
            plan = json.loads(resp["choices"][0]["message"]["content"])
        except Exception as e:
            # Safe fallback: minimal weapon set
            plan = {
                "task_type": "backend",
                "complexity": "medium",
                "domain_tags": ["code"],
                "weapons": [
                    {"name": "agency", "role": "implement the solution", "order": 1},
                    {"name": "clawcode", "role": "execute and write files", "order": 2},
                    {"name": "openviking", "role": "memory", "order": 3},
                ],
                "agency_persona": "senior_engineer",
                "use_heretic": False,
                "use_mirofish": False,
                "reasoning": f"Fallback due to weapon selection error: {e}",
            }
        return plan

    async def run(self, task: str, task_id: str | None = None) -> AsyncIterator[dict]:
        """
        Full orchestration pipeline. Yields SSE-compatible event dicts.
        """
        task_id = task_id or str(uuid.uuid4())[:8]
        workspace = settings.workspace_base / task_id
        workspace.mkdir(parents=True, exist_ok=True)

        # Set workspace on clawcode
        clawcode: ClawCodeAdapter = self.weapons["clawcode"]
        clawcode.set_workspace(workspace)

        yield {"type": "orchestration_start", "task_id": task_id, "workspace": str(workspace)}

        # ── 1. SELECT WEAPONS ────────────────────────────────────────────
        yield {"type": "step_start", "step": "weapon_select"}
        weapon_plan = await self.select_weapons(task)
        yield {"type": "weapon_plan", "data": weapon_plan}

        context: dict = {
            "weapon_plan": weapon_plan,
            "agency_persona": weapon_plan.get("agency_persona", "senior_engineer"),
        }

        # ── 2. RETRIEVE MEMORY ───────────────────────────────────────────
        openviking: OpenVikingAdapter = self.weapons["openviking"]
        mem_result = await openviking.execute(task, {"action": "retrieve", "query": task})
        if mem_result.success and mem_result.output:
            context["openviking"] = mem_result.output
            yield {"type": "weapon_result", "weapon": "openviking",
                   "data": f"Loaded {len(mem_result.output)} memory entries"}

        # ── 3. APPLY HERETIC (if needed) ─────────────────────────────────
        active_task = task
        if weapon_plan.get("use_heretic"):
            yield {"type": "step_start", "step": "heretic"}
            h_result = await self.weapons["heretic"].execute(task, {})
            if h_result.success:
                active_task = h_result.output
            yield {"type": "weapon_result", "weapon": "heretic", "data": "Prompt transformed"}

        # ── 4. MIROFISH SWARM PLANNING (if needed) ───────────────────────
        if weapon_plan.get("use_mirofish"):
            yield {"type": "step_start", "step": "mirofish"}
            mf_result = await self.weapons["mirofish"].execute(active_task, context)
            if mf_result.success:
                context["mirofish"] = mf_result.output
            yield {"type": "weapon_result", "weapon": "mirofish",
                   "data": mf_result.output[:300] if mf_result.success else mf_result.error}

        # ── 5. AGENCY PERSONA CONTEXT ────────────────────────────────────
        active_weapons = {w["name"] for w in weapon_plan.get("weapons", [])}
        if "agency" in active_weapons:
            yield {"type": "step_start", "step": "agency"}
            ag_result = await self.weapons["agency"].execute(active_task, context)
            if ag_result.success:
                context["agency"] = ag_result.output
            yield {"type": "weapon_result", "weapon": "agency",
                   "data": ag_result.output[:300] if ag_result.success else ag_result.error}

        # ── 6. IMPECCABLE DESIGN PREP (if frontend task) ─────────────────
        if "impeccable" in active_weapons and weapon_plan.get("task_type") in ("frontend", "fullstack"):
            yield {"type": "step_start", "step": "impeccable"}
            im_result = await self.weapons["impeccable"].execute(active_task, context)
            if im_result.success:
                context["impeccable_design"] = im_result.output
            yield {"type": "weapon_result", "weapon": "impeccable",
                   "data": "Design context generated"}

        # ── 7. CORE AI LOOP ───────────────────────────────────────────────
        yield {"type": "step_start", "step": "loop"}
        async for event in run_loop(
            task=active_task,
            workspace=workspace,
            client=self.client,
            context=context,
            weapon_plan=weapon_plan,
            clawcode=clawcode,
        ):
            yield event

            if event.get("type") == "loop_done":
                loop_result = event

        # ── 8. PROMPTFOO EVAL ─────────────────────────────────────────────
        if "promptfoo" in active_weapons:
            yield {"type": "step_start", "step": "promptfoo_eval"}
            workspace_files = clawcode._list_workspace()
            files_summary = "\n".join(
                f"  {f}: {(workspace / f).stat().st_size} bytes"
                for f in (workspace_files.output or [])
            )
            pf_result = await self.weapons["promptfoo"].execute(active_task, {
                "mode": "llm_eval",
                "exec_output": context.get("last_exec_output", ""),
                "files_summary": files_summary,
            })
            yield {"type": "weapon_result", "weapon": "promptfoo", "data": pf_result.output}

        # ── 9. STORE TO MEMORY ────────────────────────────────────────────
        await openviking.execute(active_task, {
            "action": "store",
            "key": task[:50].replace(" ", "_").replace("/", "-"),
            "category": "sessions",
            "value": {
                "task": task,
                "task_id": task_id,
                "weapon_plan": weapon_plan,
                "workspace": str(workspace),
                "passed": loop_result.get("passed", False) if "loop_result" in dir() else False,
                "score": loop_result.get("score", 0) if "loop_result" in dir() else 0,
            },
        })

        yield {"type": "orchestration_done", "task_id": task_id, "workspace": str(workspace)}
