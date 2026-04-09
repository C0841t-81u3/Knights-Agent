"""
Meta-orchestrator — top-level brain of Knights-agent.

1. Call tool_selector to decide which weapons to deploy
2. Run pre-loop weapons: OpenViking, Heretic, MiroFish, Agency, Impeccable
3. Run the AI loop engine
4. Run post-loop: PromptFoo eval
5. Store session to OpenViking memory
"""
import logging
import uuid
from typing import AsyncIterator, Optional

from app.llm.client import OpenRouterClient
from app.orchestrator import tool_selector
from app.orchestrator.loop import run_loop
from app.weapons.agency import AgencyAdapter
from app.weapons.clawcode import ClawCodeAdapter
from app.weapons.heretic import HereticAdapter
from app.weapons.impeccable import ImpeccableAdapter
from app.weapons.mirofish import MiroFishAdapter
from app.weapons.openviking import OpenVikingAdapter
from app.weapons.promptfoo import PromptFooAdapter
from app.config import settings

log = logging.getLogger(__name__)


def build_weapons(client: OpenRouterClient) -> dict:
    cfg = {"memory_root": str(settings.memory_root)}
    return {
        "agency":     AgencyAdapter(cfg, client),
        "promptfoo":  PromptFooAdapter(cfg, client),
        "mirofish":   MiroFishAdapter({"num_branches": 3}, client),
        "impeccable": ImpeccableAdapter(cfg, client),
        "heretic":    HereticAdapter(cfg),
        "openviking": OpenVikingAdapter(cfg),
        "clawcode":   ClawCodeAdapter(cfg, client),
    }


class MetaOrchestrator:
    def __init__(self, client: OpenRouterClient):
        self.client  = client
        self.weapons = build_weapons(client)

    async def run(self, task: str, task_id: Optional[str] = None) -> AsyncIterator[dict]:
        task_id   = task_id or str(uuid.uuid4())[:12]
        workspace = settings.workspace_base / task_id
        workspace.mkdir(parents=True, exist_ok=True)

        clawcode: ClawCodeAdapter = self.weapons["clawcode"]
        clawcode.set_workspace(workspace)

        yield {"type": "orchestration_start", "task_id": task_id, "workspace": str(workspace)}

        # 1. SELECT WEAPONS
        yield {"type": "step_start", "step": "weapon_select"}
        plan = await tool_selector.select(task=task, client=self.client)
        yield {"type": "weapon_plan", "data": plan.to_dict()}

        context: dict = {
            "weapon_plan":    plan.to_dict(),
            "agency_persona": plan.agency_persona,
        }

        # 2. OPENVIKING — retrieve memory
        openviking: OpenVikingAdapter = self.weapons["openviking"]
        mem = await openviking.execute(task, {"action": "retrieve", "query": task})
        if mem.success and mem.output:
            context["openviking"] = mem.output
            mem_ctx = openviking.build_memory_context(task)
            if mem_ctx:
                context["memory"] = mem_ctx
            yield {"type": "weapon_result", "weapon": "openviking",
                   "data": f"Retrieved {len(mem.output)} memory entries"}

        # 3. HERETIC
        active_task = task
        if plan.use_heretic or HereticAdapter.should_activate(task, plan):
            yield {"type": "step_start", "step": "heretic"}
            h = await self.weapons["heretic"].execute(task, {})
            if h.success:
                active_task = h.output
            yield {"type": "weapon_result", "weapon": "heretic", "data": "Prompt transformed"}

        # 4. MIROFISH
        if plan.use_mirofish or plan.has("mirofish"):
            yield {"type": "step_start", "step": "mirofish"}
            mf = await self.weapons["mirofish"].execute(active_task, context)
            if mf.success:
                context["mirofish"] = mf.output
            yield {"type": "weapon_result", "weapon": "mirofish",
                   "data": str(mf.output)[:300] if mf.success else mf.error}

        # 5. AGENCY
        if plan.has("agency"):
            yield {"type": "step_start", "step": "agency"}
            ag = await self.weapons["agency"].execute(active_task, context)
            if ag.success:
                context["agency"] = ag.output
            yield {"type": "weapon_result", "weapon": "agency",
                   "data": str(ag.output)[:300] if ag.success else ag.error}

        # 6. IMPECCABLE
        if plan.has("impeccable") and plan.task_type in ("frontend", "fullstack"):
            yield {"type": "step_start", "step": "impeccable"}
            im = await self.weapons["impeccable"].execute(active_task, {"mode": "context"})
            if im.success:
                context["impeccable_design"] = im.output
            yield {"type": "weapon_result", "weapon": "impeccable", "data": "Design context injected"}

        # 7. AI LOOP
        yield {"type": "step_start", "step": "loop"}
        loop_result = {}
        async for event in run_loop(
            task=active_task, workspace=workspace, client=self.client,
            context=context, weapon_plan=plan, clawcode=clawcode,
        ):
            yield event
            if event.get("type") == "loop_done":
                loop_result = event

        # 8. PROMPTFOO EVAL
        if plan.has("promptfoo"):
            yield {"type": "step_start", "step": "promptfoo_eval"}
            ws_files = clawcode._list_workspace()
            pf = await self.weapons["promptfoo"].execute(active_task, {
                "mode": "llm_eval",
                "exec_output": loop_result.get("summary", ""),
                "files_summary": "\n".join(ws_files.output or []),
            })
            yield {"type": "weapon_result", "weapon": "promptfoo",
                   "data": pf.output if pf.success else pf.error}

        # 9. STORE TO MEMORY
        await openviking.execute(active_task, {
            "action": "store", "key": f"{task_id}_{task[:40]}",
            "category": "sessions",
            "value": {
                "task": task, "task_id": task_id,
                "weapon_plan": plan.to_dict(),
                "workspace": str(workspace),
                "passed": loop_result.get("passed", False),
                "score": loop_result.get("score", 0),
                "rounds": loop_result.get("rounds", 0),
                "tokens": loop_result.get("tokens", 0),
                "files": loop_result.get("files", []),
            },
        })

        yield {"type": "orchestration_done", "task_id": task_id, "workspace": str(workspace)}
