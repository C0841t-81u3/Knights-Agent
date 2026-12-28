"""
AI loop engine — plan → code → execute → evaluate → reflect → repeat.

Coordinates the five standalone orchestrator modules:
  planner, coder, executor, evaluator, reflector

Yields SSE-compatible event dicts consumed by the FastAPI streaming route.
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Optional

from app.llm.client import OpenRouterClient
from app.config import settings
from app.weapons.clawcode import ClawCodeAdapter

from app.orchestrator import planner, coder, executor, evaluator, reflector

log = logging.getLogger(__name__)


@dataclass
class LoopState:
    task: str
    workspace: Path
    round: int = 0
    passed: bool = False
    token_total: int = 0
    files_written: list = field(default_factory=list)
    history: list = field(default_factory=list)
    memory_block: str = ""
    last_eval: object = None
    last_reflection: object = None


async def run_loop(
    task: str,
    workspace: Path,
    client: OpenRouterClient,
    context: dict,
    weapon_plan,
    clawcode: ClawCodeAdapter,
    max_rounds: Optional[int] = None,
) -> AsyncIterator[dict]:
    max_rounds = max_rounds or settings.max_rounds
    state = LoopState(task=task, workspace=workspace)

    # Seed memory block from pre-loop weapon outputs
    if mf := context.get("mirofish"):
        state.memory_block += f"\n<swarm_plan>\n{str(mf)[:800]}\n</swarm_plan>"
    if ag := context.get("agency"):
        state.memory_block += f"\n<persona_guidance>\n{str(ag)[:600]}\n</persona_guidance>"
    if ov := context.get("openviking"):
        items = ov if isinstance(ov, list) else []
        if items:
            mem_text = "\n".join(str(m.get("data", ""))[:300] for m in items[:3])
            state.memory_block += f"\n<prior_memory>\n{mem_text}\n</prior_memory>"
    if imp := context.get("impeccable_design"):
        state.memory_block += f"\n<design_context>\n{str(imp)[:600]}\n</design_context>"

    while state.round < max_rounds and not state.passed:
        state.round += 1
        yield {"type": "round_start", "round": state.round, "max_rounds": max_rounds}

        round_context = {
            **context,
            "round":           state.round,
            "memory":          state.memory_block,
            "weapon_plan":     weapon_plan.to_dict() if hasattr(weapon_plan, "to_dict") else weapon_plan,
            "last_reflection": state.last_reflection.to_context_string() if state.last_reflection else "",
        }

        # PLAN
        yield {"type": "step_start", "step": "plan", "round": state.round}
        plan = await planner.run(task=task, context=round_context, client=client)
        state.history.append({"step": "plan", "data": str(plan)[:500]})
        yield {"type": "step_done", "step": "plan", "data": plan, "round": state.round}

        # CODE
        yield {"type": "step_start", "step": "code", "round": state.round}
        code_result = await coder.run(
            task=task, plan=plan, context=round_context,
            client=client, clawcode=clawcode,
        )
        new_files = code_result.get("files_written", [])
        state.files_written.extend(new_files)
        state.token_total += code_result.get("tokens", 0)
        yield {"type": "step_done", "step": "code", "data": code_result, "round": state.round}
        for f in new_files:
            yield {"type": "file_written", "path": f}

        # EXECUTE
        yield {"type": "step_start", "step": "execute", "round": state.round}
        exec_result = await executor.run(plan=plan, clawcode=clawcode)
        state.history.append({"step": "execute", "data": exec_result.combined_output[:300]})
        yield {"type": "step_done", "step": "execute", "data": exec_result.to_dict(), "round": state.round}

        # EVALUATE
        yield {"type": "step_start", "step": "evaluate", "round": state.round}
        eval_result = await evaluator.run(
            task=task,
            exec_result=exec_result.to_dict(),
            files_written=list(set(state.files_written)),
            clawcode=clawcode,
            client=client,
        )
        if not exec_result.success or code_result.get("error"):
            eval_result.passed = False
            if hasattr(eval_result, "issues"):
                eval_result.issues.append("Code generation or execution failed.")
        state.last_eval = eval_result
        state.passed = eval_result.passed
        state.token_total += eval_result.tokens
        yield {"type": "step_done", "step": "evaluate", "data": eval_result.to_dict(), "round": state.round}

        if state.passed:
            break

        if state.round >= max_rounds:
            yield {"type": "max_rounds_reached", "round": state.round}
            break

        # REFLECT
        yield {"type": "step_start", "step": "reflect", "round": state.round}
        reflection = await reflector.run(
            eval_result=eval_result, round_num=state.round, client=client,
        )
        state.last_reflection = reflection
        state.token_total += reflection.tokens
        state.history.append({"step": "reflect", "data": reflection.to_context_string()})
        yield {"type": "step_done", "step": "reflect", "data": reflection.to_dict(), "round": state.round}

        if len(state.history) > 8:
            state.memory_block = await _compress_history(state, client)
            state.history = state.history[-2:]

    yield {
        "type":    "loop_done",
        "passed":  state.passed,
        "rounds":  state.round,
        "tokens":  state.token_total,
        "files":   list(set(state.files_written)),
        "score":   state.last_eval.score if state.last_eval else 0,
        "summary": state.last_eval.summary if state.last_eval else "",
    }


async def _compress_history(state: LoopState, client: OpenRouterClient) -> str:
    from app.llm.router import model_for_step
    from app.llm.prompts import CONTEXT_COMPRESS_PROMPT

    history_text = "\n\n".join(f"[{h['step']}]\n{h['data']}" for h in state.history)
    try:
        resp = await client.complete(
            model=model_for_step("summarise"),
            messages=[{"role": "user", "content": CONTEXT_COMPRESS_PROMPT.format(history=history_text[:6000])}],
            temperature=0.3,
            max_tokens=600,
        )
        compressed = resp["choices"][0]["message"]["content"]
        return state.memory_block + f"\n<compressed_history>\n{compressed}\n</compressed_history>"
    except Exception as e:
        log.warning("History compression failed: %s", e)
        return state.memory_block
