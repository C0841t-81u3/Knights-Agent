import json
import asyncio
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional
from pathlib import Path

from app.llm.client import OpenRouterClient
from app.llm.router import model_for_step, fallback_model
from app.llm.prompts import (
    PLANNER_PROMPT,
    CODER_PROMPT,
    EVALUATOR_PROMPT,
    REFLECTOR_PROMPT,
    CONTEXT_COMPRESS_PROMPT,
)
from app.weapons.adapters import ClawCodeAdapter
from app.config import settings


@dataclass
class LoopState:
    task: str
    workspace: Path
    round: int = 0
    passed: bool = False
    token_total: int = 0
    history: list = field(default_factory=list)
    memory_block: str = ""
    files_written: list = field(default_factory=list)
    last_eval: dict = field(default_factory=dict)


async def run_loop(
    task: str,
    workspace: Path,
    client: OpenRouterClient,
    context: dict,
    weapon_plan: dict,
    clawcode: ClawCodeAdapter,
    max_rounds: Optional[int] = None,
) -> AsyncIterator[dict]:
    """
    Core AI loop: plan → code → execute → evaluate → reflect → repeat.
    Yields SSE-compatible event dicts at each step.
    """
    max_rounds = max_rounds or settings.max_rounds
    state = LoopState(task=task, workspace=workspace)

    # Inject pre-loop context into state
    if mirofish_plan := context.get("mirofish"):
        state.memory_block += f"\n<mirofish_plan>\n{mirofish_plan}\n</mirofish_plan>"
    if agency_output := context.get("agency"):
        state.memory_block += f"\n<agency_context>\n{agency_output}\n</agency_context>"
    if openviking_mem := context.get("openviking"):
        items = openviking_mem if isinstance(openviking_mem, list) else []
        if items:
            mem_text = "\n".join(str(m.get("data", "")) for m in items[:2])
            state.memory_block += f"\n<prior_memory>\n{mem_text}\n</prior_memory>"

    while state.round < max_rounds and not state.passed:
        state.round += 1
        yield {"type": "round_start", "round": state.round, "max_rounds": max_rounds}

        # ── PLAN ─────────────────────────────────────────────────────────
        yield {"type": "step_start", "step": "plan", "round": state.round}
        plan = await _plan(state, client, weapon_plan)
        state.history.append({"role": "plan", "content": str(plan)})
        yield {"type": "step_done", "step": "plan", "data": plan, "round": state.round}

        # ── CODE ─────────────────────────────────────────────────────────
        yield {"type": "step_start", "step": "code", "round": state.round}
        code_result = await _code(state, plan, client, clawcode)
        state.files_written.extend(code_result.get("files_written", []))
        state.token_total += code_result.get("tokens", 0)
        yield {"type": "step_done", "step": "code", "data": code_result, "round": state.round}

        for fname in code_result.get("files_written", []):
            yield {"type": "file_written", "path": fname}

        # ── EXECUTE ───────────────────────────────────────────────────────
        yield {"type": "step_start", "step": "execute", "round": state.round}
        exec_result = await _execute(state, plan, clawcode)
        state.history.append({"role": "execution", "content": str(exec_result)})
        yield {"type": "step_done", "step": "execute", "data": exec_result, "round": state.round}

        # ── EVALUATE ──────────────────────────────────────────────────────
        yield {"type": "step_start", "step": "evaluate", "round": state.round}
        eval_result = await _evaluate(state, exec_result, client)
        state.last_eval = eval_result
        state.passed = eval_result.get("passed", False)
        state.token_total += eval_result.get("_tokens", 0)
        yield {"type": "step_done", "step": "evaluate", "data": eval_result, "round": state.round}

        if state.passed:
            break

        if state.round >= max_rounds:
            yield {"type": "max_rounds_reached", "round": state.round}
            break

        # ── REFLECT ───────────────────────────────────────────────────────
        yield {"type": "step_start", "step": "reflect", "round": state.round}
        reflection = await _reflect(state, eval_result, client)
        state.history.append({"role": "reflection", "content": reflection})
        state.token_total += 0  # tracked inside _reflect
        yield {"type": "step_done", "step": "reflect", "data": reflection, "round": state.round}

        # Compress context if history is getting long
        if len(state.history) > 6:
            state.memory_block = await _compress_context(state, client)
            state.history = state.history[-2:]  # keep last 2 entries

    yield {
        "type": "loop_done",
        "passed": state.passed,
        "rounds": state.round,
        "tokens": state.token_total,
        "files": list(set(state.files_written)),
        "score": state.last_eval.get("score", 0),
        "summary": state.last_eval.get("summary", ""),
    }


# ─── Step implementations ────────────────────────────────────────────────────

async def _plan(state: LoopState, client: OpenRouterClient, weapon_plan: dict) -> dict:
    system = PLANNER_PROMPT
    user = (
        f"Task: {state.task}\n\n"
        f"Weapon plan: {json.dumps(weapon_plan, indent=2)}\n\n"
        f"Context:{state.memory_block}\n\n"
        f"Round: {state.round}. "
        + (f"Prior reflection: {state.history[-1]['content']}" if state.history else "")
    )
    try:
        resp = await client.complete(
            model=model_for_step("plan"),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            temperature=0.3,
            max_tokens=2048,
        )
        return json.loads(resp["choices"][0]["message"]["content"])
    except Exception as e:
        return {
            "steps": [{"id": "step_1", "description": state.task,
                        "tool": "write_file", "expected_output": "working code"}],
            "files_to_create": [],
            "dependencies": [],
            "estimated_rounds": 2,
            "error": str(e),
        }


async def _code(
    state: LoopState,
    plan: dict,
    client: OpenRouterClient,
    clawcode: ClawCodeAdapter,
) -> dict:
    workspace_tree = clawcode.get_workspace_tree()
    system = CODER_PROMPT.format(
        workspace_tree=workspace_tree,
        memory_context=state.memory_block[:1000] if state.memory_block else "none",
        plan=json.dumps(plan, indent=2),
    )

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Implement the plan for: {state.task}"},
    ]

    files_written = []
    tokens_used = 0
    tool_outputs = []

    # Agentic tool-call loop (max 12 iterations)
    for _ in range(12):
        try:
            resp = await client.complete(
                model=model_for_step("code"),
                messages=messages,
                tools=ClawCodeAdapter.TOOL_DEFINITIONS,
                temperature=0.4,
                max_tokens=6144,
            )
        except Exception as e:
            return {"files_written": files_written, "tokens": tokens_used,
                    "error": str(e), "tool_outputs": tool_outputs}

        tokens_used += resp.get("usage", {}).get("total_tokens", 0)
        choice = resp["choices"][0]
        msg = choice["message"]
        messages.append(msg)

        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            break  # model is done

        tool_results = []
        for tc in tool_calls:
            fn = tc["function"]
            name = fn["name"]
            try:
                args = json.loads(fn["arguments"])
            except json.JSONDecodeError:
                args = {}

            if name == "bash_exec":
                result = await clawcode.dispatch_tool_call_async(name, args)
            else:
                result = clawcode.dispatch_tool_call(name, args)

            if result.artifacts:
                files_written.extend(result.artifacts)

            tool_output = {
                "tool": name,
                "args": args,
                "success": result.success,
                "output": str(result.output)[:500],
            }
            tool_outputs.append(tool_output)

            tool_results.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": f"<tool_result name='{name}'>{result.output}</tool_result>",
            })

        messages.extend(tool_results)

    return {
        "files_written": list(set(files_written)),
        "tokens": tokens_used,
        "tool_outputs": tool_outputs,
    }


async def _execute(
    state: LoopState,
    plan: dict,
    clawcode: ClawCodeAdapter,
) -> dict:
    results = []

    # Syntax check all Python files first
    for f in clawcode._list_workspace().output:
        if f.endswith(".py"):
            check = clawcode._syntax_check(f)
            if not check.success:
                results.append({"step": "syntax_check", "file": f,
                                 "success": False, "output": check.output})

    # Try running any test files
    test_files = [f for f in clawcode._list_workspace().output
                   if "test" in f.lower() and f.endswith(".py")]
    if test_files:
        exec_res = await clawcode._bash_exec(
            f"python -m pytest {' '.join(test_files)} -v --tb=short 2>&1 || true",
            timeout=settings.sandbox_timeout,
        )
        results.append({
            "step": "pytest",
            "success": exec_res.success,
            "output": exec_res.output[:2000],
        })
    else:
        # Try running main entry point if it exists
        main_files = [f for f in clawcode._list_workspace().output
                       if f in ("main.py", "app.py", "run.py")]
        if main_files:
            exec_res = await clawcode._bash_exec(
                f"python {main_files[0]} --help 2>&1 || python {main_files[0]} 2>&1 || true",
                timeout=10,
            )
            results.append({
                "step": "smoke_test",
                "success": exec_res.success,
                "output": exec_res.output[:1000],
            })

    all_ok = all(r.get("success", True) for r in results)
    combined_output = "\n".join(
        f"[{r['step']}] {'OK' if r['success'] else 'FAIL'}\n{r.get('output', '')}"
        for r in results
    ) or "No executable steps found."

    return {
        "success": all_ok,
        "results": results,
        "combined_output": combined_output,
    }


async def _evaluate(
    state: LoopState,
    exec_result: dict,
    client: OpenRouterClient,
) -> dict:
    files_list = clawcode_files_summary(state)
    user = EVALUATOR_PROMPT.format(
        task=state.task,
        exec_output=exec_result.get("combined_output", "")[:2000],
        files_generated=files_list,
    )
    try:
        resp = await client.complete(
            model=model_for_step("evaluate"),
            messages=[{"role": "user", "content": user}],
            response_format={"type": "json_object"},
            temperature=0.2,
            max_tokens=1024,
        )
        data = json.loads(resp["choices"][0]["message"]["content"])
        data["_tokens"] = resp.get("usage", {}).get("total_tokens", 0)
        return data
    except Exception as e:
        return {
            "score": 3, "passed": False,
            "issues": [f"Evaluator error: {e}"],
            "suggestions": ["Fix evaluator call"],
            "security_concerns": [],
            "summary": "Evaluation failed",
            "_tokens": 0,
        }


async def _reflect(
    state: LoopState,
    eval_result: dict,
    client: OpenRouterClient,
) -> str:
    user = REFLECTOR_PROMPT.format(
        issues=json.dumps(eval_result.get("issues", []), indent=2),
        suggestions=json.dumps(eval_result.get("suggestions", []), indent=2),
        round_num=state.round,
        max_rounds=settings.max_rounds,
    )
    try:
        resp = await client.complete(
            model=model_for_step("reflect"),
            messages=[{"role": "user", "content": user}],
            temperature=0.4,
            max_tokens=512,
        )
        return resp["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Reflection error: {e}"


async def _compress_context(state: LoopState, client: OpenRouterClient) -> str:
    history_text = "\n\n".join(
        f"[{h['role']}]\n{h['content']}" for h in state.history
    )
    user = CONTEXT_COMPRESS_PROMPT.format(history=history_text[:8000])
    try:
        resp = await client.complete(
            model=model_for_step("summarise"),
            messages=[{"role": "user", "content": user}],
            temperature=0.3,
            max_tokens=600,
        )
        return resp["choices"][0]["message"]["content"]
    except Exception:
        return state.memory_block  # keep existing if compression fails


def clawcode_files_summary(state: LoopState) -> str:
    if not state.files_written:
        return "No files generated."
    return "\n".join(f"  - {f}" for f in sorted(set(state.files_written)))
