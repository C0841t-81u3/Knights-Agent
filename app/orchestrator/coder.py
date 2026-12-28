"""
Coder — drives the agentic code generation loop.

Given a plan and workspace context, the coder calls Qwen3-30B in a tool-call
loop until it has written all required files or exhausted max iterations.
"""
import json
import logging
from typing import Optional

from app.llm.client import OpenRouterClient
from app.llm.router import model_for_step
from app.llm.prompts import CODER_PROMPT
from app.weapons.clawcode import ClawCodeAdapter

log = logging.getLogger(__name__)

MAX_TOOL_ITERATIONS = 16   # max tool-call rounds per coder invocation

_TOOLS = ClawCodeAdapter.TOOL_DEFINITIONS  # canonical tool schema


def _build_system(
    workspace_tree: str,
    memory_context: str,
    plan: dict,
    impeccable_context: str = "",
) -> str:
    base = CODER_PROMPT.format(
        workspace_tree=workspace_tree or "(empty workspace)",
        memory_context=memory_context or "none",
        plan=json.dumps(plan, indent=2),
    )
    if impeccable_context:
        base += f"\n\n<design_system>\n{impeccable_context[:1500]}\n</design_system>"
    return base


async def run(
    task: str,
    plan: dict,
    context: dict,
    client: OpenRouterClient,
    clawcode: ClawCodeAdapter,
    model_override: Optional[str] = None,
) -> dict:
    """
    Execute the agentic code-generation loop.

    Returns a result dict:
    {
        "files_written": [...],
        "tokens": int,
        "tool_outputs": [...],
        "error": str | None,
    }
    """
    model = model_override or model_for_step("code")
    workspace_tree = clawcode.get_workspace_tree()
    memory_ctx = _truncate(str(context.get("memory", "")), 800)
    impeccable_ctx = str(context.get("impeccable_design", ""))
    reflection = str(context.get("last_reflection", ""))

    system = _build_system(workspace_tree, memory_ctx, plan, impeccable_ctx)

    user_content = f"Implement the plan for: {task}"
    if reflection:
        user_content += f"\n\n<prior_reflection>\n{reflection}\n</prior_reflection>"

    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": user_content},
    ]

    files_written: list[str] = []
    tokens_used: int = 0
    tool_outputs: list[dict] = []

    for iteration in range(MAX_TOOL_ITERATIONS):
        try:
            resp = await client.complete(
                model=model,
                messages=messages,
                tools=_TOOLS,
                temperature=0.35,
                max_tokens=6144,
            )
        except Exception as e:
            log.error("Coder LLM call failed on iteration %d: %s", iteration, e)
            return {
                "files_written": files_written,
                "tokens": tokens_used,
                "tool_outputs": tool_outputs,
                "error": str(e),
            }

        tokens_used += resp.get("usage", {}).get("total_tokens", 0)
        try:
            choice = resp["choices"][0]
            message = choice["message"]
            if choice.get("finish_reason") == "length":
                raise ValueError("Model response was truncated; no tools executed")
            parsed_calls = []
            ids = set()
            calls = message.get("tool_calls") or []
            if calls and choice.get("finish_reason") not in {"stop", "tool_calls"}:
                raise ValueError("Incomplete tool response")
            if len(calls) > 16:
                raise ValueError("Too many tool calls")
            for tc in calls:
                id_ = tc["id"]
                if not isinstance(id_, str) or not id_ or id_ in ids:
                    raise ValueError("Missing or duplicate tool call ID")
                ids.add(id_)
                fn = tc["function"]
                name = fn["name"]
                args = json.loads(fn["arguments"])
                clawcode.validate_tool_call(name, args)
                parsed_calls.append((id_, name, args))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            return {"files_written": files_written, "tokens": tokens_used,
                    "tool_outputs": tool_outputs, "error": f"Invalid model response: {exc}"}
        messages.append(message)

        # No tool calls → model is done writing
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            log.debug("Coder finished after %d iterations, %d tokens", iteration + 1, tokens_used)
            break

        # Dispatch each tool call
        tool_results = []
        for id_, name, args in parsed_calls:
            # Async tools (bash) vs sync tools (file ops)
            result = await clawcode.dispatch_tool_call_async(name, args)

            if result.artifacts:
                files_written.extend(result.artifacts)

            tool_record = {
                "tool":    name,
                "args":    {k: v for k, v in args.items() if k != "content"},  # don't log full file content
                "success": result.success,
                "output":  str(result.output)[:600],
            }
            tool_outputs.append(tool_record)

            tool_results.append({
                "role":        "tool",
                "tool_call_id": id_,
                "content":     (
                    f"<tool_result name='{name}' success='{result.success}'>"
                    f"{str(result.output or result.error)[:2000]}"
                    f"</tool_result>"
                ),
            })

        messages.extend(tool_results)

    return {
        "files_written": list(set(files_written)),
        "tokens":        tokens_used,
        "tool_outputs":  tool_outputs,
        "error":         "Tool iteration limit reached" if iteration == MAX_TOOL_ITERATIONS - 1 and tool_calls else None,
    }


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n...[+{len(text)-max_chars} chars truncated]"
