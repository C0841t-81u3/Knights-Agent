"""
Reflector — generates a self-critique from evaluation results to guide the next round.

Uses Qwen3-8B (cheap/fast) since reflection is a summarisation task, not deep reasoning.
The output is injected into the next round's planner and coder context.
"""
import json
import logging
from dataclasses import dataclass
from typing import Optional

from app.llm.client import OpenRouterClient
from app.llm.router import model_for_step
from app.orchestrator.evaluator import EvalResult
from app.config import settings

log = logging.getLogger(__name__)

_REFLECT_SYSTEM = """
You are a self-critical AI agent reviewing your own failed attempt at a software task.
Your reflection will be read by the next iteration of yourself as a guide.

Produce a concise JSON object:
{
  "root_cause": "one sentence — the single main reason the attempt fell short",
  "key_changes": [
    "specific change 1 for next attempt",
    "specific change 2",
    "specific change 3"
  ],
  "what_worked": "brief note on what should be preserved from this attempt",
  "approach_shift": "none | partial | complete — how much to change the approach"
}

Rules:
- root_cause must be specific (not "the code was wrong"). Name the exact problem.
- key_changes must be actionable and specific.
- If score >= 5, approach_shift = "partial". If score < 5, approach_shift = "complete".
- Return ONLY the JSON object.
""".strip()


@dataclass
class Reflection:
    root_cause: str
    key_changes: list[str]
    what_worked: str
    approach_shift: str   # "none" | "partial" | "complete"
    tokens: int = 0

    def to_context_string(self) -> str:
        """Compact string injected into the next round's context."""
        changes = "\n".join(f"  - {c}" for c in self.key_changes)
        return (
            f"Root cause of last failure: {self.root_cause}\n"
            f"Key changes needed:\n{changes}\n"
            f"Preserve: {self.what_worked}\n"
            f"Approach shift: {self.approach_shift}"
        )

    def to_dict(self) -> dict:
        return {
            "root_cause":    self.root_cause,
            "key_changes":   self.key_changes,
            "what_worked":   self.what_worked,
            "approach_shift": self.approach_shift,
        }


async def run(
    eval_result: EvalResult,
    round_num: int,
    client: OpenRouterClient,
    model_override: Optional[str] = None,
) -> Reflection:
    """
    Generate a reflection from a failed evaluation result.

    Args:
        eval_result:    The EvalResult from evaluator.run().
        round_num:      Current round number (used for context).
        client:         OpenRouterClient instance.
        model_override: Optional model override.

    Returns:
        Reflection dataclass with structured self-critique.
    """
    model = model_override or model_for_step("reflect")
    max_rounds = settings.max_rounds

    user_msg = (
        f"Round {round_num} of {max_rounds}.\n\n"
        f"Score: {eval_result.score}/10\n\n"
        f"Issues identified:\n"
        + "\n".join(f"  - {i}" for i in eval_result.issues)
        + f"\n\nSuggestions:\n"
        + "\n".join(f"  - {s}" for s in eval_result.suggestions)
        + (
            f"\n\nSecurity concerns:\n"
            + "\n".join(f"  - {c}" for c in eval_result.security_concerns)
            if eval_result.security_concerns else ""
        )
        + f"\n\nSummary: {eval_result.summary}"
    )

    try:
        resp = await client.complete(
            model=model,
            messages=[
                {"role": "system", "content": _REFLECT_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            response_format={"type": "json_object"},
            temperature=0.4,
            max_tokens=512,
        )
        raw = resp["choices"][0]["message"]["content"]
        data = json.loads(raw)
        tokens = resp.get("usage", {}).get("total_tokens", 0)
        return _parse_reflection(data, eval_result.score, tokens)

    except json.JSONDecodeError as e:
        log.warning("Reflector returned non-JSON: %s", e)
        return _fallback_reflection(eval_result)
    except Exception as e:
        log.error("Reflector failed: %s", e)
        return _fallback_reflection(eval_result)


def _parse_reflection(data: dict, score: float, tokens: int) -> Reflection:
    # Derive approach_shift if model didn't follow schema
    shift = data.get("approach_shift", "partial")
    if shift not in ("none", "partial", "complete"):
        shift = "complete" if score < 5 else "partial"

    return Reflection(
        root_cause=data.get("root_cause", "Unknown root cause"),
        key_changes=data.get("key_changes", ["Review the implementation"]),
        what_worked=data.get("what_worked", ""),
        approach_shift=shift,
        tokens=tokens,
    )


def _fallback_reflection(eval_result: EvalResult) -> Reflection:
    issues = eval_result.issues[:3] if eval_result.issues else ["Review the implementation"]
    return Reflection(
        root_cause=eval_result.summary or "Implementation did not meet requirements",
        key_changes=issues,
        what_worked="",
        approach_shift="complete" if eval_result.score < 5 else "partial",
    )
