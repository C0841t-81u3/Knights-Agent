# app/llm/router.py
MODEL_TIERS = {
    "high":   "qwen/qwen3-235b-a22b",    # orchestration, planning, final eval
    "medium": "qwen/qwen3-30b-a3b",      # code generation, design, writing
    "low":    "qwen/qwen3-8b",           # reflection, tool dispatch, quick checks
}
FALLBACK = {
    "qwen/qwen3-235b-a22b": "qwen/qwen3-30b-a3b",
    "qwen/qwen3-30b-a3b":   "qwen/qwen3-8b",
    "qwen/qwen3-8b":        "qwen/qwen3-8b",
}
STEP_COMPLEXITY = {
    "plan": "high", "evaluate": "high", "orchestrate": "high",
    "code": "medium", "design": "medium", "write": "medium",
    "reflect": "low", "tool_dispatch": "low", "summarise": "low",
}

def model_for_step(step: str, override: str = None) -> str:
    if override:
        return override
    tier = STEP_COMPLEXITY.get(step, "medium")
    return MODEL_TIERS[tier]

def fallback_model(model: str) -> str:
    return FALLBACK.get(model, "qwen/qwen3-8b")