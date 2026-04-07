from app.config import settings

MODEL_TIERS: dict[str, str] = {
    "high":   settings.model_high,
    "medium": settings.model_medium,
    "low":    settings.model_low,
}

FALLBACK: dict[str, str] = {
    settings.model_high:   settings.model_medium,
    settings.model_medium: settings.model_low,
    settings.model_low:    settings.model_low,
}

STEP_COMPLEXITY: dict[str, str] = {
    # High — orchestration + reasoning
    "orchestrate":    "high",
    "plan":           "high",
    "evaluate":       "high",
    "weapon_select":  "high",
    # Medium — generation
    "code":           "medium",
    "design":         "medium",
    "write":          "medium",
    "mirofish_sim":   "medium",
    "agency_persona": "medium",
    # Low — cheap passes
    "reflect":        "low",
    "tool_dispatch":  "low",
    "summarise":      "low",
    "syntax_check":   "low",
    "nanochat":       "low",
}


def model_for_step(step: str, override: str | None = None) -> str:
    if override:
        return override
    tier = STEP_COMPLEXITY.get(step, "medium")
    return MODEL_TIERS[tier]


def fallback_model(model: str) -> str:
    return FALLBACK.get(model, settings.model_low)


def tier_for_complexity(complexity: str) -> str:
    return MODEL_TIERS.get(complexity, MODEL_TIERS["medium"])
