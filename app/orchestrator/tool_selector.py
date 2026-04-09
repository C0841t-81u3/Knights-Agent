"""
Tool selector — weapon scoring, plan validation, and dynamic weapon composition.

Separates the "which weapons to use" logic from the MetaOrchestrator,
making it independently testable and extensible.
"""
import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from app.llm.client import OpenRouterClient
from app.llm.router import model_for_step
from app.llm.prompts import WEAPON_SELECTION_PROMPT

log = logging.getLogger(__name__)


@dataclass
class WeaponEntry:
    name: str
    role: str
    order: int


@dataclass
class WeaponPlan:
    task_type: str                         # frontend|backend|fullstack|research|eval|data|devops
    complexity: str                        # low|medium|high
    domain_tags: list[str]
    weapons: list[WeaponEntry]
    agency_persona: str
    use_heretic: bool
    use_mirofish: bool
    reasoning: str
    _raw: dict = field(default_factory=dict)

    # Always-on weapons (never excluded)
    MANDATORY = {"clawcode", "openviking"}

    def weapon_names(self) -> list[str]:
        return [w.name for w in self.weapons]

    def has(self, name: str) -> bool:
        return name in self.weapon_names()

    def ordered_weapons(self) -> list[WeaponEntry]:
        return sorted(self.weapons, key=lambda w: w.order)

    def to_dict(self) -> dict:
        return {
            "task_type":     self.task_type,
            "complexity":    self.complexity,
            "domain_tags":   self.domain_tags,
            "weapons":       [{"name": w.name, "role": w.role, "order": w.order} for w in self.weapons],
            "agency_persona": self.agency_persona,
            "use_heretic":   self.use_heretic,
            "use_mirofish":  self.use_mirofish,
            "reasoning":     self.reasoning,
        }


# ─── Heuristic fallback rules ─────────────────────────────────────────────────
# Used when the LLM call fails or returns invalid JSON.

_FALLBACK_RULES: dict[str, dict] = {
    "frontend": {
        "weapons": ["impeccable", "agency", "clawcode", "openviking"],
        "persona": "ui_designer",
        "complexity": "medium",
    },
    "backend": {
        "weapons": ["agency", "clawcode", "openviking"],
        "persona": "senior_engineer",
        "complexity": "medium",
    },
    "fullstack": {
        "weapons": ["agency", "impeccable", "clawcode", "openviking", "promptfoo"],
        "persona": "fullstack_lead",
        "complexity": "high",
    },
    "devops": {
        "weapons": ["agency", "clawcode", "openviking"],
        "persona": "devops",
        "complexity": "medium",
    },
    "research": {
        "weapons": ["mirofish", "agency", "clawcode", "openviking"],
        "persona": "senior_engineer",
        "complexity": "high",
    },
    "eval": {
        "weapons": ["promptfoo", "agency", "clawcode", "openviking"],
        "persona": "qa_engineer",
        "complexity": "medium",
    },
    "data": {
        "weapons": ["agency", "clawcode", "openviking"],
        "persona": "data_scientist",
        "complexity": "medium",
    },
}


async def select(
    task: str,
    client: OpenRouterClient,
    model_override: Optional[str] = None,
) -> WeaponPlan:
    """
    Ask the LLM to select weapons for this task.
    Falls back to heuristic rules if the LLM call fails.

    Args:
        task:           The user's natural-language task string.
        client:         OpenRouterClient instance.
        model_override: Optional model override (defaults to high-tier).

    Returns:
        Validated WeaponPlan.
    """
    model = model_override or model_for_step("weapon_select")

    try:
        resp = await client.complete(
            model=model,
            messages=[
                {"role": "system", "content": WEAPON_SELECTION_PROMPT},
                {"role": "user",   "content": f"Task:\n{task}"},
            ],
            response_format={"type": "json_object"},
            temperature=0.15,
            max_tokens=1024,
        )
        raw = resp["choices"][0]["message"]["content"]
        data = json.loads(raw)
        plan = _parse_plan(data)
        log.info(
            "Weapon plan: type=%s complexity=%s weapons=%s",
            plan.task_type, plan.complexity, plan.weapon_names(),
        )
        return plan

    except json.JSONDecodeError as e:
        log.warning("Tool selector returned non-JSON: %s — using heuristic fallback", e)
        return _heuristic_plan(task)
    except Exception as e:
        log.error("Tool selector failed: %s — using heuristic fallback", e)
        return _heuristic_plan(task)


def _parse_plan(data: dict) -> WeaponPlan:
    """Parse and validate raw LLM JSON into a WeaponPlan."""
    task_type  = data.get("task_type", "backend")
    complexity = data.get("complexity", "medium")
    tags       = data.get("domain_tags", [])
    reasoning  = data.get("reasoning", "")
    persona    = data.get("agency_persona", "senior_engineer")
    heretic    = bool(data.get("use_heretic", False))
    mirofish   = bool(data.get("use_mirofish", False))

    raw_weapons = data.get("weapons", [])
    entries: list[WeaponEntry] = []
    names_seen: set[str] = set()

    for w in raw_weapons:
        name = w.get("name", "")
        if not name or name in names_seen:
            continue
        names_seen.add(name)
        entries.append(WeaponEntry(
            name=name,
            role=w.get("role", ""),
            order=int(w.get("order", len(entries) + 1)),
        ))

    # Enforce mandatory weapons
    for mandatory in WeaponPlan.MANDATORY:
        if mandatory not in names_seen:
            entries.append(WeaponEntry(
                name=mandatory,
                role="always-on runtime" if mandatory == "clawcode" else "always-on memory",
                order=len(entries) + 1,
            ))

    # Sync flags with weapon list
    if mirofish and "mirofish" not in names_seen:
        entries.append(WeaponEntry(name="mirofish", role="swarm planning", order=1))
    if heretic and "heretic" not in names_seen:
        entries.append(WeaponEntry(name="heretic", role="prompt transform", order=0))

    return WeaponPlan(
        task_type=task_type,
        complexity=complexity,
        domain_tags=tags,
        weapons=entries,
        agency_persona=persona,
        use_heretic=heretic,
        use_mirofish=mirofish,
        reasoning=reasoning,
        _raw=data,
    )


def _heuristic_plan(task: str) -> WeaponPlan:
    """Rule-based fallback when LLM selection fails."""
    task_lower = task.lower()

    # Detect type from keywords
    if any(k in task_lower for k in ("landing page", "website", "frontend", "ui ", "html", "css", "react", "vue")):
        rule_key = "frontend"
    elif any(k in task_lower for k in ("fullstack", "full-stack", "full stack", "saas")):
        rule_key = "fullstack"
    elif any(k in task_lower for k in ("devops", "docker", "kubernetes", "ci/cd", "deploy", "terraform")):
        rule_key = "devops"
    elif any(k in task_lower for k in ("research", "analyse", "analyze", "architecture", "design system", "plan")):
        rule_key = "research"
    elif any(k in task_lower for k in ("test", "eval", "benchmark", "quality")):
        rule_key = "eval"
    elif any(k in task_lower for k in ("data", "csv", "pandas", "ml ", "model", "pipeline", "etl")):
        rule_key = "data"
    else:
        rule_key = "backend"

    rule = _FALLBACK_RULES[rule_key]
    entries = [
        WeaponEntry(name=name, role=f"heuristic role for {rule_key}", order=i + 1)
        for i, name in enumerate(rule["weapons"])
    ]

    return WeaponPlan(
        task_type=rule_key,
        complexity=rule["complexity"],
        domain_tags=[rule_key],
        weapons=entries,
        agency_persona=rule["persona"],
        use_heretic=False,
        use_mirofish=rule_key == "research",
        reasoning=f"Heuristic fallback: detected task type '{rule_key}'",
    )


def score_weapon_relevance(
    weapon_name: str,
    task_tags: list[str],
    available_weapons: dict,
) -> float:
    """
    Score how relevant a given weapon is for the current task tags.
    Returns 0.0–1.0. Used for optional ranking/debug.
    """
    weapon = available_weapons.get(weapon_name)
    if weapon is None:
        return 0.0
    return weapon.can_handle(task_tags)
