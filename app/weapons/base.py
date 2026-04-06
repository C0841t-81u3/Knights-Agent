# app/weapons/base.py
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

@dataclass
class WeaponResult:
    weapon: str
    success: bool
    output: Any                          # structured output (dict, str, list)
    artifacts: list[str] = field(default_factory=list)  # file paths written
    token_cost: int = 0
    metadata: dict = field(default_factory=dict)

class WeaponAdapter(ABC):
    name: str = "base"
    description: str = ""
    capabilities: list[str] = []        # tags: ["frontend", "eval", "memory", ...]

    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    async def execute(self, task: str, context: dict) -> WeaponResult:
        """Execute this weapon's contribution to the current task."""
        ...

    def can_handle(self, task_tags: list[str]) -> float:
        """Return 0.0–1.0 relevance score for this weapon given task tags."""
        matches = sum(1 for t in task_tags if t in self.capabilities)
        return matches / max(len(self.capabilities), 1)