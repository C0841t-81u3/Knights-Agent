from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class WeaponResult:
    weapon: str
    success: bool
    output: Any
    artifacts: list[str] = field(default_factory=list)
    token_cost: int = 0
    metadata: dict = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "weapon": self.weapon,
            "success": self.success,
            "output": self.output if isinstance(self.output, (str, int, float, bool, list, dict)) else str(self.output),
            "artifacts": self.artifacts,
            "token_cost": self.token_cost,
            "metadata": self.metadata,
            "error": self.error,
        }


class WeaponAdapter(ABC):
    name: str = "base"
    description: str = ""
    capabilities: list[str] = []

    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    async def execute(self, task: str, context: dict) -> WeaponResult:
        """Execute this weapon's contribution. Always returns WeaponResult."""
        ...

    def can_handle(self, task_tags: list[str]) -> float:
        if not self.capabilities:
            return 0.0
        matches = sum(1 for t in task_tags if t in self.capabilities)
        return matches / len(self.capabilities)

    def __repr__(self) -> str:
        return f"<Weapon:{self.name}>"
