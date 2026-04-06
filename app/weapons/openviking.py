# app/weapons/openviking.py
import json
from pathlib import Path
from app.weapons.base import WeaponAdapter, WeaponResult

class OpenVikingAdapter(WeaponAdapter):
    name = "openviking"
    description = "Hierarchical filesystem memory: skills, patterns, session history"
    capabilities = ["memory", "context", "skills", "patterns"]

    def __init__(self, config):
        super().__init__(config)
        self.root = Path(config.get("memory_root", "memory"))
        self.root.mkdir(parents=True, exist_ok=True)

    async def execute(self, task: str, context: dict) -> WeaponResult:
        action = context.get("action", "retrieve")
        if action == "retrieve":
            return self._retrieve(context.get("query", task))
        elif action == "store":
            return self._store(context.get("key"), context.get("value"))
        return WeaponResult(weapon=self.name, success=False, output="Unknown action")

    def _retrieve(self, query: str) -> WeaponResult:
        results = []
        for path in self.root.rglob("*.json"):
            data = json.loads(path.read_text())
            if any(query.lower() in str(v).lower() for v in data.values()):
                results.append(data)
        return WeaponResult(weapon=self.name, success=True, output=results[:5])

    def _store(self, key: str, value: dict) -> WeaponResult:
        target = self.root / "patterns" / f"{key}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value, indent=2))
        return WeaponResult(weapon=self.name, success=True, output=str(target))