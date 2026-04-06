# app/weapons/promptfoo.py
import subprocess, json
from app.weapons.base import WeaponAdapter, WeaponResult

class PromptFooAdapter(WeaponAdapter):
    name = "promptfoo"
    description = "Automated prompt evaluation, red-teaming, and regression testing"
    capabilities = ["eval", "testing", "quality", "security"]

    async def execute(self, task: str, context: dict) -> WeaponResult:
        config_path = context.get("config_path", "promptfoo.yaml")
        try:
            result = subprocess.run(
                ["npx", "promptfoo", "eval", "--config", config_path, "--output", "json"],
                capture_output=True, text=True, timeout=120
            )
            data = json.loads(result.stdout)
            passed = data.get("stats", {}).get("failures", 1) == 0
            return WeaponResult(weapon=self.name, success=passed,
                                output=data, metadata={"raw": result.stdout})
        except Exception as e:
            return WeaponResult(weapon=self.name, success=False, output=str(e))