# app/weapons/impeccable.py
from app.weapons.base import WeaponAdapter, WeaponResult
from app.llm.client import OpenRouterClient

IMPECCABLE_SYSTEM = """
You are an expert UI/UX engineer following the Impeccable design system.
Rules:
- Use semantic HTML5. All interactive elements are keyboard accessible.
- Color: minimum 4.5:1 contrast ratio. Use CSS custom properties.
- Typography: clear hierarchy — h1 > h2 > body. Never more than 3 typefaces.
- Spacing: 8px base unit grid. Consistent component padding.
- Animations: max 300ms, ease-in-out, prefers-reduced-motion respected.
- Components: reusable, named, well-commented.
Output only clean, production-ready HTML/CSS/JS. No placeholders.
"""

class ImpeccableAdapter(WeaponAdapter):
    name = "impeccable"
    description = "High-quality frontend/UI generation with Impeccable design language"
    capabilities = ["frontend", "ui", "design", "css", "html", "components"]

    def __init__(self, config, client: OpenRouterClient):
        super().__init__(config)
        self.client = client

    async def execute(self, task: str, context: dict) -> WeaponResult:
        messages = [
            {"role": "system", "content": IMPECCABLE_SYSTEM},
            {"role": "user", "content": task}
        ]
        resp = await self.client.complete(
            model="qwen/qwen3-30b-a3b", messages=messages
        )
        content = resp["choices"][0]["message"]["content"]
        return WeaponResult(weapon=self.name, success=True, output=content,
                            token_cost=resp["usage"]["total_tokens"])