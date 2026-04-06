# app/weapons/agency.py
from app.weapons.base import WeaponAdapter, WeaponResult
from app.llm.client import OpenRouterClient

AGENT_PERSONAS = {
    "senior_engineer":   "You are a Senior Software Engineer with 15 years experience...",
    "ui_designer":       "You are an expert UI/UX Designer specialising in SaaS products...",
    "devops":            "You are a DevOps engineer expert in CI/CD, Docker, and cloud...",
    "product_manager":   "You are a sharp Product Manager who writes tight user stories...",
    "security_analyst":  "You are a security-focused engineer who finds vulnerabilities...",
}

class AgencyAdapter(WeaponAdapter):
    name = "agency"
    description = "144 specialist agent personas for any engineering/design/product task"
    capabilities = ["backend", "frontend", "devops", "product", "security", "fullstack"]

    def __init__(self, config, client: OpenRouterClient):
        super().__init__(config)
        self.client = client

    async def execute(self, task: str, context: dict) -> WeaponResult:
        persona_key = context.get("persona", "senior_engineer")
        system_prompt = AGENT_PERSONAS.get(persona_key, AGENT_PERSONAS["senior_engineer"])
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": task}
        ]
        resp = await self.client.complete(
            model=context.get("model", "qwen/qwen3-30b-a3b"),
            messages=messages
        )
        content = resp["choices"][0]["message"]["content"]
        return WeaponResult(
            weapon=self.name, success=True, output=content,
            token_cost=resp["usage"]["total_tokens"]
        )