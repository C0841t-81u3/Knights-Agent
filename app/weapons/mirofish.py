import asyncio
from app.weapons.base import WeaponAdapter, WeaponResult
from app.llm.client import OpenRouterClient
from app.llm.router import model_for_step
from app.llm.prompts import MIROFISH_SWARM_PROMPT

EXPLORATION_ANGLES = [
    "minimal and pragmatic — use the simplest possible approach",
    "scalable and robust — design for 10x growth and fault tolerance",
    "security-first — treat every input as hostile, follow OWASP",
    "developer-experience-focused — prioritise readability and DX",
    "performance-obsessed — optimise for speed and low resource use",
]

SYNTHESIS_SYSTEM = """You are a swarm synthesis engine. Multiple AI agents have explored
different solution branches. Synthesise the best ideas from each branch into a single
coherent, optimal plan. Be concrete and specific. Output the synthesis as a clear
execution plan with numbered steps."""


class MiroFishAdapter(WeaponAdapter):
    name = "mirofish"
    description = "Swarm intelligence: parallel branch exploration for complex planning"
    capabilities = ["research", "planning", "architecture", "analysis", "prediction"]

    def __init__(self, config: dict, client: OpenRouterClient):
        super().__init__(config)
        self.client = client
        self.num_branches = config.get("num_branches", 3)

    async def execute(self, task: str, context: dict) -> WeaponResult:
        angles = EXPLORATION_ANGLES[: self.num_branches]

        # Run branches in parallel
        branch_tasks = [
            self._run_branch(task, angle, i + 1)
            for i, angle in enumerate(angles)
        ]
        branches = await asyncio.gather(*branch_tasks, return_exceptions=True)

        # Filter successful branches
        valid = [b for b in branches if isinstance(b, str) and b]
        if not valid:
            return WeaponResult(
                weapon=self.name, success=False,
                output="All swarm branches failed", error="Swarm exploration failed",
            )

        # Synthesise branches
        synthesis = await self._synthesise(task, valid)
        total_tokens = sum(
            b.get("tokens", 0) for b in branches if isinstance(b, dict)
        )

        return WeaponResult(
            weapon=self.name,
            success=True,
            output=synthesis,
            token_cost=total_tokens,
            metadata={"branches": len(valid), "angles": angles},
        )

    async def _run_branch(self, task: str, angle: str, branch_id: int) -> str:
        prompt = MIROFISH_SWARM_PROMPT.format(
            branch_id=branch_id, angle=angle, task=task
        )
        try:
            resp = await self.client.complete(
                model=model_for_step("mirofish_sim"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.9,  # high temp for diversity
                max_tokens=512,
            )
            return resp["choices"][0]["message"]["content"]
        except Exception:
            return ""

    async def _synthesise(self, task: str, branches: list[str]) -> str:
        branches_text = "\n\n".join(
            f"=== Branch {i+1} ===\n{b}" for i, b in enumerate(branches)
        )
        user_msg = f"Task: {task}\n\nBranch explorations:\n{branches_text}"
        try:
            resp = await self.client.complete(
                model=model_for_step("plan"),
                messages=[
                    {"role": "system", "content": SYNTHESIS_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.3,
                max_tokens=1024,
            )
            return resp["choices"][0]["message"]["content"]
        except Exception as e:
            return f"Synthesis failed: {e}\n\nRaw branches:\n{branches_text}"
