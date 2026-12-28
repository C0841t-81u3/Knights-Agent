import subprocess
import asyncio
import shutil
import json
import tempfile
from pathlib import Path
import yaml

from app.weapons.base import WeaponAdapter, WeaponResult
from app.llm.client import OpenRouterClient
from app.llm.router import model_for_step
from app.weapons.approvals import ApprovalSession


EVAL_SYSTEM = """You are a strict quality evaluator for AI-generated code and artifacts.
Evaluate the provided output against the task requirements.
Return ONLY valid JSON with this exact schema:
{
  "score": <integer 0-10>,
  "passed": <boolean, true if score >= 7>,
  "issues": [<list of specific problems>],
  "suggestions": [<list of concrete improvements>],
  "security_concerns": [<list of security issues found, empty if none>],
  "summary": "<2 sentence assessment>"
}"""


class PromptFooAdapter(WeaponAdapter):
    name = "promptfoo"
    description = "Automated eval, red-teaming, and quality scoring for generated artifacts"
    capabilities = ["eval", "testing", "quality", "security", "regression"]

    def __init__(self, config: dict, client: OpenRouterClient, approvals=None):
        super().__init__(config)
        self.client = client
        self.approvals = approvals if approvals is not None else ApprovalSession()

    async def execute(self, task: str, context: dict) -> WeaponResult:
        mode = context.get("mode", "llm_eval")

        if mode == "cli":
            executable = shutil.which("promptfoo")
            if not executable:
                return WeaponResult(weapon=self.name, success=False, output="",
                                    error="Install promptfoo explicitly before using CLI evaluation")
            approved = await self.approvals.allow_async("evaluation command", f"{executable} eval for {task!r}")
            if not approved:
                return WeaponResult(weapon=self.name, success=False, output="",
                                    error="Evaluation command denied")
            return await asyncio.to_thread(self._cli_eval, task, context, executable)
        return await self._llm_eval(task, context)

    async def _llm_eval(self, task: str, context: dict) -> WeaponResult:
        """LLM-based evaluation — always available, no CLI dependency."""
        exec_output = context.get("exec_output", "No execution output")
        files_content = context.get("files_summary", "No files generated")
        issues_hint = context.get("known_issues", "")

        user_msg = f"""Task: {task}

Execution output:
{exec_output}

Files generated:
{files_content}

Known issues hint: {issues_hint}"""

        try:
            resp = await self.client.complete(
                model=model_for_step("evaluate"),
                messages=[
                    {"role": "system", "content": EVAL_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                response_format={"type": "json_object"},
                temperature=0.2,
                max_tokens=1024,
            )
            raw = resp["choices"][0]["message"]["content"]
            data = json.loads(raw)
            tokens = resp.get("usage", {}).get("total_tokens", 0)
            return WeaponResult(
                weapon=self.name,
                success=True,
                output=data,
                token_cost=tokens,
                metadata={"mode": "llm_eval"},
            )
        except Exception as e:
            return WeaponResult(
                weapon=self.name, success=False,
                output={"score": 0, "passed": False, "issues": [str(e)],
                        "suggestions": [], "security_concerns": [], "summary": "Eval failed"},
                error=str(e),
            )

    def _cli_eval(self, task: str, context: dict, executable: str) -> WeaponResult:
        """CLI-based evaluation using the promptfoo npm package."""
        config = {
            "prompts": [context.get("prompt", task)],
            "providers": [{"id": "openai:chat:gpt-4o-mini"}],
            "tests": context.get("tests", [{"assert": [{"type": "is-json"}]}]),
        }
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            yaml.safe_dump(config, f)
            config_path = f.name

        try:
            result = subprocess.run(
                [executable, "eval", "--config", config_path,
                 "--output", "json", "--no-cache"],
                capture_output=True, text=True, timeout=120,
            )
            data = json.loads(result.stdout) if result.stdout else {}
            passed = data.get("stats", {}).get("failures", 1) == 0
            return WeaponResult(
                weapon=self.name, success=passed,
                output=data, metadata={"mode": "cli"},
            )
        except Exception as e:
            return WeaponResult(
                weapon=self.name, success=False,
                output={}, error=str(e),
            )
        finally:
            Path(config_path).unlink(missing_ok=True)
