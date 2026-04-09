"""
Evaluator — scores the agent's deliverable against the original task.

Uses Qwen3-235B to produce a structured JSON evaluation with:
- Numeric score (0–10)
- Pass/fail decision (threshold: 7)
- Specific issues
- Actionable suggestions
- Security concerns
- One-line summary

This module is the primary quality gate in the AI loop.
"""
import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from app.llm.client import OpenRouterClient
from app.llm.router import model_for_step
from app.weapons.clawcode import ClawCodeAdapter

log = logging.getLogger(__name__)

PASS_THRESHOLD = 7  # score >= this → passed

_EVAL_SYSTEM = """
You are a strict senior code reviewer and quality evaluator.
Assess the deliverable against the original task with zero tolerance for:
- Placeholder content ("add your content here", "TODO", "...")
- Broken imports or missing files referenced by the code
- Code that would fail on first run
- Security vulnerabilities (SQL injection, path traversal, hardcoded secrets)
- Missing error handling in I/O or network code

Return ONLY a valid JSON object matching this exact schema:
{
  "score": <integer 0-10>,
  "passed": <boolean — true if score >= 7>,
  "issues": ["specific problem 1", "specific problem 2"],
  "suggestions": ["concrete fix 1", "concrete fix 2"],
  "security_concerns": ["security issue 1"],
  "files_reviewed": ["file1.py", "file2.html"],
  "summary": "<one or two sentences>"
}

Scoring guide:
0-3  = fundamentally broken or empty
4-6  = partial implementation, significant gaps
7-8  = working, minor issues acceptable
9-10 = production-ready, no significant issues

Be honest. If the output is excellent, say so. If it's broken, be specific.
Return ONLY the JSON object. No prose, no markdown.
""".strip()


@dataclass
class EvalResult:
    score: float
    passed: bool
    issues: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    security_concerns: list[str] = field(default_factory=list)
    files_reviewed: list[str] = field(default_factory=list)
    summary: str = ""
    tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "score":             self.score,
            "passed":            self.passed,
            "issues":            self.issues,
            "suggestions":       self.suggestions,
            "security_concerns": self.security_concerns,
            "files_reviewed":    self.files_reviewed,
            "summary":           self.summary,
            "_tokens":           self.tokens,
        }


async def run(
    task: str,
    exec_result: dict,
    files_written: list[str],
    clawcode: ClawCodeAdapter,
    client: OpenRouterClient,
    model_override: Optional[str] = None,
) -> EvalResult:
    """
    Evaluate the current workspace deliverable.

    Args:
        task:          Original user task string.
        exec_result:   Dict from executor.run().to_dict().
        files_written: List of file paths created in the workspace.
        clawcode:      ClawCodeAdapter (used to read file contents for review).
        client:        OpenRouterClient instance.
        model_override: Optional model override.

    Returns:
        EvalResult with structured scoring.
    """
    model = model_override or model_for_step("evaluate")

    # Build file content summary (limited to avoid token explosion)
    file_samples = _sample_files(files_written, clawcode, max_files=6, max_chars_each=800)

    user_msg = (
        f"Original task:\n{task}\n\n"
        f"Execution results:\n{exec_result.get('combined_output', 'None')[:2000]}\n\n"
        f"Files generated ({len(files_written)}):\n"
        f"{chr(10).join(f'  - {f}' for f in files_written) or '  (none)'}\n\n"
        f"File content samples:\n{file_samples}"
    )

    try:
        resp = await client.complete(
            model=model,
            messages=[
                {"role": "system", "content": _EVAL_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            response_format={"type": "json_object"},
            temperature=0.15,
            max_tokens=1024,
        )
        raw = resp["choices"][0]["message"]["content"]
        data = json.loads(raw)
        tokens = resp.get("usage", {}).get("total_tokens", 0)
        return _parse_eval(data, tokens)

    except json.JSONDecodeError as e:
        log.warning("Evaluator returned non-JSON: %s", e)
        return _error_result(f"Evaluator returned non-JSON: {e}")
    except Exception as e:
        log.error("Evaluator failed: %s", e)
        return _error_result(str(e))


def _sample_files(
    files: list[str],
    clawcode: ClawCodeAdapter,
    max_files: int,
    max_chars_each: int,
) -> str:
    if not files:
        return "(no files)"
    parts = []
    for path in files[:max_files]:
        result = clawcode._read_file(path)
        if result.success:
            content = result.output[:max_chars_each]
            truncated = len(result.output) > max_chars_each
            parts.append(
                f"=== {path} ===\n{content}"
                + (f"\n...[+{len(result.output)-max_chars_each} chars]" if truncated else "")
            )
    return "\n\n".join(parts) or "(could not read files)"


def _parse_eval(data: dict, tokens: int) -> EvalResult:
    score = float(data.get("score", 0))
    # Enforce passed = score >= threshold, regardless of what model says
    passed = score >= PASS_THRESHOLD
    return EvalResult(
        score=score,
        passed=passed,
        issues=data.get("issues", []),
        suggestions=data.get("suggestions", []),
        security_concerns=data.get("security_concerns", []),
        files_reviewed=data.get("files_reviewed", []),
        summary=data.get("summary", ""),
        tokens=tokens,
    )


def _error_result(error: str) -> EvalResult:
    return EvalResult(
        score=0.0,
        passed=False,
        issues=[f"Evaluator error: {error}"],
        suggestions=["Retry the task"],
        summary="Evaluation failed due to internal error.",
    )
