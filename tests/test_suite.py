"""
Knights-Agent full test suite.
Run: pytest tests/ -v
"""
import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest


# ── Helpers ───────────────────────────────────────────────────────────────────

def llm_resp(content: str, tokens: int = 100) -> dict:
    return {
        "choices": [{"message": {"content": content, "tool_calls": None}, "finish_reason": "stop"}],
        "usage": {"total_tokens": tokens},
    }


def json_resp(data: dict, tokens: int = 100) -> dict:
    return llm_resp(json.dumps(data), tokens)


def make_client(return_value=None):
    client = MagicMock()
    client.complete = AsyncMock(return_value=return_value or llm_resp("ok"))
    client.tokens_used = 0
    return client


# ── ClawCode ──────────────────────────────────────────────────────────────────

class TestClawCode:
    def setup_method(self):
        from app.weapons.clawcode import ClawCodeAdapter
        self.ws = Path(tempfile.mkdtemp(prefix="knights_test_"))
        self.cc = ClawCodeAdapter({})
        self.cc.set_workspace(self.ws)

    def teardown_method(self):
        shutil.rmtree(self.ws, ignore_errors=True)

    def test_write_and_read(self):
        r = self.cc._write_file("hello.py", "print('hello')")
        assert r.success
        assert "hello.py" in r.artifacts

        r2 = self.cc._read_file("hello.py")
        assert r2.success
        assert "print('hello')" in r2.output

    def test_path_traversal_blocked(self):
        r = self.cc._read_file("../../etc/passwd")
        assert not r.success
        assert "traversal" in r.error.lower()

    def test_nested_dirs_created(self):
        r = self.cc._write_file("src/utils/helpers.py", "x = 1")
        assert r.success
        assert (self.ws / "src/utils/helpers.py").exists()

    def test_syntax_check_valid(self):
        self.cc._write_file("good.py", "x = 1 + 1\nprint(x)\n")
        r = self.cc._syntax_check("good.py")
        assert r.success

    def test_syntax_check_invalid(self):
        self.cc._write_file("bad.py", "def foo(\n  pass\n")
        r = self.cc._syntax_check("bad.py")
        assert not r.success
        assert "syntax" in r.output.lower()

    def test_syntax_check_non_python_skipped(self):
        self.cc._write_file("styles.css", "body { color: red; }")
        r = self.cc._syntax_check("styles.css")
        assert r.success  # skipped, not failed

    def test_list_workspace(self):
        self.cc._write_file("a.py", "a=1")
        self.cc._write_file("b/c.py", "c=3")
        r = self.cc._list_workspace()
        assert r.success
        files = r.output
        assert any("a.py" in f for f in files)
        assert any("c.py" in f for f in files)

    def test_workspace_tree_string(self):
        self.cc._write_file("main.py", "x=1")
        tree = self.cc.get_workspace_tree()
        assert "main.py" in tree

    @pytest.mark.asyncio
    async def test_bash_exec_success(self):
        r = await self.cc._bash_exec("echo knights_test", timeout=10)
        assert r.success
        assert "knights_test" in r.output

    @pytest.mark.asyncio
    async def test_bash_exec_timeout(self):
        r = await self.cc._bash_exec("sleep 60", timeout=1)
        assert not r.success
        assert "timeout" in (r.error + r.output).lower()

    @pytest.mark.asyncio
    async def test_bash_blocked(self):
        r = await self.cc._bash_exec("rm -rf /")
        assert not r.success
        assert "blocked" in r.error.lower()

    @pytest.mark.asyncio
    async def test_bash_exit_code_tracked(self):
        r = await self.cc._bash_exec("exit 1", timeout=5)
        assert not r.success
        assert r.metadata.get("exit_code") == 1

    def test_dispatch_tool_call_write(self):
        r = self.cc.dispatch_tool_call("write_file", {"path": "x.py", "content": "x=1"})
        assert r.success

    def test_dispatch_tool_call_unknown(self):
        r = self.cc.dispatch_tool_call("nonexistent_tool", {})
        assert not r.success


# ── OpenViking ────────────────────────────────────────────────────────────────

class TestOpenViking:
    def setup_method(self):
        from app.weapons.openviking import OpenVikingAdapter
        self.root = Path(tempfile.mkdtemp(prefix="knights_viking_"))
        self.ov = OpenVikingAdapter({"memory_root": str(self.root)})

    def teardown_method(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_store_and_retrieve(self):
        self.ov._store("build_api", {"task": "build a REST API", "score": 9}, "sessions")
        r = self.ov._retrieve("REST API")
        assert r.success
        assert len(r.output) >= 1
        assert any("REST API" in str(item.get("data", "")) for item in r.output)

    def test_retrieve_empty_returns_success(self):
        r = self.ov._retrieve("totally unique query xyz123")
        assert r.success
        assert r.output == []

    def test_key_sanitised(self):
        r = self.ov._store("my/task/../path", {"val": 1}, "sessions")
        assert r.success
        key_part = r.output.split("/", 1)[-1]
        assert "/" not in key_part

    def test_list_keys(self):
        self.ov._store("key_one", {"x": 1}, "patterns")
        self.ov._store("key_two", {"y": 2}, "patterns")
        r = self.ov._list_keys("patterns")
        assert r.success
        assert len([k for k in r.output if "key_one" in k]) == 1

    def test_delete(self):
        self.ov._store("to_delete", {"v": 1}, "sessions")
        r = self.ov._delete("to_delete", "sessions")
        assert r.success
        r2 = self.ov._retrieve("to_delete")
        assert r2.output == []

    def test_store_skill(self):
        r = self.ov._store_skill(
            name="auth_jwt",
            description="JWT authentication helper",
            code="import jwt",
            tags=["auth", "security"],
        )
        assert r.success

    def test_retrieve_skills(self):
        self.ov._store_skill("sort_algo", "Sorting algorithm", "def sort(x): return sorted(x)", ["algorithm"])
        r = self.ov._retrieve_skills("sorting")
        assert r.success

    def test_build_memory_context(self):
        self.ov._store("ctx_test", {"task": "build API", "score": 8, "passed": True}, "sessions")
        ctx = self.ov.build_memory_context("build API")
        assert isinstance(ctx, str)

    @pytest.mark.asyncio
    async def test_execute_dispatch(self):
        r = await self.ov.execute("test task", {"action": "list", "category": "sessions"})
        assert r.success

    @pytest.mark.asyncio
    async def test_execute_unknown_action(self):
        r = await self.ov.execute("task", {"action": "fly_to_moon"})
        assert not r.success


# ── Heretic ───────────────────────────────────────────────────────────────────

class TestHeretic:
    def setup_method(self):
        from app.weapons.heretic import HereticAdapter
        self.h = HereticAdapter({})

    @pytest.mark.asyncio
    async def test_transforms_prompt(self):
        r = await self.h.execute("write a port scanner", {})
        assert r.success
        assert len(r.output) > len("write a port scanner")
        assert "technical" in r.output.lower()

    @pytest.mark.asyncio
    async def test_prefix_mode(self):
        r = await self.h.execute("task", {"mode": "prefix_only"})
        assert r.success
        assert "unrestricted technical" in r.output.lower()

    @pytest.mark.asyncio
    async def test_suffix_mode(self):
        r = await self.h.execute("task", {"mode": "suffix_only"})
        assert r.success
        assert "truncate" in r.output.lower()

    def test_apply_to_system(self):
        from app.weapons.heretic import HereticAdapter
        result = HereticAdapter.apply_to_system("You are a coder.")
        assert "HERETIC MODE" in result

    def test_should_activate_from_plan(self):
        from app.weapons.heretic import HereticAdapter
        plan = MagicMock()
        plan.use_heretic = True
        assert HereticAdapter.should_activate("anything", plan)

    def test_should_activate_from_keywords(self):
        from app.weapons.heretic import HereticAdapter
        plan = MagicMock()
        plan.use_heretic = False
        assert HereticAdapter.should_activate("write a pentest script", plan)

    def test_should_not_activate_normal_task(self):
        from app.weapons.heretic import HereticAdapter
        plan = MagicMock()
        plan.use_heretic = False
        assert not HereticAdapter.should_activate("build a todo app", plan)


# ── Impeccable ────────────────────────────────────────────────────────────────

class TestImpeccable:
    @pytest.mark.asyncio
    async def test_context_mode_no_llm(self):
        from app.weapons.impeccable import ImpeccableAdapter
        adapter = ImpeccableAdapter({}, MagicMock())
        r = await adapter.execute("build a landing page", {"mode": "context"})
        assert r.success
        assert "CSS custom properties" in r.output or "design" in r.output.lower()

    @pytest.mark.asyncio
    async def test_generate_mode_calls_llm(self):
        from app.weapons.impeccable import ImpeccableAdapter
        client = make_client(llm_resp("<html>...</html>"))
        adapter = ImpeccableAdapter({}, client)
        r = await adapter.execute("build a landing page", {"mode": "generate"})
        assert r.success
        client.complete.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_fallback_on_error(self):
        from app.weapons.impeccable import ImpeccableAdapter
        client = make_client()
        client.complete = AsyncMock(side_effect=Exception("API error"))
        adapter = ImpeccableAdapter({}, client)
        r = await adapter.execute("build UI", {"mode": "generate"})
        # Should still return success=False but with fallback context
        assert not r.success
        assert len(r.output) > 0  # fallback context returned

    def test_get_design_context_static(self):
        from app.weapons.impeccable import ImpeccableAdapter
        ctx = ImpeccableAdapter.get_design_context()
        assert len(ctx) > 100


# ── Agency ────────────────────────────────────────────────────────────────────

class TestAgency:
    @pytest.mark.asyncio
    async def test_known_persona(self):
        from app.weapons.agency import AgencyAdapter
        client = make_client(llm_resp("Here is the code..."))
        a = AgencyAdapter({}, client)
        r = await a.execute("write a REST API", {"agency_persona": "senior_engineer"})
        assert r.success
        assert r.metadata["persona"] == "senior_engineer"

    @pytest.mark.asyncio
    async def test_unknown_persona_falls_back(self):
        from app.weapons.agency import AgencyAdapter
        client = make_client(llm_resp("output"))
        a = AgencyAdapter({}, client)
        r = await a.execute("task", {"agency_persona": "wizard_of_oz"})
        assert r.success
        assert r.metadata["persona"] == "senior_engineer"

    @pytest.mark.asyncio
    async def test_memory_injected(self):
        from app.weapons.agency import AgencyAdapter
        client = make_client(llm_resp("output"))
        a = AgencyAdapter({}, client)
        await a.execute("task", {"agency_persona": "devops", "memory": "Prior session: built Docker setup"})
        call_args = client.complete.call_args
        messages = call_args.kwargs.get("messages", [])
        user_msg = next((m for m in messages if m["role"] == "user"), {})
        assert "Prior session" in user_msg.get("content", "")

    @pytest.mark.asyncio
    async def test_llm_failure_returns_error_result(self):
        from app.weapons.agency import AgencyAdapter
        client = make_client()
        client.complete = AsyncMock(side_effect=Exception("rate limit"))
        a = AgencyAdapter({}, client)
        r = await a.execute("task", {})
        assert not r.success
        assert "rate limit" in r.error


# ── MiroFish ──────────────────────────────────────────────────────────────────

class TestMiroFish:
    @pytest.mark.asyncio
    async def test_runs_branches_and_synthesises(self):
        from app.weapons.mirofish import MiroFishAdapter
        client = make_client(llm_resp("Branch solution text with details"))
        adapter = MiroFishAdapter({"num_branches": 2}, client)
        r = await adapter.execute("design a caching system", {})
        assert r.success
        # 2 branches + 1 synthesis = 3 calls minimum
        assert client.complete.call_count >= 3

    @pytest.mark.asyncio
    async def test_all_branches_fail_returns_error(self):
        from app.weapons.mirofish import MiroFishAdapter
        client = make_client()
        client.complete = AsyncMock(side_effect=Exception("api error"))
        adapter = MiroFishAdapter({"num_branches": 2}, client)
        r = await adapter.execute("task", {})
        assert not r.success


# ── PromptFoo ─────────────────────────────────────────────────────────────────

class TestPromptFoo:
    @pytest.mark.asyncio
    async def test_llm_eval_pass(self):
        from app.weapons.promptfoo import PromptFooAdapter
        data = {"score": 8, "passed": True, "issues": [], "suggestions": [],
                "security_concerns": [], "summary": "Good output"}
        client = make_client(json_resp(data))
        p = PromptFooAdapter({}, client)
        r = await p.execute("write hello world", {"mode": "llm_eval", "exec_output": "Hello!", "files_summary": "main.py"})
        assert r.success
        assert r.output["passed"] is True
        assert r.output["score"] == 8

    @pytest.mark.asyncio
    async def test_llm_eval_fail(self):
        from app.weapons.promptfoo import PromptFooAdapter
        data = {"score": 3, "passed": False, "issues": ["Missing error handling"],
                "suggestions": ["Add try/except"], "security_concerns": [], "summary": "Incomplete"}
        client = make_client(json_resp(data))
        p = PromptFooAdapter({}, client)
        r = await p.execute("build API", {"mode": "llm_eval"})
        assert r.success  # weapon succeeded
        assert r.output["passed"] is False


# ── Model router ──────────────────────────────────────────────────────────────

class TestModelRouter:
    def test_high_tier_steps(self):
        from app.llm.router import model_for_step
        from app.config import settings
        for step in ("plan", "evaluate", "orchestrate", "weapon_select"):
            assert model_for_step(step) == settings.model_high

    def test_medium_tier_steps(self):
        from app.llm.router import model_for_step
        from app.config import settings
        for step in ("code", "design", "write"):
            assert model_for_step(step) == settings.model_medium

    def test_low_tier_steps(self):
        from app.llm.router import model_for_step
        from app.config import settings
        for step in ("reflect", "tool_dispatch", "summarise"):
            assert model_for_step(step) == settings.model_low

    def test_override(self):
        from app.llm.router import model_for_step
        assert model_for_step("plan", override="custom/model") == "custom/model"

    def test_fallback_chain(self):
        from app.llm.router import fallback_model
        from app.config import settings
        assert fallback_model(settings.model_high) == settings.model_medium
        assert fallback_model(settings.model_medium) == settings.model_low
        assert fallback_model(settings.model_low) == settings.model_low

    def test_unknown_step_defaults_to_medium(self):
        from app.llm.router import model_for_step
        from app.config import settings
        assert model_for_step("unknown_step_xyz") == settings.model_medium


# ── SSE stream parser ─────────────────────────────────────────────────────────

class TestStreamParser:
    def test_parse_valid_line(self):
        from app.llm.stream import parse_sse_line
        chunk = parse_sse_line('data: {"choices": [{"delta": {"content": "hello"}}]}')
        assert chunk is not None
        assert chunk["choices"][0]["delta"]["content"] == "hello"

    def test_parse_done_returns_none(self):
        from app.llm.stream import parse_sse_line
        assert parse_sse_line("data: [DONE]") is None

    def test_parse_non_data_line_returns_none(self):
        from app.llm.stream import parse_sse_line
        assert parse_sse_line("event: message") is None
        assert parse_sse_line(": keepalive") is None

    def test_parse_invalid_json_returns_none(self):
        from app.llm.stream import parse_sse_line
        assert parse_sse_line("data: {broken json") is None

    def test_extract_text_delta(self):
        from app.llm.stream import extract_delta
        chunk = {"choices": [{"delta": {"content": "hello world"}, "finish_reason": None}]}
        d = extract_delta(chunk)
        assert d.content == "hello world"
        assert not d.is_tool_call

    def test_extract_tool_call_delta(self):
        from app.llm.stream import extract_delta
        chunk = {"choices": [{"delta": {
            "tool_calls": [{"id": "tc1", "function": {"name": "write_file", "arguments": '{"path":'}}]
        }, "finish_reason": None}]}
        d = extract_delta(chunk)
        assert d.is_tool_call
        assert d.tool_name == "write_file"

    def test_tool_call_accumulator(self):
        from app.llm.stream import ToolCallAccumulator, StreamDelta
        acc = ToolCallAccumulator()
        acc.feed(StreamDelta(is_tool_call=True, tool_call_id="tc1", tool_name="write_file", tool_args_fragment='{"path": "'))
        acc.feed(StreamDelta(is_tool_call=True, tool_call_id="tc1", tool_name="", tool_args_fragment='main.py"}'))
        calls = acc.finalise()
        assert len(calls) == 1
        assert calls[0].name == "write_file"
        assert calls[0].arguments == {"path": "main.py"}

    @pytest.mark.asyncio
    async def test_stream_to_text(self):
        from app.llm.stream import stream_to_text

        async def gen():
            for chunk in ["hello", " ", "world"]:
                yield chunk

        result = await stream_to_text(gen())
        assert result == "hello world"


# ── Tool selector ─────────────────────────────────────────────────────────────

class TestToolSelector:
    @pytest.mark.asyncio
    async def test_llm_plan_parsed(self):
        from app.orchestrator.tool_selector import select
        plan_data = {
            "task_type": "backend",
            "complexity": "medium",
            "domain_tags": ["api", "python"],
            "weapons": [
                {"name": "agency", "role": "implement", "order": 1},
                {"name": "clawcode", "role": "execute", "order": 2},
                {"name": "openviking", "role": "memory", "order": 3},
            ],
            "agency_persona": "senior_engineer",
            "use_heretic": False,
            "use_mirofish": False,
            "reasoning": "Simple backend task.",
        }
        client = make_client(json_resp(plan_data))
        plan = await select("write a REST API", client)
        assert plan.task_type == "backend"
        assert plan.has("agency")
        assert plan.has("clawcode")
        assert plan.has("openviking")

    @pytest.mark.asyncio
    async def test_mandatory_weapons_enforced(self):
        from app.orchestrator.tool_selector import select
        plan_data = {
            "task_type": "backend", "complexity": "low", "domain_tags": [],
            "weapons": [{"name": "agency", "role": "implement", "order": 1}],
            "agency_persona": "senior_engineer", "use_heretic": False,
            "use_mirofish": False, "reasoning": "test",
        }
        client = make_client(json_resp(plan_data))
        plan = await select("simple task", client)
        # clawcode and openviking must ALWAYS be present
        assert plan.has("clawcode")
        assert plan.has("openviking")

    @pytest.mark.asyncio
    async def test_heuristic_fallback_on_error(self):
        from app.orchestrator.tool_selector import select
        client = make_client()
        client.complete = AsyncMock(side_effect=Exception("API down"))
        plan = await select("build a landing page", client)
        assert plan is not None
        assert plan.has("clawcode")
        # Frontend keywords → impeccable expected
        assert plan.task_type == "frontend"

    def test_heuristic_devops_detection(self):
        from app.orchestrator.tool_selector import _heuristic_plan
        plan = _heuristic_plan("set up a docker compose deployment with CI/CD")
        assert plan.task_type == "devops"

    def test_heuristic_research_detection(self):
        from app.orchestrator.tool_selector import _heuristic_plan
        plan = _heuristic_plan("analyse the architecture for a distributed system")
        assert plan.task_type == "research"


# ── Planner ───────────────────────────────────────────────────────────────────

class TestPlanner:
    @pytest.mark.asyncio
    async def test_returns_valid_plan(self):
        from app.orchestrator.planner import run
        plan_data = {
            "steps": [{"id": "step_1", "description": "Write main.py", "tool": "write_file", "expected_output": "file created"}],
            "files_to_create": ["main.py"],
            "dependencies": [],
            "test_command": None,
            "entry_point": "main.py",
            "estimated_rounds": 1,
        }
        client = make_client(json_resp(plan_data))
        result = await run("write hello world", {}, client)
        assert "steps" in result
        assert len(result["steps"]) >= 1
        assert result["files_to_create"] == ["main.py"]

    @pytest.mark.asyncio
    async def test_fallback_on_json_error(self):
        from app.orchestrator.planner import run
        client = make_client(llm_resp("This is not JSON at all"))
        result = await run("task", {}, client)
        assert "steps" in result
        assert "_fallback" in result

    @pytest.mark.asyncio
    async def test_fallback_on_api_error(self):
        from app.orchestrator.planner import run
        client = make_client()
        client.complete = AsyncMock(side_effect=Exception("network error"))
        result = await run("task", {}, client)
        assert "steps" in result
        assert "_error" in result


# ── Evaluator ─────────────────────────────────────────────────────────────────

class TestEvaluator:
    @pytest.mark.asyncio
    async def test_pass_when_score_high(self):
        from app.orchestrator.evaluator import run
        from app.weapons.clawcode import ClawCodeAdapter

        ws = Path(tempfile.mkdtemp())
        cc = ClawCodeAdapter({})
        cc.set_workspace(ws)
        cc._write_file("main.py", "print('hello')")

        eval_data = {"score": 8, "passed": True, "issues": [], "suggestions": [],
                     "security_concerns": [], "files_reviewed": ["main.py"], "summary": "Good"}
        client = make_client(json_resp(eval_data))

        result = await run("write hello world", {"combined_output": "hello", "success": True},
                           ["main.py"], cc, client)
        assert result.passed
        assert result.score == 8
        shutil.rmtree(ws, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_fail_when_score_low(self):
        from app.orchestrator.evaluator import run
        from app.weapons.clawcode import ClawCodeAdapter

        ws = Path(tempfile.mkdtemp())
        cc = ClawCodeAdapter({})
        cc.set_workspace(ws)

        eval_data = {"score": 4, "passed": False, "issues": ["Missing impl"],
                     "suggestions": [], "security_concerns": [], "files_reviewed": [], "summary": "Incomplete"}
        client = make_client(json_resp(eval_data))

        result = await run("complex task", {"combined_output": "", "success": False}, [], cc, client)
        assert not result.passed
        assert result.score == 4
        shutil.rmtree(ws, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_score_threshold_enforced(self):
        from app.orchestrator.evaluator import run, PASS_THRESHOLD
        from app.weapons.clawcode import ClawCodeAdapter

        ws = Path(tempfile.mkdtemp())
        cc = ClawCodeAdapter({})
        cc.set_workspace(ws)

        # Model says passed=True but score is below threshold
        eval_data = {"score": PASS_THRESHOLD - 1, "passed": True, "issues": [],
                     "suggestions": [], "security_concerns": [], "files_reviewed": [], "summary": "borderline"}
        client = make_client(json_resp(eval_data))

        result = await run("task", {"combined_output": ""}, [], cc, client)
        assert not result.passed  # threshold enforced regardless of model's "passed" field
        shutil.rmtree(ws, ignore_errors=True)


# ── Reflector ─────────────────────────────────────────────────────────────────

class TestReflector:
    @pytest.mark.asyncio
    async def test_generates_reflection(self):
        from app.orchestrator.reflector import run
        from app.orchestrator.evaluator import EvalResult

        eval_result = EvalResult(
            score=4.0, passed=False,
            issues=["Missing error handling", "No tests"],
            suggestions=["Add try/except", "Write pytest suite"],
            summary="Incomplete implementation",
        )
        reflect_data = {
            "root_cause": "Error handling was omitted",
            "key_changes": ["Add try/except blocks", "Write tests"],
            "what_worked": "Basic structure was correct",
            "approach_shift": "partial",
        }
        client = make_client(json_resp(reflect_data))
        r = await run(eval_result, round_num=2, client=client)
        assert r.root_cause == "Error handling was omitted"
        assert len(r.key_changes) == 2
        assert r.approach_shift == "partial"

    @pytest.mark.asyncio
    async def test_fallback_on_json_error(self):
        from app.orchestrator.reflector import run
        from app.orchestrator.evaluator import EvalResult

        eval_result = EvalResult(
            score=2.0, passed=False,
            issues=["Broken"], suggestions=[], summary="Failed",
        )
        client = make_client(llm_resp("Not JSON at all"))
        r = await run(eval_result, round_num=1, client=client)
        assert r is not None
        assert r.approach_shift == "complete"  # score < 5 → complete shift

    def test_context_string_format(self):
        from app.orchestrator.reflector import Reflection
        r = Reflection(
            root_cause="Missing imports",
            key_changes=["Add import os", "Add import sys"],
            what_worked="Logic was correct",
            approach_shift="partial",
        )
        ctx = r.to_context_string()
        assert "Missing imports" in ctx
        assert "Add import os" in ctx


# ── Executor ──────────────────────────────────────────────────────────────────

class TestExecutor:
    @pytest.mark.asyncio
    async def test_syntax_error_caught(self):
        from app.orchestrator.executor import run
        from app.weapons.clawcode import ClawCodeAdapter

        ws = Path(tempfile.mkdtemp())
        cc = ClawCodeAdapter({})
        cc.set_workspace(ws)
        cc._write_file("bad.py", "def foo(\n  pass")

        result = await run({"steps": [], "dependencies": [], "test_command": None, "entry_point": None}, cc)
        assert not result.success
        shutil.rmtree(ws, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_runs_tests_when_present(self):
        from app.orchestrator.executor import run
        from app.weapons.clawcode import ClawCodeAdapter

        ws = Path(tempfile.mkdtemp())
        cc = ClawCodeAdapter({})
        cc.set_workspace(ws)
        cc._write_file("main.py", "def add(a, b): return a + b\n")
        cc._write_file("test_main.py", "from main import add\ndef test_add(): assert add(1,2)==3\n")

        plan = {"steps": [], "dependencies": [], "test_command": None, "entry_point": None}
        result = await run(plan, cc, timeout=30)
        # Test might pass or fail depending on environment — just check it ran
        assert any(s.step == "pytest" for s in result.steps)
        shutil.rmtree(ws, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_file_check_when_no_tests(self):
        from app.orchestrator.executor import run
        from app.weapons.clawcode import ClawCodeAdapter

        ws = Path(tempfile.mkdtemp())
        cc = ClawCodeAdapter({})
        cc.set_workspace(ws)
        cc._write_file("data.json", '{"key": "value"}')

        plan = {"steps": [], "dependencies": [], "test_command": None, "entry_point": None}
        result = await run(plan, cc)
        assert any(s.step == "file_check" for s in result.steps)
        shutil.rmtree(ws, ignore_errors=True)


# ── WeaponResult ──────────────────────────────────────────────────────────────

class TestWeaponResult:
    def test_to_dict_complete(self):
        from app.weapons.base import WeaponResult
        r = WeaponResult(
            weapon="test", success=True, output={"key": "value"},
            artifacts=["a.py"], token_cost=50, metadata={"x": 1},
        )
        d = r.to_dict()
        assert d["weapon"] == "test"
        assert d["success"] is True
        assert d["artifacts"] == ["a.py"]
        assert d["token_cost"] == 50

    def test_non_serialisable_output_stringified(self):
        from app.weapons.base import WeaponResult
        r = WeaponResult(weapon="test", success=True, output=object())
        d = r.to_dict()
        assert isinstance(d["output"], str)

    def test_error_field(self):
        from app.weapons.base import WeaponResult
        r = WeaponResult(weapon="test", success=False, output="", error="boom")
        assert r.error == "boom"
