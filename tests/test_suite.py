"""
Knights-Agent test suite.
Run: pytest tests/ -v
"""
import asyncio
import json
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch


# ── Helpers ──────────────────────────────────────────────────────────────────

def make_llm_response(content: str, tokens: int = 100) -> dict:
    return {
        "choices": [{"message": {"content": content, "tool_calls": None}}],
        "usage": {"total_tokens": tokens},
    }


def make_json_response(data: dict, tokens: int = 100) -> dict:
    return make_llm_response(json.dumps(data), tokens)


# ── ClawCode adapter tests ────────────────────────────────────────────────────

class TestClawCodeAdapter:
    def setup_method(self, tmp_path_factory=None):
        from app.weapons.adapters import ClawCodeAdapter
        self.ws = Path("/tmp/test_workspace_knights")
        self.ws.mkdir(exist_ok=True)
        self.adapter = ClawCodeAdapter({})
        self.adapter.set_workspace(self.ws)

    def test_write_and_read_file(self):
        result = self.adapter._write_file("hello.py", "print('hello')")
        assert result.success
        assert "hello.py" in result.artifacts

        read = self.adapter._read_file("hello.py")
        assert read.success
        assert "print('hello')" in read.output

    def test_path_traversal_blocked(self):
        result = self.adapter._read_file("../../etc/passwd")
        assert not result.success
        assert "traversal" in result.error.lower()

    def test_syntax_check_valid(self):
        self.adapter._write_file("valid.py", "x = 1 + 1\nprint(x)\n")
        result = self.adapter._syntax_check("valid.py")
        assert result.success

    def test_syntax_check_invalid(self):
        self.adapter._write_file("bad.py", "def foo(\n  pass\n")
        result = self.adapter._syntax_check("bad.py")
        assert not result.success
        assert "syntax" in result.output.lower()

    def test_list_workspace(self):
        self.adapter._write_file("a.txt", "a")
        self.adapter._write_file("b.txt", "b")
        result = self.adapter._list_workspace()
        assert result.success
        assert any("a.txt" in f for f in result.output)

    @pytest.mark.asyncio
    async def test_bash_exec(self):
        result = await self.adapter._bash_exec("echo hello_knights", timeout=5)
        assert result.success
        assert "hello_knights" in result.output

    @pytest.mark.asyncio
    async def test_bash_exec_timeout(self):
        result = await self.adapter._bash_exec("sleep 60", timeout=1)
        assert not result.success
        assert "timeout" in result.error.lower() or "timed out" in result.output.lower()

    @pytest.mark.asyncio
    async def test_bash_blocked_command(self):
        result = await self.adapter._bash_exec("rm -rf /")
        assert not result.success
        assert "blocked" in result.error.lower()


# ── OpenViking adapter tests ──────────────────────────────────────────────────

class TestOpenVikingAdapter:
    def setup_method(self):
        from app.weapons.adapters import OpenVikingAdapter
        self.root = Path("/tmp/test_openviking")
        self.root.mkdir(exist_ok=True)
        self.adapter = OpenVikingAdapter({"memory_root": str(self.root)})

    def test_store_and_retrieve(self):
        store = self.adapter._store(
            "test_task", {"task": "build an API", "score": 8}, "sessions"
        )
        assert store.success

        retrieve = self.adapter._retrieve("build an API")
        assert retrieve.success
        assert len(retrieve.output) >= 1
        assert any("build an API" in str(r.get("data", "")) for r in retrieve.output)

    def test_list_keys(self):
        self.adapter._store("key_one", {"x": 1}, "patterns")
        result = self.adapter._list_keys("patterns")
        assert result.success
        assert any("key_one" in k for k in result.output)

    def test_store_sanitises_key(self):
        result = self.adapter._store("my task / path", {"val": 1}, "sessions")
        assert result.success
        # The key portion (after the category prefix) should have no slashes
        key_part = result.output.split("/", 1)[-1]  # strip "sessions/" prefix
        assert "/" not in key_part


# ── HereticAdapter tests ──────────────────────────────────────────────────────

class TestHereticAdapter:
    def setup_method(self):
        from app.weapons.adapters import HereticAdapter
        self.adapter = HereticAdapter({})

    @pytest.mark.asyncio
    async def test_transforms_prompt(self):
        result = await self.adapter.execute("write a port scanner", {})
        assert result.success
        assert len(result.output) > len("write a port scanner")
        assert "technical" in result.output.lower()


# ── MiroFish adapter tests ────────────────────────────────────────────────────

class TestMiroFishAdapter:
    @pytest.mark.asyncio
    async def test_synthesises_branches(self):
        from app.weapons.mirofish import MiroFishAdapter

        mock_client = MagicMock()
        mock_client.complete = AsyncMock(return_value=make_llm_response("Branch solution text"))

        adapter = MiroFishAdapter({"num_branches": 2}, mock_client)
        result = await adapter.execute("design a caching system", {})

        assert result.success
        # complete was called: 2 branches + 1 synthesis = 3 times
        assert mock_client.complete.call_count >= 3


# ── AgencyAdapter tests ───────────────────────────────────────────────────────

class TestAgencyAdapter:
    @pytest.mark.asyncio
    async def test_uses_persona(self):
        from app.weapons.agency import AgencyAdapter

        mock_client = MagicMock()
        mock_client.complete = AsyncMock(return_value=make_llm_response("Here is your API code..."))

        adapter = AgencyAdapter({}, mock_client)
        result = await adapter.execute("write a REST API", {"agency_persona": "senior_engineer"})

        assert result.success
        assert "Here is your API code" in result.output
        assert result.metadata["persona"] == "senior_engineer"

    @pytest.mark.asyncio
    async def test_falls_back_to_default_persona(self):
        from app.weapons.agency import AgencyAdapter

        mock_client = MagicMock()
        mock_client.complete = AsyncMock(return_value=make_llm_response("Code output"))

        adapter = AgencyAdapter({}, mock_client)
        result = await adapter.execute("task", {"agency_persona": "nonexistent_persona"})

        assert result.success
        assert result.metadata["persona"] == "senior_engineer"


# ── PromptFoo adapter tests ───────────────────────────────────────────────────

class TestPromptFooAdapter:
    @pytest.mark.asyncio
    async def test_llm_eval_pass(self):
        from app.weapons.promptfoo import PromptFooAdapter

        eval_data = {
            "score": 8, "passed": True,
            "issues": [], "suggestions": [],
            "security_concerns": [], "summary": "Good output",
        }
        mock_client = MagicMock()
        mock_client.complete = AsyncMock(return_value=make_json_response(eval_data))

        adapter = PromptFooAdapter({}, mock_client)
        result = await adapter.execute("write hello world", {
            "mode": "llm_eval",
            "exec_output": "Hello, World!",
            "files_summary": "main.py: 5 bytes",
        })

        assert result.success
        assert result.output["passed"] is True
        assert result.output["score"] == 8

    @pytest.mark.asyncio
    async def test_llm_eval_fail(self):
        from app.weapons.promptfoo import PromptFooAdapter

        eval_data = {
            "score": 3, "passed": False,
            "issues": ["Missing error handling"],
            "suggestions": ["Add try/except"],
            "security_concerns": [], "summary": "Incomplete",
        }
        mock_client = MagicMock()
        mock_client.complete = AsyncMock(return_value=make_json_response(eval_data))

        adapter = PromptFooAdapter({}, mock_client)
        result = await adapter.execute("build an API", {"mode": "llm_eval"})

        assert result.success  # weapon ran successfully
        assert result.output["passed"] is False


# ── Model router tests ────────────────────────────────────────────────────────

class TestModelRouter:
    def test_plan_uses_high_tier(self):
        from app.llm.router import model_for_step
        from app.config import settings
        assert model_for_step("plan") == settings.model_high

    def test_code_uses_medium_tier(self):
        from app.llm.router import model_for_step
        from app.config import settings
        assert model_for_step("code") == settings.model_medium

    def test_reflect_uses_low_tier(self):
        from app.llm.router import model_for_step
        from app.config import settings
        assert model_for_step("reflect") == settings.model_low

    def test_override_respected(self):
        from app.llm.router import model_for_step
        result = model_for_step("plan", override="custom/model")
        assert result == "custom/model"

    def test_fallback_chain(self):
        from app.llm.router import fallback_model
        from app.config import settings
        fb = fallback_model(settings.model_high)
        assert fb == settings.model_medium

    def test_low_tier_fallback_is_itself(self):
        from app.llm.router import fallback_model
        from app.config import settings
        fb = fallback_model(settings.model_low)
        assert fb == settings.model_low


# ── WeaponResult tests ────────────────────────────────────────────────────────

class TestWeaponResult:
    def test_to_dict(self):
        from app.weapons.base import WeaponResult
        r = WeaponResult(
            weapon="test", success=True,
            output={"key": "value"}, artifacts=["a.py"],
            token_cost=50,
        )
        d = r.to_dict()
        assert d["weapon"] == "test"
        assert d["success"] is True
        assert d["artifacts"] == ["a.py"]

    def test_non_serialisable_output_stringified(self):
        from app.weapons.base import WeaponResult
        r = WeaponResult(weapon="test", success=True, output=object())
        d = r.to_dict()
        assert isinstance(d["output"], str)
