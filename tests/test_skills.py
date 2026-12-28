import json
from pathlib import Path

import pytest

from app.skills import BUILTIN_SKILLS, SkillRegistry, read_metadata
from app.terminal import agent_turn, chat, dispatch
from tests.test_terminal import FakeModel, adapter_at, call, chunk


def write_skill(root, name="example", description="Useful for examples", body="PRIVATE BODY"):
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "SKILL.md"
    path.write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}", encoding="utf-8")
    return path


def test_discovery_only_exposes_metadata_and_reads_body_on_demand(tmp_path):
    path = write_skill(tmp_path / ".knights" / "skills")
    registry = SkillRegistry(tmp_path)
    catalog = registry.catalog()
    assert "example" in catalog and "Useful for examples" in catalog
    assert "PRIVATE BODY" not in catalog
    assert "prompt-master" in catalog
    # The body is read from disk at request time.
    path.write_text(path.read_text().replace("PRIVATE BODY", "UPDATED BODY"))
    assert "UPDATED BODY" in registry.load("example")
    assert "PRIVATE BODY" not in registry.load("example")


def test_metadata_validation_and_project_precedence(tmp_path):
    write_skill(tmp_path / ".agents" / "skills", description="Agent description")
    write_skill(tmp_path / ".knights" / "skills", description="Knights description")
    broken = tmp_path / ".knights" / "skills" / "broken" / "SKILL.md"
    broken.parent.mkdir()
    broken.write_text("---\nname: [\n---\nsecret")
    with pytest.warns(UserWarning, match="Skipping skill"):
        registry = SkillRegistry(tmp_path)
    assert registry.skills["example"].description == "Knights description"
    assert "broken" not in registry.skills
    with pytest.raises(ValueError, match="front matter"):
        read_metadata(broken)


def test_builtin_license_and_references_are_retained(tmp_path):
    registry = SkillRegistry(tmp_path)
    assert "MIT License" in (BUILTIN_SKILLS / "prompt-master" / "LICENSE").read_text()
    assert "Nidhin Joseph Nelson" in (BUILTIN_SKILLS / "prompt-master" / "LICENSE").read_text()
    assert len(registry.load("prompt-master")) > 25000
    assert registry.load("prompt-master", "references/templates.md")
    with pytest.raises(ValueError, match="Unknown skill"):
        registry.load("../prompt-master")
    for resource in ("../LICENSE", "/etc/passwd", "references/../../LICENSE", "LICENSE"):
        with pytest.raises(ValueError):
            registry.load("prompt-master", resource)


def test_reference_symlink_cannot_escape(tmp_path):
    path = write_skill(tmp_path / ".knights" / "skills")
    refs = path.parent / "references"
    refs.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("private")
    (refs / "escape.md").symlink_to(outside)
    registry = SkillRegistry(tmp_path)
    with pytest.raises(ValueError, match="escapes"):
        registry.load("example", "references/escape.md")


@pytest.mark.asyncio
async def test_model_requests_full_skill_without_truncation(tmp_path):
    body = "private skill instructions " * 1600
    write_skill(tmp_path / ".knights" / "skills", body=body)
    inputs = iter(["Do the task", "/exit"])
    from unittest.mock import patch
    model = FakeModel([
        [chunk({"tool_calls": [call("load_skill", {"name": "example"})]}, "tool_calls")],
        [chunk({"content": "done"}, "stop")],
    ])
    with patch("builtins.input", lambda _: next(inputs)):
        await chat(model, tmp_path, "fake")
    initial = model.requests[0]
    assert "load_skill" in {t["function"]["name"] for t in initial["tools"]}
    assert "private skill instructions" not in json.dumps(initial["messages"])
    result = json.loads(model.requests[1]["messages"][-1]["content"])
    assert result["success"] and result["output"].endswith(body)
    assert "truncated" not in result


@pytest.mark.asyncio
async def test_load_skill_validates_arguments_and_unknown_names(tmp_path):
    registry = SkillRegistry(tmp_path)
    adapter = adapter_at(tmp_path)
    assert not (await dispatch(adapter, "load_skill", {"name": "prompt-master"}))["success"]
    assert not (await dispatch(adapter, "load_skill", {"name": "missing"}, skills=registry))["success"]
    assert not (await dispatch(adapter, "load_skill", {"name": "prompt-master", "extra": "x"},
                               skills=registry))["success"]
    assert not (await dispatch(adapter, "load_skill", {"name": 42}, skills=registry))["success"]
