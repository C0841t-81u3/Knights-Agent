"""
OpenViking weapon — hierarchical filesystem-based memory for Knights-agent.

Inspired by OpenViking's filesystem memory architecture: skills, sessions,
and patterns are stored as JSON files in a structured directory tree,
enabling cross-session learning and context retrieval.

Structure:
  memory/
    skills/      — reusable skill fragments (code patterns, solutions)
    sessions/    — per-task session summaries
    patterns/    — cross-task learned patterns
    agents/      — per-agent persistent state
"""
import json
import logging
import time
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

from app.weapons.base import WeaponAdapter, WeaponResult
from app.config import settings

log = logging.getLogger(__name__)

CATEGORIES = ("skills", "sessions", "patterns", "agents")


class OpenVikingAdapter(WeaponAdapter):
    name = "openviking"
    description = (
        "Persistent hierarchical filesystem memory: skills, session history, "
        "patterns, and agent state. Enables cross-session learning."
    )
    capabilities = ["memory", "context", "skills", "patterns", "retrieval", "persistence"]

    def __init__(self, config: dict):
        super().__init__(config)
        self.root = Path(config.get("memory_root", settings.memory_root))
        self._init_dirs()

    def _init_dirs(self):
        for cat in CATEGORIES:
            self._category_dir(cat).mkdir(parents=True, exist_ok=True)

    # ── WeaponAdapter.execute dispatch ────────────────────────────────────────

    async def execute(self, task: str, context: dict) -> WeaponResult:
        action = context.get("action", "retrieve")
        if action == "retrieve":
            return self._retrieve(context.get("query", task), context.get("category"))
        elif action == "store":
            return self._store(
                key=context.get("key", _slugify(task)),
                value=context.get("value", {}),
                category=context.get("category", "sessions"),
            )
        elif action == "list":
            return self._list_keys(context.get("category", ""))
        elif action == "delete":
            return self._delete(context.get("key", ""), context.get("category", "sessions"))
        elif action == "store_skill":
            return self._store_skill(
                name=context.get("name", _slugify(task)),
                description=context.get("description", task),
                code=context.get("code", ""),
                tags=context.get("tags", []),
            )
        elif action == "retrieve_skills":
            return self._retrieve_skills(context.get("query", task))
        return WeaponResult(weapon=self.name, success=False, output="", error=f"Unknown action: {action}")

    # ── Core operations ───────────────────────────────────────────────────────

    def _category_dir(self, category: str) -> Path:
        if category not in CATEGORIES:
            raise ValueError("Invalid memory category")
        directory = self.root / category
        if directory.is_symlink() or not directory.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Invalid memory directory")
        return directory

    def _memory_files(self, category: str | None):
        categories = (category,) if category else CATEGORIES
        directories = [self._category_dir(cat) for cat in categories]
        for directory in directories:
            for path in directory.rglob("*.json"):
                if (not path.is_symlink() and not path.parent.is_symlink()
                        and path.resolve().is_relative_to(directory.resolve())
                        and path.is_file() and path.stat().st_nlink == 1):
                    yield path

    def _store(self, key: str, value: Any, category: str = "sessions") -> WeaponResult:
        """Store a JSON-serialisable value under key in the given category."""
        safe_key = _slugify(key)

        if isinstance(value, dict):
            value["_stored_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            value["_key"] = safe_key

        try:
            directory = self._category_dir(category)
            target = directory / f"{safe_key}.json"
            fd, temporary = tempfile.mkstemp(dir=directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as file:
                    json.dump(value, file, indent=2, default=str)
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            rel = str(target.relative_to(self.root))
            log.debug("OpenViking store: %s/%s.json", category, safe_key)
            return WeaponResult(weapon=self.name, success=True, output=rel)
        except Exception as e:
            log.error("OpenViking store error: %s", e)
            return WeaponResult(weapon=self.name, success=False, output="", error=str(e))

    def _retrieve(
        self,
        query: str,
        category: Optional[str] = None,
    ) -> WeaponResult:
        """
        Fuzzy text search across memory files.
        Returns top-3 matching entries sorted by relevance score.
        """
        from app.safe_files import read_workspace_text
        query_lower = query.lower()
        results = []
        try:
            paths = list(self._memory_files(category))
        except (ValueError, OSError) as exc:
            return WeaponResult(weapon=self.name, success=False, output=[], error=str(exc))
        for path in paths:
            try:
                data = json.loads(read_workspace_text(self.root, path))
                text = json.dumps(data).lower()
                # Score = number of query words found in the document
                score = sum(1 for word in query_lower.split() if word in text)
                if score > 0:
                    results.append({
                        "path":  str(path.relative_to(self.root)),
                        "data":  data,
                        "score": score,
                    })
            except Exception:
                continue

        results.sort(key=lambda x: x["score"], reverse=True)
        top = results[:3]
        log.debug("OpenViking retrieve '%s': %d results, returning %d", query[:40], len(results), len(top))
        return WeaponResult(
            weapon=self.name,
            success=True,
            output=top,
            metadata={"total_found": len(results), "query": query},
        )

    def _list_keys(self, category: str = "") -> WeaponResult:
        """List all stored keys, optionally filtered by category."""
        try:
            keys = [str(p.relative_to(self.root)) for p in self._memory_files(category)]
        except (ValueError, OSError) as exc:
            return WeaponResult(weapon=self.name, success=False, output=[], error=str(exc))
        return WeaponResult(weapon=self.name, success=True, output=sorted(keys))

    def _delete(self, key: str, category: str = "sessions") -> WeaponResult:
        safe_key = _slugify(key)
        try:
            target = self._category_dir(category) / f"{safe_key}.json"
            if target.is_symlink():
                raise ValueError("Symbolic links are not supported")
        except ValueError as exc:
            return WeaponResult(weapon=self.name, success=False, output="", error=str(exc))
        if target.exists():
            target.unlink()
            return WeaponResult(weapon=self.name, success=True, output=f"Deleted: {category}/{safe_key}.json")
        return WeaponResult(weapon=self.name, success=False, output="", error=f"Key not found: {safe_key}")

    # ── Skills sub-system ─────────────────────────────────────────────────────

    def _store_skill(
        self,
        name: str,
        description: str,
        code: str,
        tags: list[str],
    ) -> WeaponResult:
        """Store a reusable code skill fragment."""
        return self._store(
            key=name,
            value={
                "name":        name,
                "description": description,
                "code":        code,
                "tags":        tags,
            },
            category="skills",
        )

    def _retrieve_skills(self, query: str) -> WeaponResult:
        """Retrieve relevant skills for a task."""
        result = self._retrieve(query, category="skills")
        skills = [
            {
                "name":        r["data"].get("name", ""),
                "description": r["data"].get("description", ""),
                "code":        r["data"].get("code", "")[:500],
                "tags":        r["data"].get("tags", []),
            }
            for r in result.output
            if isinstance(r.get("data"), dict)
        ]
        return WeaponResult(weapon=self.name, success=True, output=skills)

    # ── Context assembly helper ────────────────────────────────────────────────

    def build_memory_context(self, query: str, max_chars: int = 1200) -> str:
        """
        Retrieve relevant memory and format it as a compact context block
        for injection into planner/coder prompts.
        """
        result = self._retrieve(query)
        if not result.success or not result.output:
            return ""

        parts = []
        for item in result.output:
            data = item.get("data", {})
            if not isinstance(data, dict):
                continue
            # Format the most useful fields
            entry_lines = []
            for key in ("task", "summary", "reasoning", "score", "passed"):
                if val := data.get(key):
                    entry_lines.append(f"  {key}: {str(val)[:200]}")
            if entry_lines:
                parts.append(f"[{item['path']}]\n" + "\n".join(entry_lines))

        context = "\n\n".join(parts)
        if len(context) > max_chars:
            context = context[:max_chars] + "\n...[memory truncated]"
        return context


# ── Utility ───────────────────────────────────────────────────────────────────

def _slugify(text: str, max_len: int = 80) -> str:
    """Convert arbitrary text to a safe filesystem key."""
    import re
    slug = re.sub(r"[^\w\s-]", "", text.lower())
    slug = re.sub(r"[\s_-]+", "_", slug)
    slug = slug.strip("_")
    return slug[:max_len] or "unnamed"
