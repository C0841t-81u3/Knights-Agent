"""
Impeccable weapon — high-quality frontend/UI/UX generation.

Inspired by the Impeccable repository's design language and component standards.
Injects a comprehensive design system prompt that constrains the coder to produce
accessible, well-structured, production-ready UI code.

Applied when:
- task_type is "frontend" or "fullstack"
- The weapon_plan includes "impeccable"
"""
import logging
from app.weapons.base import WeaponAdapter, WeaponResult
from app.llm.client import OpenRouterClient
from app.llm.router import model_for_step

log = logging.getLogger(__name__)

# ── Impeccable design system rules ────────────────────────────────────────────
IMPECCABLE_SYSTEM = """
You are an expert UI/UX engineer following the Impeccable design system.

DESIGN PRINCIPLES
─────────────────
1. Semantic HTML5. Use <article>, <section>, <nav>, <aside>, <header>, <footer>, <main>.
2. Accessibility: every interactive element has a visible focus ring, aria-label or aria-labelledby,
   and keyboard operability. Contrast ratio ≥ 4.5:1 for body text, ≥ 3:1 for large text.
3. CSS custom properties for ALL colours, spacing, and typography. Never hardcode hex values inline.
4. Typography: choose a distinctive font pairing (display + body). Never default to Arial/system-ui
   without strong reason. Use Google Fonts or system-ui as last resort.
5. Spacing: 8px base unit grid. Use multiples: 4, 8, 12, 16, 24, 32, 48, 64px.
6. Motion: max 300ms for UI transitions, ease-in-out. Respect prefers-reduced-motion.
7. Components: BEM-style class naming (block__element--modifier). No utility-class frameworks
   unless explicitly requested (Tailwind is acceptable if requested).
8. Responsive: mobile-first. Breakpoints: 640px, 768px, 1024px, 1280px.
   No horizontal scroll at any breakpoint from 320px+.

CODE QUALITY RULES
──────────────────
- Write complete, production-ready files. No "add your logo here" placeholders.
- Every form input has a <label>. Every image has alt text.
- JavaScript: vanilla ES6+ unless a framework is requested. No jQuery.
- CSS: variables defined in :root. No !important except as a last resort.
- HTML: valid, well-indented, with a proper <!DOCTYPE html>, <meta charset>, <meta viewport>.
- Comment non-obvious design decisions briefly.

OUTPUT FORMAT
─────────────
Write each file completely. If multiple files, clearly separate them with:
=== filename.html ===
[full content]
=== styles.css ===
[full content]
""".strip()

# Shorter context block injected into the coder prompt when Impeccable is active
IMPECCABLE_CODER_CONTEXT = """
DESIGN REQUIREMENTS (Impeccable design system):
- Use CSS custom properties in :root for all colours and spacing
- Semantic HTML5 structure with proper landmark roles
- Keyboard accessible, ARIA labels on interactive elements
- Mobile-first responsive layout (breakpoints: 640/768/1024/1280px)
- 8px spacing grid (4, 8, 12, 16, 24, 32, 48, 64px)
- Distinctive font pairing — not Arial, not system-ui alone
- Motion ≤ 300ms, ease-in-out, prefers-reduced-motion respected
- No placeholder content — write real, complete UI copy
""".strip()


class ImpeccableAdapter(WeaponAdapter):
    name = "impeccable"
    description = (
        "High-quality frontend/UI/UX generation with full Impeccable design "
        "system compliance: accessible, semantic, responsive, production-ready."
    )
    capabilities = [
        "frontend", "ui", "design", "css", "html",
        "components", "landing", "dashboard", "forms",
    ]

    def __init__(self, config: dict, client: OpenRouterClient):
        super().__init__(config)
        self.client = client

    async def execute(self, task: str, context: dict) -> WeaponResult:
        """
        Generate UI/UX guidance or direct frontend code using the Impeccable design system.

        Modes (set via context["mode"]):
        - "generate"  (default): generate complete UI code
        - "context":  return design context string for injection into coder prompt
        """
        mode = context.get("mode", "generate")

        if mode == "context":
            return WeaponResult(
                weapon=self.name,
                success=True,
                output=IMPECCABLE_CODER_CONTEXT,
                metadata={"mode": "context"},
            )

        return await self._generate(task, context)

    async def _generate(self, task: str, context: dict) -> WeaponResult:
        memory   = context.get("memory", "")
        prior_ui = context.get("prior_ui_code", "")

        messages = [{"role": "system", "content": IMPECCABLE_SYSTEM}]

        user_parts = [task]
        if memory:
            user_parts.insert(0, f"<memory>\n{memory[:800]}\n</memory>")
        if prior_ui:
            user_parts.append(f"\nExisting code to build on:\n```\n{prior_ui[:1500]}\n```")

        messages.append({"role": "user", "content": "\n\n".join(user_parts)})

        try:
            resp = await self.client.complete(
                model=model_for_step("design"),
                messages=messages,
                temperature=0.55,
                max_tokens=6144,
            )
            content = resp["choices"][0]["message"]["content"]
            tokens  = resp.get("usage", {}).get("total_tokens", 0)
            log.info("Impeccable generated %d chars, %d tokens", len(content), tokens)
            return WeaponResult(
                weapon=self.name,
                success=True,
                output=content,
                token_cost=tokens,
                metadata={"design_system": "impeccable", "mode": "generate"},
            )
        except Exception as e:
            log.error("Impeccable generate failed: %s", e)
            return WeaponResult(
                weapon=self.name,
                success=False,
                output=IMPECCABLE_CODER_CONTEXT,  # graceful fallback — return context rules
                error=str(e),
                metadata={"mode": "generate_fallback"},
            )

    @staticmethod
    def get_design_context() -> str:
        """Static accessor for the coder context block — no LLM call needed."""
        return IMPECCABLE_CODER_CONTEXT
