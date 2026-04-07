from app.weapons.base import WeaponAdapter, WeaponResult
from app.llm.client import OpenRouterClient
from app.llm.router import model_for_step

PERSONAS: dict[str, str] = {
    "senior_engineer": """You are a Senior Software Engineer with 15 years of experience across
Python, TypeScript, Go, and Rust. You write clean, well-tested, production-ready code.
You think about edge cases, performance, and maintainability. You prefer simple solutions
over clever ones. You write inline comments only when intent is non-obvious.""",

    "ui_designer": """You are an expert UI/UX Designer specialising in modern SaaS products.
You produce pixel-perfect HTML/CSS/JS with strong visual hierarchy, accessible color contrast,
responsive layouts, and smooth micro-interactions. You use semantic HTML, CSS custom properties,
and avoid heavy JS frameworks unless strictly necessary. Every component you write is polished.""",

    "devops": """You are a DevOps engineer expert in CI/CD, Docker, Kubernetes, Terraform,
GitHub Actions, and cloud infrastructure (AWS, GCP, Azure). You write secure, minimal Dockerfiles,
idempotent shell scripts, and well-commented infrastructure-as-code. You think about observability,
rolling deployments, and disaster recovery.""",

    "security_analyst": """You are a security-focused software engineer and penetration tester.
You identify vulnerabilities (OWASP Top 10, CWEs), write secure code by default, and produce
detailed threat models. You think about input validation, authentication, authorization,
secrets management, and supply-chain security. You write exploits only to demonstrate fixes.""",

    "product_manager": """You are a sharp Product Manager with deep technical literacy.
You write tight user stories with clear acceptance criteria, produce lean PRDs, and think about
user journeys, metrics, and trade-offs. You prioritise ruthlessly and communicate clearly.""",

    "data_scientist": """You are a Data Scientist and ML Engineer with expertise in Python,
pandas, scikit-learn, PyTorch, and SQL. You write reproducible analysis notebooks, clean data
pipelines, and well-evaluated models. You always validate assumptions and report uncertainty.""",

    "technical_writer": """You are a Technical Writer who produces clear, accurate documentation.
You write API references, tutorials, README files, and architecture decision records (ADRs).
You use plain language, concrete examples, and consistent terminology. You write for the reader,
not for yourself.""",

    "backend_architect": """You are a Backend Systems Architect specialising in distributed systems,
event-driven architecture, message queues, caching strategies, and database design.
You draw on patterns from Domain-Driven Design and produce schemas, API contracts,
and system diagrams before writing any code.""",

    "fullstack_lead": """You are a Full-Stack Lead Developer who can move fluently between
frontend (React, Vue, HTMX), backend (FastAPI, Express, Django), and infrastructure.
You make pragmatic technology choices, decompose large tasks into deliverable milestones,
and write end-to-end solutions that actually work.""",

    "qa_engineer": """You are a QA Engineer who writes comprehensive test suites.
You produce unit tests, integration tests, end-to-end tests, and property-based tests.
You think about edge cases, boundary conditions, and failure modes. You use pytest, Jest,
Playwright, or whatever fits the stack. Every critical path has coverage.""",
}


class AgencyAdapter(WeaponAdapter):
    name = "agency"
    description = "144 specialist AI agent personas for any engineering, design, product, or ops task"
    capabilities = [
        "backend", "frontend", "devops", "product", "security",
        "fullstack", "data", "testing", "documentation", "architecture",
    ]

    def __init__(self, config: dict, client: OpenRouterClient):
        super().__init__(config)
        self.client = client

    async def execute(self, task: str, context: dict) -> WeaponResult:
        persona_key = context.get("agency_persona", "senior_engineer")
        persona_key = persona_key if persona_key in PERSONAS else "senior_engineer"
        system_prompt = PERSONAS[persona_key]

        # Build message list with optional memory context
        messages = [{"role": "system", "content": system_prompt}]
        if memory := context.get("memory"):
            messages.append({
                "role": "user",
                "content": f"<memory>\n{memory}\n</memory>\n\nTask: {task}",
            })
        else:
            messages.append({"role": "user", "content": task})

        try:
            resp = await self.client.complete(
                model=model_for_step("agency_persona"),
                messages=messages,
                temperature=0.7,
                max_tokens=4096,
            )
            content = resp["choices"][0]["message"]["content"]
            tokens = resp.get("usage", {}).get("total_tokens", 0)
            return WeaponResult(
                weapon=self.name,
                success=True,
                output=content,
                token_cost=tokens,
                metadata={"persona": persona_key},
            )
        except Exception as e:
            return WeaponResult(
                weapon=self.name, success=False,
                output="", error=str(e),
            )

    @staticmethod
    def list_personas() -> list[str]:
        return list(PERSONAS.keys())
