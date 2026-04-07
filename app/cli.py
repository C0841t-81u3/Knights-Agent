"""
Knights-Agent CLI runner.
Usage: python -m app.cli "build a REST API for a todo list"
"""
import asyncio
import sys
import json
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.live import Live
from rich.table import Table

console = Console()


async def run(prompt: str, verbose: bool = False):
    from app.llm.client import OpenRouterClient
    from app.orchestrator.meta_orchestrator import MetaOrchestrator

    client = OpenRouterClient()
    orchestrator = MetaOrchestrator(client)

    console.print(Panel(
        f"[bold]{prompt}[/bold]",
        title="[gold1]Knights-Agent[/gold1]",
        border_style="dim",
    ))

    files_written = []
    score = 0
    passed = False

    async for event in orchestrator.run(prompt):
        t = event.get("type", "")

        if t == "weapon_plan":
            plan = event.get("data", {})
            weapons = [w["name"] for w in plan.get("weapons", [])]
            console.print(f"\n[dim]Weapons selected:[/dim] [cyan]{', '.join(weapons)}[/cyan]")
            console.print(f"[dim]Reasoning:[/dim] {plan.get('reasoning', '')}\n")

        elif t == "step_start":
            step = event.get("step", "")
            round_n = event.get("round", "")
            label = f"[bold yellow]▶[/bold yellow] {step}"
            if round_n:
                label += f" [dim](round {round_n})[/dim]"
            console.print(label)

        elif t == "weapon_result":
            weapon = event.get("weapon", "")
            data = str(event.get("data", ""))[:200]
            console.print(f"  [purple]{weapon}[/purple] → {data}")

        elif t == "file_written":
            path = event.get("path", "")
            files_written.append(path)
            console.print(f"  [teal]📄 {path}[/teal]")

        elif t == "step_done" and event.get("step") == "evaluate":
            data = event.get("data", {})
            sc = data.get("score", 0)
            ok = data.get("passed", False)
            color = "green" if ok else ("yellow" if sc >= 4 else "red")
            console.print(f"  [{color}]Score: {sc}/10 — {'PASSED' if ok else 'FAILED'}[/{color}]")
            if not ok and verbose:
                for issue in data.get("issues", []):
                    console.print(f"    [red]• {issue}[/red]")

        elif t == "loop_done":
            passed = event.get("passed", False)
            score = event.get("score", 0)
            rounds = event.get("rounds", 0)
            tokens = event.get("tokens", 0)
            color = "green" if passed else "red"
            console.print(f"\n[{color}]{'✓ PASSED' if passed else '✗ FAILED'}[/{color}] "
                           f"— {score}/10 · {rounds} round(s) · {tokens:,} tokens")

        elif t == "orchestration_done":
            ws = event.get("workspace", "")
            if ws:
                console.print(f"\n[dim]Workspace:[/dim] {ws}")

        elif t == "error":
            console.print(f"\n[red]Error: {event.get('message', 'Unknown')}[/red]")

    await client.close()

    if files_written:
        console.print(f"\n[dim]Files generated:[/dim]")
        for f in sorted(set(files_written)):
            console.print(f"  {f}")

    return passed


def main():
    if len(sys.argv) < 2:
        console.print("[red]Usage: python -m app.cli \"your task here\"[/red]")
        sys.exit(1)

    prompt = sys.argv[1]
    verbose = "--verbose" in sys.argv or "-v" in sys.argv

    try:
        passed = asyncio.run(run(prompt, verbose))
        sys.exit(0 if passed else 1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted[/yellow]")
        sys.exit(130)


if __name__ == "__main__":
    main()
