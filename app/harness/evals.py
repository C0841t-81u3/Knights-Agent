"""Measure the harness. Each task folder holds task.json and optional files/.

task.json: {"prompt": "...", "check": "shell command that exits 0 on success"}
Tasks run in a temporary copy with edits auto-approved. Commands the agent wants
to run are refused unless your settings allow them.
"""
import asyncio
import json
import shutil
import tempfile
import time
from pathlib import Path


async def run_task(task: Path, config, client=None) -> dict:
    from app.harness.cli import Session

    spec = json.loads((task / "task.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp) / "work"
        shutil.copytree(task / "files", work) if (task / "files").is_dir() else work.mkdir()
        session = Session(work, config, client=client, mode="accept-edits",
                          ask=None, emit=lambda event: None)
        started, error = time.monotonic(), ""
        try:
            await asyncio.wait_for(session.send(spec["prompt"]), spec.get("timeout", 300))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        # The check is written by the task author, outside the agent's reach.
        proc = await asyncio.create_subprocess_shell(
            spec["check"], cwd=work, stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL)
        passed = await asyncio.wait_for(proc.wait(), 120) == 0
        tokens = session.client.tokens_used
        if client is None:
            await session.client.close()
    return {"name": task.name, "passed": passed, "error": error,
            "seconds": round(time.monotonic() - started, 1), "tokens": tokens}


async def run_suite(folder: Path, config, client=None) -> bool:
    tasks = sorted(p for p in folder.iterdir() if (p / "task.json").is_file())
    results = []
    for task in tasks:
        result = await run_task(task, config, client)
        results.append(result)
        print(f"{'PASS' if result['passed'] else 'FAIL'} {result['name']} "
              f"{result['seconds']}s {result['tokens']} tokens {result['error']}", flush=True)
    passed = sum(r["passed"] for r in results)
    print(f"{passed}/{len(results)} passed with {config.model}")
    return bool(results) and passed == len(results)
