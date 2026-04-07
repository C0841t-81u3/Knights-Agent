import asyncio
import json
import uuid
import zipfile
import io
from pathlib import Path
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlmodel import Session, select
from sse_starlette.sse import EventSourceResponse

from app.db.models import Task, EventLog, get_session, engine
from app.config import settings

router = APIRouter(prefix="/tasks", tags=["tasks"])

# In-memory event queues per task_id
_event_queues: dict[str, asyncio.Queue] = {}


class TaskRequest(BaseModel):
    prompt: str
    max_rounds: Optional[int] = None


def get_queue(task_id: str) -> asyncio.Queue:
    if task_id not in _event_queues:
        _event_queues[task_id] = asyncio.Queue(maxsize=500)
    return _event_queues[task_id]


async def _run_task_background(task_id: str, prompt: str, max_rounds: Optional[int]):
    """Background coroutine: runs the orchestrator and pushes events to the queue."""
    from app.llm.client import OpenRouterClient
    from app.orchestrator.meta_orchestrator import MetaOrchestrator
    from sqlmodel import Session as DBSession

    queue = get_queue(task_id)
    client = OpenRouterClient()
    orchestrator = MetaOrchestrator(client)

    # Update task status
    with DBSession(engine) as db:
        task = db.exec(select(Task).where(Task.task_id == task_id)).first()
        if task:
            task.status = "running"
            db.add(task)
            db.commit()

    files_written = []
    passed = False
    score = 0

    try:
        async for event in orchestrator.run(task=prompt, task_id=task_id):
            await queue.put(event)

            # Persist key events to DB
            if event.get("type") == "weapon_plan":
                with DBSession(engine) as db:
                    t = db.exec(select(Task).where(Task.task_id == task_id)).first()
                    if t:
                        t.weapon_plan = json.dumps(event.get("data", {}))
                        db.add(t); db.commit()

            if event.get("type") == "file_written":
                files_written.append(event.get("path", ""))

            if event.get("type") == "loop_done":
                passed = event.get("passed", False)
                score = event.get("score", 0)

            # Log to DB
            with DBSession(engine) as db:
                log = EventLog(
                    task_id=task_id,
                    event_type=event.get("type", "unknown"),
                    event_data=json.dumps(event, default=str)[:4000],
                )
                db.add(log); db.commit()

    except Exception as e:
        error_event = {"type": "error", "message": str(e)}
        await queue.put(error_event)
        with DBSession(engine) as db:
            t = db.exec(select(Task).where(Task.task_id == task_id)).first()
            if t:
                t.status = "failed"
                t.error_message = str(e)[:500]
                db.add(t); db.commit()
    finally:
        # Final DB update
        with DBSession(engine) as db:
            t = db.exec(select(Task).where(Task.task_id == task_id)).first()
            if t and t.status != "failed":
                t.status = "done"
                t.passed = passed
                t.score = score
                t.files_written = json.dumps(list(set(files_written)))
                t.completed_at = datetime.utcnow()
                t.tokens_used = client.tokens_used
                db.add(t); db.commit()

        await client.close()
        await queue.put({"type": "stream_end"})


@router.post("")
async def create_task(req: TaskRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_session)):
    if not req.prompt.strip():
        raise HTTPException(400, "Prompt cannot be empty")
    if len(req.prompt) > 8000:
        raise HTTPException(400, "Prompt too long (max 8000 chars)")

    task_id = str(uuid.uuid4())[:12]
    task = Task(task_id=task_id, prompt=req.prompt, status="queued")
    db.add(task); db.commit()

    background_tasks.add_task(_run_task_background, task_id, req.prompt, req.max_rounds)
    return {"task_id": task_id, "status": "queued"}


@router.get("/{task_id}/stream")
async def stream_task(task_id: str):
    """SSE endpoint — streams all agent events in real time."""
    queue = get_queue(task_id)

    async def generator():
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=60.0)
                yield {"data": json.dumps(event, default=str)}
                if event.get("type") == "stream_end":
                    break
            except asyncio.TimeoutError:
                yield {"data": json.dumps({"type": "heartbeat"})}

    return EventSourceResponse(generator())


@router.get("")
async def list_tasks(db: Session = Depends(get_session)):
    tasks = db.exec(select(Task).order_by(Task.created_at.desc()).limit(50)).all()
    return [
        {
            "task_id": t.task_id,
            "prompt": t.prompt[:80] + "..." if len(t.prompt) > 80 else t.prompt,
            "status": t.status,
            "score": t.score,
            "passed": t.passed,
            "created_at": t.created_at.isoformat(),
        }
        for t in tasks
    ]


@router.get("/{task_id}")
async def get_task(task_id: str, db: Session = Depends(get_session)):
    task = db.exec(select(Task).where(Task.task_id == task_id)).first()
    if not task:
        raise HTTPException(404, "Task not found")
    return {
        "task_id": task.task_id,
        "prompt": task.prompt,
        "status": task.status,
        "score": task.score,
        "passed": task.passed,
        "rounds": task.rounds,
        "tokens_used": task.tokens_used,
        "weapon_plan": task.get_weapon_plan(),
        "files": task.get_files(),
        "workspace_path": task.workspace_path,
        "error_message": task.error_message,
        "created_at": task.created_at.isoformat(),
        "completed_at": task.completed_at.isoformat() if task.completed_at else None,
    }


@router.get("/{task_id}/download")
async def download_workspace(task_id: str):
    """Download the full workspace as a ZIP file."""
    workspace = settings.workspace_base / task_id
    if not workspace.exists():
        raise HTTPException(404, "Workspace not found")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in workspace.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(workspace))
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=knights-{task_id}.zip"},
    )


@router.get("/{task_id}/files/{file_path:path}")
async def get_file_content(task_id: str, file_path: str):
    """Get content of a specific file in the workspace."""
    workspace = settings.workspace_base / task_id
    target = (workspace / file_path).resolve()

    if not str(target).startswith(str(workspace.resolve())):
        raise HTTPException(403, "Path traversal blocked")
    if not target.exists():
        raise HTTPException(404, "File not found")

    content = target.read_text(errors="replace")
    return {"path": file_path, "content": content, "size": target.stat().st_size}
