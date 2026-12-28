"""
Tasks router — task creation, SSE streaming, status, and workspace download.
"""
import asyncio
import json
import uuid
import zipfile
import io
from collections import deque
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlmodel import Session, select
from sse_starlette.sse import EventSourceResponse

from app.db.models import Task, EventLog, get_session, engine
from app.config import settings
from app.routers.workspace_paths import resolve_workspace, resolve_file, read_preview, workspace_zip

router = APIRouter(prefix="/tasks", tags=["tasks"])

# Per-task in-memory event queues
_event_queues = {}
_approval_sessions = {}


class EventHub:
    """Bounded replay and independent queues for SSE subscribers."""
    def __init__(self):
        self.history = deque(maxlen=1000)
        self.subscribers = set()

    def put_nowait(self, event):
        self.history.append(event)
        for queue in self.subscribers:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(event)

    async def put(self, event):
        self.put_nowait(event)

    def subscribe(self):
        queue = asyncio.Queue(maxsize=1000)
        for event in self.history:
            queue.put_nowait(event)
        self.subscribers.add(queue)
        return queue


class TaskRequest(BaseModel):
    prompt: str
    max_rounds: Optional[int] = Field(default=None, ge=1, le=50)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Prompt cannot be empty")
        if len(v) > 8000:
            raise ValueError("Prompt too long (max 8000 characters)")
        # Strip null bytes and control chars (except newlines/tabs)
        v = "".join(c for c in v if c >= " " or c in "\n\t")
        if not v.strip():
            raise ValueError("Prompt cannot be empty")
        return v.strip()


def _get_queue(task_id: str) -> EventHub:
    if task_id not in _event_queues:
        _event_queues[task_id] = EventHub()
    return _event_queues[task_id]


async def _run_agent(task_id: str, prompt: str, max_rounds: Optional[int]):
    """Background task: runs the full orchestration pipeline."""
    from app.llm.client import OpenRouterClient
    from app.orchestrator.meta_orchestrator import MetaOrchestrator
    from sqlmodel import Session as DBSession

    queue = _get_queue(task_id)
    client = OpenRouterClient()
    from app.weapons.approvals import ApprovalSession, WebApprovals
    broker = WebApprovals(asyncio.get_running_loop(), queue)
    _approval_sessions[task_id] = broker
    orchestrator = MetaOrchestrator(client, approvals=ApprovalSession(broker.prompt))

    # Mark as running
    with DBSession(engine) as db:
        task = db.exec(select(Task).where(Task.task_id == task_id)).first()
        if task:
            task.status = "running"
            db.add(task)
            db.commit()

    files_written: list[str] = []
    passed = False
    score = 0.0
    rounds = 0
    tokens = 0

    try:
        async for event in orchestrator.run(task=prompt, task_id=task_id, max_rounds=max_rounds):
            # Push to SSE queue
            await queue.put(event)

            # Track key data from events
            t = event.get("type", "")

            if t == "weapon_plan":
                with DBSession(engine) as db:
                    task = db.exec(select(Task).where(Task.task_id == task_id)).first()
                    if task:
                        task.weapon_plan = json.dumps(event.get("data", {}))
                        db.add(task)
                        db.commit()

            elif t == "file_written":
                path = event.get("path", "")
                if path:
                    files_written.append(path)

            elif t == "loop_done":
                passed = event.get("passed", False)
                score  = float(event.get("score", 0))
                rounds = int(event.get("rounds", 0))
                tokens = int(event.get("tokens", 0))

            elif t == "orchestration_start":
                ws_path = event.get("workspace", "")
                with DBSession(engine) as db:
                    task = db.exec(select(Task).where(Task.task_id == task_id)).first()
                    if task:
                        task.workspace_path = ws_path
                        db.add(task)
                        db.commit()

            # Log all events to DB (for session detail view)
            with DBSession(engine) as db:
                log_entry = EventLog(
                    task_id=task_id,
                    event_type=t,
                    event_data=json.dumps(event, default=str)[:4000],
                )
                db.add(log_entry)
                db.commit()

    except Exception as exc:
        await queue.put({"type": "error", "message": str(exc)})
        with DBSession(engine) as db:
            task = db.exec(select(Task).where(Task.task_id == task_id)).first()
            if task:
                task.status = "failed"
                task.error_message = str(exc)[:500]
                db.add(task)
                db.commit()
    finally:
        # Final status update
        with DBSession(engine) as db:
            task = db.exec(select(Task).where(Task.task_id == task_id)).first()
            if task and task.status != "failed":
                task.status        = "done"
                task.passed        = passed
                task.score         = score
                task.rounds        = rounds
                task.tokens_used   = client.tokens_used
                task.files_written = json.dumps(list(set(files_written)))
                task.completed_at  = datetime.utcnow()
                db.add(task)
                db.commit()

        _approval_sessions.pop(task_id, None)
        await client.close()
        await queue.put({"type": "stream_end"})
        # Clean up queue after a delay
        asyncio.get_running_loop().call_later(300, _event_queues.pop, task_id, None)


@router.post("")
async def create_task(
    req: TaskRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_session),
):
    task_id = str(uuid.uuid4())[:12]
    task = Task(task_id=task_id, prompt=req.prompt, status="queued")
    db.add(task)
    db.commit()
    _get_queue(task_id)

    background_tasks.add_task(_run_agent, task_id, req.prompt, req.max_rounds)
    return {"task_id": task_id, "status": "queued"}


class ApprovalResponse(BaseModel):
    answer: str


@router.post("/{task_id}/approvals/{request_id}")
async def respond_to_approval(task_id: str, request_id: str, response: ApprovalResponse):
    broker = _approval_sessions.get(task_id)
    if not broker or not broker.respond(request_id, response.answer):
        raise HTTPException(404, "Approval request not found or answer invalid")
    return {"ok": True}


@router.get("/{task_id}/stream")
async def stream_task(task_id: str):
    """SSE endpoint — streams all orchestration events in real time."""
    hub = _event_queues.get(task_id)
    if hub is None:
        raise HTTPException(404, "Task stream not found")

    async def generator():
        queue = hub.subscribe()
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=45.0)
                    yield {"data": json.dumps(event, default=str)}
                    if event.get("type") == "stream_end":
                        break
                except asyncio.TimeoutError:
                    yield {"data": json.dumps({"type": "heartbeat"})}
        finally:
            hub.subscribers.discard(queue)

    return EventSourceResponse(generator())


@router.get("")
async def list_tasks(
    limit: int = 50,
    db: Session = Depends(get_session),
):
    tasks = db.exec(select(Task).order_by(Task.created_at.desc()).limit(limit)).all()
    return [
        {
            "task_id":   t.task_id,
            "prompt":    t.prompt[:100] + "..." if len(t.prompt) > 100 else t.prompt,
            "status":    t.status,
            "score":     t.score,
            "passed":    t.passed,
            "created_at": t.created_at.isoformat(),
        }
        for t in tasks
    ]


@router.get("/{task_id}")
async def get_task(task_id: str, db: Session = Depends(get_session)):
    task = db.exec(select(Task).where(Task.task_id == task_id)).first()
    if not task:
        raise HTTPException(404, f"Task not found: {task_id}")
    return {
        "task_id":        task.task_id,
        "prompt":         task.prompt,
        "status":         task.status,
        "score":          task.score,
        "passed":         task.passed,
        "rounds":         task.rounds,
        "tokens_used":    task.tokens_used,
        "weapon_plan":    task.get_weapon_plan(),
        "files":          task.get_files(),
        "workspace_path": task.workspace_path,
        "error_message":  task.error_message,
        "created_at":     task.created_at.isoformat(),
        "completed_at":   task.completed_at.isoformat() if task.completed_at else None,
    }


@router.get("/{task_id}/download")
async def download_workspace(task_id: str):
    """Download the full workspace as a ZIP archive."""
    workspace = resolve_workspace(settings.workspace_base, task_id)
    buf = workspace_zip(workspace)

    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="knights-{task_id}.zip"'},
    )


@router.get("/{task_id}/files/{file_path:path}")
async def get_file(task_id: str, file_path: str):
    """Preview a specific workspace file."""
    workspace = resolve_workspace(settings.workspace_base, task_id)
    target = resolve_file(workspace, file_path)
    content = read_preview(workspace, file_path)
    return {
        "path":    file_path,
        "content": content,
        "size":    target.stat().st_size,
    }
