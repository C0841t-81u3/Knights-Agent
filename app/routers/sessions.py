"""
Sessions router — CRUD for task session records.
"""
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select, delete

from app.db.models import Task, EventLog, get_session

router = APIRouter(prefix="/sessions", tags=["sessions"])


@router.get("")
async def list_sessions(
    limit: int = 50,
    status: str | None = None,
    db: Session = Depends(get_session),
):
    """List recent sessions, optionally filtered by status."""
    query = select(Task).order_by(Task.created_at.desc()).limit(limit)
    tasks = db.exec(query).all()

    if status:
        tasks = [t for t in tasks if t.status == status]

    return [
        {
            "task_id":      t.task_id,
            "prompt":       t.prompt[:120] + "..." if len(t.prompt) > 120 else t.prompt,
            "status":       t.status,
            "score":        t.score,
            "passed":       t.passed,
            "rounds":       t.rounds,
            "tokens_used":  t.tokens_used,
            "created_at":   t.created_at.isoformat(),
            "completed_at": t.completed_at.isoformat() if t.completed_at else None,
        }
        for t in tasks
    ]


@router.get("/stats")
async def session_stats(db: Session = Depends(get_session)):
    """Aggregate statistics across all sessions."""
    tasks = db.exec(select(Task)).all()

    total      = len(tasks)
    done       = sum(1 for t in tasks if t.status == "done")
    failed     = sum(1 for t in tasks if t.status == "failed")
    running    = sum(1 for t in tasks if t.status == "running")
    avg_score  = (
        sum(t.score for t in tasks if t.score is not None)
        / max(sum(1 for t in tasks if t.score is not None), 1)
    )
    total_tokens = sum(t.tokens_used or 0 for t in tasks)

    return {
        "total":        total,
        "done":         done,
        "failed":       failed,
        "running":      running,
        "pass_rate":    round(done / max(total, 1) * 100, 1),
        "avg_score":    round(avg_score, 2),
        "total_tokens": total_tokens,
    }


@router.get("/{task_id}")
async def get_session_detail(task_id: str, db: Session = Depends(get_session)):
    """Get full session detail including event log."""
    task = db.exec(select(Task).where(Task.task_id == task_id)).first()
    if not task:
        raise HTTPException(404, f"Session not found: {task_id}")

    events = db.exec(
        select(EventLog)
        .where(EventLog.task_id == task_id)
        .order_by(EventLog.created_at)
        .limit(200)
    ).all()

    return {
        "task_id":       task.task_id,
        "prompt":        task.prompt,
        "status":        task.status,
        "score":         task.score,
        "passed":        task.passed,
        "rounds":        task.rounds,
        "tokens_used":   task.tokens_used,
        "weapon_plan":   task.get_weapon_plan(),
        "files":         task.get_files(),
        "workspace_path": task.workspace_path,
        "error_message": task.error_message,
        "created_at":    task.created_at.isoformat(),
        "completed_at":  task.completed_at.isoformat() if task.completed_at else None,
        "events": [
            {
                "type":       e.event_type,
                "created_at": e.created_at.isoformat(),
            }
            for e in events
        ],
    }


@router.delete("/{task_id}")
async def delete_session(task_id: str, db: Session = Depends(get_session)):
    """Delete a session and its event log."""
    task = db.exec(select(Task).where(Task.task_id == task_id)).first()
    if not task:
        raise HTTPException(404, f"Session not found: {task_id}")

    db.exec(delete(EventLog).where(EventLog.task_id == task_id))
    db.delete(task)
    db.commit()
    return {"deleted": task_id}


@router.delete("")
async def clear_all_sessions(db: Session = Depends(get_session)):
    """Delete ALL sessions and event logs. Use with caution."""
    db.exec(delete(EventLog))
    db.exec(delete(Task))
    db.commit()
    return {"message": "All sessions cleared"}
