# app/routers/tasks.py
from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse
import asyncio, json

router = APIRouter()

@router.post("/tasks")
async def create_task(req: TaskRequest, db: Session = Depends(get_db)):
    task = Task(prompt=req.prompt, status="queued")
    db.add(task); db.commit()
    asyncio.create_task(run_agent_task(task.id, req.prompt))
    return {"task_id": task.id}

@router.get("/tasks/{task_id}/stream")
async def stream_task(task_id: int):
    async def event_generator():
        async for event in task_event_queue.subscribe(task_id):
            yield {"data": json.dumps(event)}
    return EventSourceResponse(event_generator())