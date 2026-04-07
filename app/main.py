from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from contextlib import asynccontextmanager
import os

from app.db.models import create_db
from app.routers.tasks import router as tasks_router
from app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    create_db()
    settings.workspace_base.mkdir(parents=True, exist_ok=True)
    settings.memory_root.mkdir(parents=True, exist_ok=True)
    yield
    # Shutdown — nothing needed


app = FastAPI(
    title="Knights-Agent",
    description="Meta-agent harness with 8 specialist weapons",
    version="0.1.0",
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=os.path.join(os.path.dirname(__file__), "ui/static")),
    name="static",
)

templates = Jinja2Templates(
    directory=os.path.join(os.path.dirname(__file__), "ui/templates")
)

app.include_router(tasks_router)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/task/{task_id}", response_class=HTMLResponse)
async def task_page(request: Request, task_id: str):
    return templates.TemplateResponse(
        "task.html", {"request": request, "task_id": task_id}
    )


@app.get("/health")
async def health():
    return {"status": "ok", "version": "0.1.0"}
