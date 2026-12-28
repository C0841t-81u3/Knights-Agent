"""
Knights-Agent — FastAPI application entry point.
"""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import settings
from app.db.models import create_db
from app.routers.tasks import router as tasks_router
from app.routers.sessions import router as sessions_router
from app.routers.artifacts import router as artifacts_router
from app.web_security import COOKIE, TOKEN, protect_request, valid_token

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    create_db()
    settings.workspace_base.mkdir(parents=True, exist_ok=True)
    settings.memory_root.mkdir(parents=True, exist_ok=True)
    for sub in ("skills", "sessions", "patterns", "agents"):
        (settings.memory_root / sub).mkdir(parents=True, exist_ok=True)
    log.info("Knights-Agent started — workspaces: %s  memory: %s",
             settings.workspace_base, settings.memory_root)
    if not settings.web_token:
        log.warning("Temporary web login token: %s", TOKEN)
    yield
    # Shutdown — nothing needed


app = FastAPI(
    title="Knights-Agent",
    description="Meta-agent harness with 6 specialist weapons powered by OpenRouter + Qwen3",
    version="0.2.0",
    lifespan=lifespan,
)

app.middleware("http")(protect_request)

_static_dir = os.path.join(os.path.dirname(__file__), "ui/static")
_template_dir = os.path.join(os.path.dirname(__file__), "ui/templates")

app.mount("/static", StaticFiles(directory=_static_dir), name="static")
templates = Jinja2Templates(directory=_template_dir)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(tasks_router)
app.include_router(sessions_router)
app.include_router(artifacts_router)


@app.get("/login", response_class=HTMLResponse)
async def login_page():
    return """<!doctype html><html lang="en"><title>Knights login</title>
    <h1>Knights login</h1><form method="post" action="/login">
    <label>Web token <input type="password" name="token" required autocomplete="current-password"></label>
    <button type="submit">Sign in</button></form></html>"""


@app.post("/login")
async def login(request: Request):
    from urllib.parse import parse_qs
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > 4096:
            return HTMLResponse("Request too large", status_code=413)
    try:
        token = parse_qs(body.decode("utf-8")).get("token", [""])[0]
    except UnicodeError:
        token = ""
    if not valid_token(token):
        return HTMLResponse("Invalid token", status_code=401)
    response = RedirectResponse("/", status_code=303)
    response.set_cookie(COOKIE, TOKEN, httponly=True, secure=request.url.scheme == "https",
                        samesite="strict", max_age=43200)
    return response


@app.post("/logout")
async def logout():
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(COOKIE)
    return response


# ── UI routes ─────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/task/{task_id}", response_class=HTMLResponse)
async def task_page(request: Request, task_id: str):
    return templates.TemplateResponse(
        "task.html", {"request": request, "task_id": task_id}
    )


@app.get("/sessions-page", response_class=HTMLResponse)
async def sessions_page(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ── Health & info ─────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status":  "ok",
        "version": "0.2.0",
        "weapons": 6,
        "models": {
            "high":   settings.model_high,
            "medium": settings.model_medium,
            "low":    settings.model_low,
        },
    }


@app.get("/weapons")
async def list_weapons():
    """Return the active weapon roster."""
    from app.weapons import WEAPON_NAMES
    return {
        "weapons": WEAPON_NAMES,
        "count":   len(WEAPON_NAMES),
    }
