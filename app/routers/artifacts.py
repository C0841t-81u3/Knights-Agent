"""
Artifacts router — workspace file serving, preview, and management.
"""
import io
import mimetypes
import zipfile
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from app.config import settings

router = APIRouter(prefix="/artifacts", tags=["artifacts"])

# Extensions we'll return as plain text for preview
TEXT_EXTENSIONS = {
    ".py", ".js", ".ts", ".html", ".css", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".md", ".txt", ".sh", ".env", ".sql",
    ".xml", ".csv", ".rst", ".tf", ".Dockerfile", ".gitignore",
}


def _resolve_workspace(task_id: str) -> Path:
    ws = settings.workspace_base / task_id
    if not ws.exists():
        raise HTTPException(404, f"Workspace not found for task: {task_id}")
    return ws


def _safe_resolve(workspace: Path, file_path: str) -> Path:
    target = (workspace / file_path).resolve()
    if not str(target).startswith(str(workspace.resolve())):
        raise HTTPException(403, "Path traversal blocked")
    if not target.exists():
        raise HTTPException(404, f"File not found: {file_path}")
    return target


@router.get("/{task_id}")
async def list_artifacts(task_id: str):
    """List all files in a task workspace."""
    workspace = _resolve_workspace(task_id)
    files = []
    for path in workspace.rglob("*"):
        if path.is_file() and "__pycache__" not in str(path):
            rel = str(path.relative_to(workspace))
            stat = path.stat()
            files.append({
                "path":      rel,
                "size":      stat.st_size,
                "extension": path.suffix,
                "is_text":   path.suffix in TEXT_EXTENSIONS,
            })
    return sorted(files, key=lambda f: f["path"])


@router.get("/{task_id}/preview/{file_path:path}")
async def preview_file(task_id: str, file_path: str):
    """Return file content as text for preview (text files only)."""
    workspace = _resolve_workspace(task_id)
    target = _safe_resolve(workspace, file_path)

    if target.suffix not in TEXT_EXTENSIONS:
        raise HTTPException(415, f"Preview not supported for {target.suffix} files")

    content = target.read_text(encoding="utf-8", errors="replace")
    return {
        "task_id":   task_id,
        "path":      file_path,
        "content":   content,
        "size":      target.stat().st_size,
        "extension": target.suffix,
    }


@router.get("/{task_id}/download/{file_path:path}")
async def download_file(task_id: str, file_path: str):
    """Download a single file from the workspace."""
    workspace = _resolve_workspace(task_id)
    target = _safe_resolve(workspace, file_path)

    media_type, _ = mimetypes.guess_type(str(target))
    media_type = media_type or "application/octet-stream"

    return FileResponse(
        path=str(target),
        filename=target.name,
        media_type=media_type,
    )


@router.get("/{task_id}/zip")
async def download_workspace_zip(task_id: str):
    """Download the entire workspace as a ZIP archive."""
    workspace = _resolve_workspace(task_id)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in workspace.rglob("*"):
            if path.is_file() and "__pycache__" not in str(path):
                arcname = str(path.relative_to(workspace))
                zf.write(path, arcname)
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="knights-{task_id}.zip"'
        },
    )


@router.delete("/{task_id}/{file_path:path}")
async def delete_file(task_id: str, file_path: str):
    """Delete a specific file from the workspace."""
    workspace = _resolve_workspace(task_id)
    target = _safe_resolve(workspace, file_path)
    target.unlink()
    return {"deleted": file_path}


@router.delete("/{task_id}")
async def clear_workspace(task_id: str):
    """Delete all files in the workspace (keeps the directory)."""
    workspace = _resolve_workspace(task_id)
    count = 0
    for path in workspace.rglob("*"):
        if path.is_file():
            path.unlink()
            count += 1
    return {"task_id": task_id, "files_deleted": count}
