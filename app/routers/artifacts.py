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
from app.routers.workspace_paths import (
    resolve_workspace, resolve_file, workspace_files, open_file, read_preview, workspace_zip,
)

router = APIRouter(prefix="/artifacts", tags=["artifacts"])

# Extensions we'll return as plain text for preview
TEXT_EXTENSIONS = {
    ".py", ".js", ".ts", ".html", ".css", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".md", ".txt", ".sh", ".env", ".sql",
    ".xml", ".csv", ".rst", ".tf", ".Dockerfile", ".gitignore",
}


def _resolve_workspace(task_id: str) -> Path:
    return resolve_workspace(settings.workspace_base, task_id)


def _safe_resolve(workspace: Path, file_path: str) -> Path:
    return resolve_file(workspace, file_path)


@router.get("/{task_id}")
async def list_artifacts(task_id: str):
    """List all files in a task workspace."""
    workspace = _resolve_workspace(task_id)
    files = []
    for path in workspace_files(workspace):
        if path.is_file():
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

    content = read_preview(workspace, file_path)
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

    def chunks():
        with open_file(workspace, file_path) as file:
            while chunk := file.read(65536):
                yield chunk

    from urllib.parse import quote
    return StreamingResponse(chunks(), media_type=media_type, headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(target.name, safe='')}"
    })


@router.get("/{task_id}/zip")
async def download_workspace_zip(task_id: str):
    """Download the entire workspace as a ZIP archive."""
    workspace = _resolve_workspace(task_id)

    buf = workspace_zip(workspace)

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
    if target != workspace / file_path:
        raise HTTPException(403, "Cannot delete through a symbolic link or indirect path")
    target.unlink()
    return {"deleted": file_path}


@router.delete("/{task_id}")
async def clear_workspace(task_id: str):
    """Delete all files in the workspace (keeps the directory)."""
    workspace = _resolve_workspace(task_id)
    count = 0
    for path in workspace_files(workspace):
        path.unlink()
        count += 1
    return {"task_id": task_id, "files_deleted": count}
