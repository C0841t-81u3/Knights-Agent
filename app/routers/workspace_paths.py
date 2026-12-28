"""Shared validation for HTTP workspace file access."""
import re
import io
import zipfile
from contextlib import contextmanager
from pathlib import Path

from fastapi import HTTPException

from app.weapons.clawcode import ClawCodeAdapter
from app.weapons.clawcode import MAX_FILE_BYTES

TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_FILES = 10000


def resolve_workspace(base: Path, task_id: str) -> Path:
    if not TASK_ID.fullmatch(task_id):
        raise HTTPException(403, "Invalid task ID")
    root = base.resolve()
    workspace = root / task_id
    if workspace.is_symlink() or not workspace.resolve().is_relative_to(root):
        raise HTTPException(403, "Invalid workspace")
    if not workspace.is_dir():
        raise HTTPException(404, "Workspace not found")
    return workspace


def resolve_file(workspace: Path, file_path: str) -> Path:
    adapter = ClawCodeAdapter({})
    adapter.workspace = workspace
    try:
        target = adapter._tool_path(file_path)
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(403, "Path access blocked") from exc
    if not target.is_file():
        raise HTTPException(404, "File not found")
    return target


@contextmanager
def open_file(workspace: Path, file_path: str):
    target = resolve_file(workspace, file_path)
    adapter = ClawCodeAdapter({})
    adapter.set_workspace(workspace)
    try:
        with adapter._open_file(str(target), canonical=True) as file:
            yield file
    except OSError as exc:
        raise HTTPException(403, "File access denied") from exc


def workspace_files(workspace: Path):
    """Yield regular, unlinked files within the workspace."""
    for path in workspace.rglob("*"):
        if path.is_symlink() or "__pycache__" in path.parts:
            continue
        try:
            relative = str(path.relative_to(workspace))
            target = resolve_file(workspace, relative)
            if target.stat().st_nlink == 1 and target == path:
                yield path
        except (HTTPException, OSError, RuntimeError):
            continue


def read_preview(workspace: Path, file_path: str) -> str:
    with open_file(workspace, file_path) as file:
        data = file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, "File exceeds the 1 MiB preview limit")
    return data.decode("utf-8", errors="replace")


def workspace_zip(workspace: Path) -> io.BytesIO:
    buf = io.BytesIO()
    total = 0
    count = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in workspace_files(workspace):
            count += 1
            if count > MAX_ARCHIVE_FILES:
                raise HTTPException(413, "Workspace contains too many files")
            relative = str(path.relative_to(workspace))
            with open_file(workspace, relative) as source, archive.open(relative, "w") as dest:
                while chunk := source.read(65536):
                    total += len(chunk)
                    if total > MAX_ARCHIVE_BYTES:
                        raise HTTPException(413, "Workspace exceeds archive size limit")
                    dest.write(chunk)
    buf.seek(0)
    return buf
