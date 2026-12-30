"""Bounded text access using the same workspace checks as file tools."""
import io
from contextlib import contextmanager
from pathlib import Path

from app.weapons.clawcode import ClawCodeAdapter, MAX_FILE_BYTES


@contextmanager
def workspace_text(workspace: Path, path: Path):
    adapter = ClawCodeAdapter({})
    adapter.workspace = workspace.resolve()
    target = adapter._tool_path(str(path.absolute()))
    with adapter._open_file(str(target), canonical=True) as file:
        with io.TextIOWrapper(file, encoding="utf-8") as text:
            yield text


def read_workspace_text(workspace: Path, path: Path) -> str:
    adapter = ClawCodeAdapter({})
    adapter.workspace = workspace.resolve()
    if path.absolute().is_relative_to(workspace.absolute()):
        path = adapter.workspace / path.absolute().relative_to(workspace.absolute())
    target = adapter._tool_path(str(path.absolute()))
    with adapter._open_file(str(target), canonical=True) as file:
        data = file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("File exceeds the 1 MiB read limit")
    return data.decode("utf-8")
