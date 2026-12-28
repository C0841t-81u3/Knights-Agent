"""Per-task approval prompts for tool operations."""
import asyncio
import sys
import threading
import uuid
from dataclasses import dataclass, field
from typing import Callable


def terminal_prompt(action: str, detail: str) -> str:
    if not sys.stdin.isatty():
        return "n"
    try:
        safe_detail = "".join(c if c.isprintable() or c in "\n\t" else f"\\x{ord(c):02x}" for c in detail)
        print(f"Allow {action}\n{safe_detail}", flush=True)
        return input(f"[y/N/a (always allow all {action}s this session)] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "n"


class ApprovalSession:
    def __init__(self, prompt: Callable[[str, str], str] = terminal_prompt):
        self.prompt = prompt
        self.allowed_actions: set[str] = set()
        self._lock = threading.Lock()

    def allow(self, action: str, detail: str, *, cancelled=None) -> bool:
        with self._lock:
            if cancelled is not None and cancelled.is_set():
                return False
            if action in self.allowed_actions:
                return True
            answer = self.prompt(action, detail).strip().lower()
            if cancelled is not None and cancelled.is_set():
                return False
            if answer in {"a", "always"}:
                self.allowed_actions.add(action)
                return True
            return answer in {"y", "yes"}

    async def allow_async(self, action: str, detail: str) -> bool:
        cancelled = threading.Event()
        try:
            return await asyncio.to_thread(self.allow, action, detail, cancelled=cancelled)
        except asyncio.CancelledError:
            cancelled.set()
            raise


@dataclass
class PendingApproval:
    event: threading.Event = field(default_factory=threading.Event)
    answer: str = "n"


class WebApprovals:
    """Bridge blocking tool approvals to task SSE events and HTTP responses."""
    def __init__(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue):
        self.loop = loop
        self.queue = queue
        self.pending: dict[str, PendingApproval] = {}
        self.lock = threading.Lock()

    def prompt(self, action: str, detail: str) -> str:
        request_id = str(uuid.uuid4())
        request = PendingApproval()
        with self.lock:
            self.pending[request_id] = request
        self.loop.call_soon_threadsafe(self.queue.put_nowait, {
            "type": "approval_request", "request_id": request_id,
            "action": action, "detail": detail,
        })
        request.event.wait(timeout=300)
        with self.lock:
            self.pending.pop(request_id, None)
            return request.answer

    def respond(self, request_id: str, answer: str) -> bool:
        if answer not in {"y", "n", "a"}:
            return False
        with self.lock:
            request = self.pending.get(request_id)
            if not request or request.event.is_set():
                return False
            request.answer = answer
            request.event.set()
            return True
