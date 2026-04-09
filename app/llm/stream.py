"""
SSE stream parser for OpenRouter streaming responses.
Handles delta extraction, tool-call reconstruction, and error recovery.
"""
import json
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional


@dataclass
class StreamDelta:
    """A single streamed token or tool-call fragment."""
    content: str = ""
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None
    tool_args_fragment: str = ""
    finish_reason: Optional[str] = None
    is_tool_call: bool = False


@dataclass
class ReconstructedToolCall:
    """A fully assembled tool call after stream completion."""
    id: str
    name: str
    arguments: dict = field(default_factory=dict)
    raw_arguments: str = ""


def parse_sse_line(line: str) -> Optional[dict]:
    """
    Parse a single SSE data line into a chunk dict.
    Returns None for non-data lines or [DONE].
    """
    if not line.startswith("data: "):
        return None
    payload = line[6:].strip()
    if payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def extract_delta(chunk: dict) -> StreamDelta:
    """
    Extract a StreamDelta from a raw OpenRouter chunk dict.
    Handles both content deltas and tool-call deltas.
    """
    delta = StreamDelta()
    try:
        choice = chunk["choices"][0]
        delta.finish_reason = choice.get("finish_reason")
        msg = choice.get("delta", {})

        # Plain text content
        if content := msg.get("content"):
            delta.content = content

        # Tool call fragments
        tool_calls = msg.get("tool_calls", [])
        if tool_calls:
            delta.is_tool_call = True
            tc = tool_calls[0]
            delta.tool_call_id = tc.get("id", "")
            fn = tc.get("function", {})
            delta.tool_name = fn.get("name", "")
            delta.tool_args_fragment = fn.get("arguments", "")

    except (KeyError, IndexError, TypeError):
        pass
    return delta


class ToolCallAccumulator:
    """
    Accumulates streaming tool-call fragments into complete ReconstructedToolCall objects.
    OpenRouter streams tool calls across multiple chunks; this stitches them back together.
    """

    def __init__(self):
        self._calls: dict[str, dict] = {}  # id → {name, args_str}

    def feed(self, delta: StreamDelta):
        if not delta.is_tool_call:
            return
        call_id = delta.tool_call_id or "__default__"
        if call_id not in self._calls:
            self._calls[call_id] = {"name": "", "args": ""}
        if delta.tool_name:
            self._calls[call_id]["name"] = delta.tool_name
        self._calls[call_id]["args"] += delta.tool_args_fragment

    def finalise(self) -> list[ReconstructedToolCall]:
        result = []
        for call_id, data in self._calls.items():
            raw = data["args"]
            try:
                args = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                args = {"_raw": raw}
            result.append(ReconstructedToolCall(
                id=call_id,
                name=data["name"],
                arguments=args,
                raw_arguments=raw,
            ))
        return result

    def reset(self):
        self._calls.clear()


async def stream_to_text(
    stream: AsyncIterator[str],
) -> str:
    """
    Consume a plain-text async generator (as produced by OpenRouterClient.stream)
    and collect into a single string.
    """
    parts = []
    async for chunk in stream:
        parts.append(chunk)
    return "".join(parts)


async def stream_with_callback(
    stream: AsyncIterator[str],
    on_token,
) -> str:
    """
    Stream text while calling on_token(chunk) for each delta.
    Returns the complete accumulated text.
    """
    parts = []
    async for chunk in stream:
        parts.append(chunk)
        if on_token:
            await on_token(chunk)
    return "".join(parts)
