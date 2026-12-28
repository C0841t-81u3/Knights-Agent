"""Minimal Model Context Protocol client (stdio transport, tools only)."""
import asyncio
import json
import os
import re

from app.harness.tools import SECRET_ENV

PROTOCOL = "2025-06-18"


class MCPServer:
    def __init__(self, name: str, spec: dict, timeout: float = 60):
        self.name, self.spec, self.timeout = name, spec, timeout
        self.process = None
        self.next_id = 0
        self.lock = asyncio.Lock()

    async def start(self) -> list[dict]:
        env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
        env.update(self.spec.get("env", {}))   # secrets you pass on purpose
        self.process = await asyncio.create_subprocess_exec(
            self.spec["command"], *self.spec.get("args", []), env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, limit=8 * 1024 * 1024,
            start_new_session=os.name == "posix")
        await self.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                          "clientInfo": {"name": "knights", "version": "1"}})
        await self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        tools, cursor = [], None
        while True:
            page = await self.request("tools/list", {"cursor": cursor} if cursor else {})
            tools += page.get("tools", [])
            cursor = page.get("nextCursor")
            if not cursor:
                return tools

    async def _send(self, message):
        self.process.stdin.write((json.dumps(message) + "\n").encode())
        await self.process.stdin.drain()

    async def request(self, method, params):
        async with self.lock:
            self.next_id += 1
            request_id = self.next_id
            await self._send({"jsonrpc": "2.0", "id": request_id,
                              "method": method, "params": params})

            async def read():
                while line := await self.process.stdout.readline():
                    try:
                        message = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "method" in message:      # notification or server request
                        if "id" in message:
                            await self._send({"jsonrpc": "2.0", "id": message["id"], "error": {
                                "code": -32601, "message": "Not supported"}})
                        continue
                    if message.get("id") == request_id:
                        if "error" in message:
                            raise RuntimeError(message["error"].get("message", "MCP error"))
                        return message.get("result", {})
                raise RuntimeError(f"MCP server {self.name} closed the connection")

            return await asyncio.wait_for(read(), self.timeout)

    async def close(self):
        if self.process and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()


class MCPHub:
    def __init__(self):
        self.servers, self.tools, self.schemas, self.errors = [], {}, [], []

    async def start(self, specs: dict):
        for name, spec in specs.items():
            server = MCPServer(name, spec)
            self.servers.append(server)
            try:
                for tool in await server.start():
                    full = re.sub(r"[^\w-]", "_", f"mcp__{name}__{tool['name']}")[:64]
                    self.tools[full] = (server, tool["name"])
                    self.schemas.append({"type": "function", "function": {
                        "name": full, "description": str(tool.get("description", ""))[:1024],
                        "parameters": tool.get("inputSchema") or {"type": "object"}}})
            except Exception as exc:
                self.errors.append(f"MCP server {name} failed: {exc!r}")
                await server.close()

    async def call(self, full: str, args: dict) -> tuple[bool, str]:
        server, name = self.tools[full]
        result = await server.request("tools/call", {"name": name, "arguments": args})
        text = "\n".join(c.get("text", f"[{c.get('type')} content]")
                         for c in result.get("content", []))
        return not result.get("isError", False), text

    async def close(self):
        for server in self.servers:
            await server.close()
