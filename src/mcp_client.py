"""Official MCP Python client helpers using the server's stdio transport."""
from __future__ import annotations

import asyncio
import atexit
import os
import sys
import threading
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import AsyncExitStack
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import Field, create_model

from src.security import guard_output

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_S = 180
_ENV_ALLOWLIST = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP")


class MCPClientError(RuntimeError):
    """Safe MCP transport or tool failure without provider details."""


def minimal_server_environment() -> dict[str, str]:
    """Pass only process-launch variables; the server loads project .env itself."""
    return {name: os.environ[name] for name in _ENV_ALLOWLIST if os.environ.get(name)}


class McpBridge:
    """Synchronous facade over one managed asynchronous MCP stdio session."""

    def __init__(self, timeout: int = TIMEOUT_S):
        self.timeout = timeout
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="midstone-mcp-loop", daemon=True)
        self.thread.start()
        self.stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None
        self._closed = False
        try:
            self.tools = self._run(self._open())
        except Exception:
            self.close()
            raise MCPClientError("Could not connect to the local MCP server.") from None
        atexit.register(self.close)

    def _run(self, coro):
        if self._closed:
            coro.close()
            raise MCPClientError("MCP client is closed.")
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(timeout=self.timeout)
        except FutureTimeout:
            future.cancel()
            raise MCPClientError("MCP operation timed out.") from None
        except MCPClientError:
            raise
        except Exception:
            raise MCPClientError("MCP operation failed safely.") from None

    async def _open(self):
        stack = AsyncExitStack()
        self.stack = stack
        try:
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "src.mcp_server"],
                cwd=ROOT,
                env=minimal_server_environment(),
            )
            read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            self.session = session
            await asyncio.wait_for(session.initialize(), timeout=self.timeout)
            listed = await asyncio.wait_for(session.list_tools(), timeout=self.timeout)
            return listed.tools
        except Exception:
            await stack.aclose()
            self.stack = None
            self.session = None
            raise

    def call(self, name: str, args: dict[str, Any]) -> str:
        if not isinstance(args, dict):
            raise MCPClientError("MCP tool arguments must be an object.")
        result = self._run(self._call(name, args))
        if getattr(result, "isError", False):
            raise MCPClientError("MCP tool returned a safe error response.")
        text = "\n".join(getattr(item, "text", "") for item in result.content)
        safe = guard_output(text)
        if safe != text:
            return safe
        return safe

    async def _call(self, name: str, args: dict[str, Any]):
        if self.session is None:
            raise MCPClientError("MCP session is unavailable.")
        return await asyncio.wait_for(self.session.call_tool(name, args), timeout=self.timeout)

    def close(self) -> None:
        if self._closed:
            return
        if self.stack is not None and self.loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(self.stack.aclose(), self.loop).result(timeout=10)
            except Exception:
                pass
        self.stack = None
        self.session = None
        self._closed = True
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        if self.thread.is_alive():
            self.thread.join(timeout=10)
        if not self.loop.is_running() and not self.loop.is_closed():
            self.loop.close()


@lru_cache(maxsize=1)
def bridge() -> McpBridge:
    return McpBridge()


def close_bridge() -> None:
    if bridge.cache_info().currsize:
        bridge().close()
        bridge.cache_clear()


def tool_names() -> list[str]:
    return [tool.name for tool in bridge().tools]


def call_tool(name: str, args: dict[str, Any]) -> str:
    return bridge().call(name, args)


def _schema_for_tool(tool: Any):
    schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None) or {}
    properties = schema.get("properties", {})
    required = set(schema.get("required", []))
    types = {"string": str, "integer": int, "number": float, "boolean": bool, "object": dict, "array": list}
    fields = {}
    for key, value in properties.items():
        py_type = types.get(value.get("type"), Any)
        default = ... if key in required else value.get("default", None)
        fields[key] = (py_type, Field(default=default, description=value.get("description")))
    return create_model(f"{tool.name.title().replace('_', '')}Input", **fields)


def mcp_tools() -> list[StructuredTool]:
    """Expose discovered MCP tools as callable LangChain tools."""
    current = bridge()
    tools = []
    for item in current.tools:
        def invoke(_name=item.name, **kwargs):
            return current.call(_name, kwargs)
        tools.append(StructuredTool.from_function(
            func=invoke, name=f"mcp_{item.name}",
            description=f"MCP tool. {item.description or item.name}",
            args_schema=_schema_for_tool(item),
        ))
    return tools
