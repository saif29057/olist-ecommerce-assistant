"""Tool layer used by the agent.

Two interchangeable backends expose the same three tools:

- ``DirectBackend``: calls the Python functions in-process (fast, default);
- ``MCPBackend``   : spawns the MCP server (``olist_assistant.mcp_server``) over stdio
  and calls the tools through the Model Context Protocol using
  ``langchain-mcp-adapters``. Selected with ``TOOL_BACKEND=mcp``.

The LangChain ``@tool`` objects returned by :func:`langchain_tools` are what the
LLM sees when it does tool calling.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
import threading
from functools import lru_cache
from typing import Any

from langchain_core.tools import BaseTool, tool

from olist_assistant.config import ROOT_DIR, settings
from olist_assistant.db import sql_tools
from olist_assistant.rag import retriever


class DirectBackend:
    name = "direct"

    def run_sql(self, query: str, limit: int = 200) -> dict:
        return sql_tools.run_sql(query, row_limit=limit).to_dict()

    def search_policies(self, query: str, k: int = 4, category: str | None = None,
                        doc_id: str | None = None) -> list[dict]:
        return [h.to_dict() for h in retriever.search_policies(query, k=k, category=category, doc_id=doc_id)]

    def explain_schema(self, table: str | None = None, with_samples: bool = False) -> str:
        return sql_tools.explain_schema(table, with_samples=with_samples)


def _mcp_text(result: Any) -> str:
    """Normalise what an MCP tool returns through langchain-mcp-adapters into text."""
    if isinstance(result, str):
        return result
    if isinstance(result, tuple):
        return _mcp_text(result[0])
    if isinstance(result, list):
        return "".join(
            b.get("text", "") if isinstance(b, dict) else getattr(b, "text", str(b)) for b in result
        )
    return str(result)


class MCPBackend:
    """Talks to the MCP server through a persistent stdio session on a background event loop."""

    name = "mcp"

    def __init__(self):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._ready: concurrent.futures.Future = concurrent.futures.Future()
        self._closing: asyncio.Event | None = None
        # The whole session lives in ONE task (anyio cancel scopes must be exited
        # by the task that entered them), which waits until close() is called.
        self._lifecycle_fut = asyncio.run_coroutine_threadsafe(self._lifecycle(), self._loop)
        self._tools: dict[str, BaseTool] = self._ready.result(timeout=60)

    def _call(self, coro, timeout: float = 120):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    async def _lifecycle(self):
        from langchain_mcp_adapters.client import MultiServerMCPClient
        from langchain_mcp_adapters.tools import load_mcp_tools

        self._closing = asyncio.Event()
        env = {**os.environ, "PYTHONPATH": str(ROOT_DIR / "src")}
        client = MultiServerMCPClient({
            "olist": {
                "command": sys.executable,
                "args": ["-m", "olist_assistant.mcp_server"],
                "transport": "stdio",
                "env": env,
                "cwd": str(ROOT_DIR),
            }
        })
        try:
            async with client.session("olist") as session:
                tools = await load_mcp_tools(session)
                self._ready.set_result({t.name: t for t in tools})
                await self._closing.wait()
        except Exception as exc:  # noqa: BLE001
            if not self._ready.done():
                self._ready.set_exception(exc)
            raise

    def _invoke(self, name: str, args: dict) -> str:
        args = {k: v for k, v in args.items() if v is not None}
        return _mcp_text(self._call(self._tools[name].ainvoke(args)))

    def run_sql(self, query: str, limit: int = 200) -> dict:
        return json.loads(self._invoke("run_sql", {"query": query, "limit": limit}))

    def search_policies(self, query: str, k: int = 4, category: str | None = None,
                        doc_id: str | None = None) -> list[dict]:
        return json.loads(self._invoke("search_policies", {"query": query, "k": k, "category": category, "doc_id": doc_id}))

    def explain_schema(self, table: str | None = None, with_samples: bool = False) -> str:
        return self._invoke("explain_schema", {"table": table, "with_samples": with_samples})

    def close(self):
        if self._closing is not None:
            self._loop.call_soon_threadsafe(self._closing.set)
        try:
            self._lifecycle_fut.result(timeout=10)
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)


@lru_cache(maxsize=2)
def get_backend(kind: str | None = None):
    kind = (kind or settings.tool_backend).lower()
    return MCPBackend() if kind == "mcp" else DirectBackend()


def langchain_tools(backend=None) -> list[BaseTool]:
    """LangChain tools (for LLM tool calling) bound to a backend."""
    b = backend or get_backend()

    @tool
    def run_sql(query: str) -> str:
        """Execute ONE read-only SQLite SELECT on the Olist database and return the rows as JSON."""
        return json.dumps(b.run_sql(query, limit=50), ensure_ascii=False, default=str)

    @tool
    def search_policies(query: str, category: str | None = None) -> str:
        """Search business policy documents; returns passages with their citation key [doc_id §section]."""
        return json.dumps(b.search_policies(query, k=4, category=category), ensure_ascii=False)

    @tool
    def explain_schema(table: str | None = None) -> str:
        """Describe the Olist database tables, columns and joins (optionally a single table)."""
        return b.explain_schema(table)

    return [run_sql, search_policies, explain_schema]
