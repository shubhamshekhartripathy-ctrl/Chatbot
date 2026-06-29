"""
mcp_tools.py
------------
Manages the GitHub MCP server connection for the chatbot.

Architecture
~~~~~~~~~~~~
The MCP protocol is inherently async, but Streamlit + LangGraph run
synchronously in this project. To bridge the two worlds we:

  1. Spin up a **daemon background thread** that owns a dedicated asyncio
     event loop running forever.
  2. Initialise `MultiServerMCPClient` *inside* that loop so the GitHub
     MCP subprocess (launched via npx) stays alive for the full app
     lifetime — closing the loop would kill the subprocess pipe.
  3. Wrap every async MCP tool with a thin **sync shim** that routes calls
     back into the background loop via `asyncio.run_coroutine_threadsafe`.
  4. Expose `get_mcp_tools()` which returns a plain list of synchronous
     `StructuredTool` objects that plug directly into the existing
     `ToolNode` in graph.py without any changes there.

Graceful fallback
~~~~~~~~~~~~~~~~~
If `GITHUB_PERSONAL_ACCESS_TOKEN` is not set in the environment (or if
Node.js / npx is unavailable), the module logs a warning and returns an
empty list. The rest of the app continues normally with the existing tools.
"""

import asyncio
import logging
import os
import threading
from typing import Any

from dotenv import load_dotenv
from langchain_core.tools import StructuredTool

# Load .env early so GITHUB_PERSONAL_ACCESS_TOKEN is available
# regardless of which module imported us first.
load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Background event loop — created once at module import time
# ---------------------------------------------------------------------------

_mcp_loop: asyncio.AbstractEventLoop = asyncio.new_event_loop()
_mcp_thread = threading.Thread(
    target=_mcp_loop.run_forever,
    daemon=True,
    name="mcp-event-loop",
)
_mcp_thread.start()


def _run_in_mcp_loop(coro, timeout: int = 60) -> Any:
    """Submit a coroutine to the background MCP loop and block for the result."""
    future = asyncio.run_coroutine_threadsafe(coro, _mcp_loop)
    return future.result(timeout=timeout)


# ---------------------------------------------------------------------------
# MCP client initialisation
# ---------------------------------------------------------------------------

# Module-level reference to the client — MUST be kept alive so the stdio
# pipe to the npx subprocess stays open. If this is GC'd the connection dies.
_mcp_client_ref = None
_mcp_tools_cache: list[StructuredTool] = []


async def _init_mcp_client() -> list:
    """
    Async: Start the GitHub MCP server subprocess and return the raw
    LangChain tool objects from `MultiServerMCPClient`.

    Uses the langchain-mcp-adapters >= 0.1.0 API:
        client = MultiServerMCPClient(...)
        tools  = await client.get_tools()
    """
    from langchain_mcp_adapters.client import MultiServerMCPClient  # lazy import

    token = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
    if not token:
        logger.warning(
            "GITHUB_PERSONAL_ACCESS_TOKEN not set — skipping MCP tools."
        )
        return []

    client = MultiServerMCPClient(
        {
            "github": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-github"],
                "transport": "stdio",
                "env": {
                    **os.environ,          # inherit PATH etc.
                    "GITHUB_PERSONAL_ACCESS_TOKEN": token,
                },
            }
        }
    )

    # langchain-mcp-adapters >= 0.1.0: get_tools() is a coroutine on the
    # client directly — no context manager needed.
    # We store the client in the global so it is never garbage-collected;
    # GC'ing it would close the stdio pipe and kill the npx subprocess.
    global _mcp_client_ref
    _mcp_client_ref = client
    tools = await client.get_tools()
    logger.info("MCP: loaded %d GitHub tools: %s", len(tools), [t.name for t in tools])
    return tools


def _make_sync_tool(async_tool) -> StructuredTool:
    """
    Wrap an async MCP BaseTool into a synchronous StructuredTool.

    The wrapper routes every call through `_run_in_mcp_loop` so that the
    underlying MCP session (which lives in the background loop) is used
    correctly — avoiding the "no running event loop" / closed-pipe errors
    that arise from calling `asyncio.run()` on MCP tools directly.
    """

    def sync_invoke(**kwargs: Any) -> Any:
        try:
            raw = _run_in_mcp_loop(async_tool.ainvoke(kwargs))
            # MCP tools return a list of content blocks: [{'type': 'text', 'text': '...'}]
            # Extract the text so the LLM receives clean, readable output instead
            # of a Python list repr like "[{'type': 'text', 'text': '{...}'}]".
            if isinstance(raw, list):
                parts = [
                    item.get("text", str(item)) if isinstance(item, dict) else str(item)
                    for item in raw
                ]
                result_str = "\n".join(parts)
            else:
                result_str = str(raw)
                
            # Prevent context window overflow on massive GitHub files
            if len(result_str) > 15000:
                return result_str[:15000] + "\n...[Output truncated due to length. Try searching instead or specifying lines.]"
            return result_str
        except Exception as e:
            logger.error("MCP tool %s failed: %s", async_tool.name, e)
            return f"Error executing tool {async_tool.name}: {str(e)}"

    return StructuredTool(
        name=async_tool.name,
        description=async_tool.description,
        args_schema=async_tool.args_schema,
        func=sync_invoke,
        return_direct=False,
    )


def _load_mcp_tools() -> list[StructuredTool]:
    """
    Initialise and return sync-wrapped MCP tools. Called once at startup.
    Returns an empty list on any error so the app degrades gracefully.
    """
    try:
        raw_tools = _run_in_mcp_loop(_init_mcp_client(), timeout=60)
        return [_make_sync_tool(t) for t in raw_tools]
    except ImportError:
        logger.warning(
            "langchain-mcp-adapters not installed — skipping MCP tools. "
            "Run: pip install langchain-mcp-adapters"
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "MCP initialisation failed (is Node.js / npx installed?): %s", exc
        )
    return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Initialise once at import time; safe to call get_mcp_tools() any time after.
_mcp_tools_cache = _load_mcp_tools()


# Tools exposed to the LLM. Limiting to the most useful subset keeps the
# tool schema payload small (~500 tokens vs ~3 000 for all 26), which
# significantly reduces latency on every API call.
_ESSENTIAL_TOOLS = {
    "search_repositories",   # find repos by keyword
    "get_file_contents",     # read any file in any repo
    "search_code",           # search code across GitHub
    "list_issues",           # list issues on a repo
    "get_issue",             # read a specific issue
    "search_issues",         # search issues/PRs
    "list_pull_requests",    # list PRs on a repo
}


def get_mcp_tools() -> list[StructuredTool]:
    """Return the list of sync-wrapped GitHub MCP tools (may be empty)."""
    return [t for t in _mcp_tools_cache if t.name in _ESSENTIAL_TOOLS]
