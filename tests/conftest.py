import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
import pytest
from mcp_manager import MCPManager


@pytest.fixture(scope="session")
def mcp():
    """One MCPManager for the whole test session — starts all MCP servers once."""
    m = MCPManager()
    m.start_all()
    time.sleep(2)   # give servers time to register all tools
    yield m


def mcp_ok(result: str) -> bool:
    """True when an MCP call returned a usable (non-error) response."""
    bad = ("Tool error", "MCP call failed", "Unknown tool", "Error:")
    return not any(result.startswith(p) for p in bad) and "Quota exceeded" not in result


def mcp_call(mcp: MCPManager, tool: str, args: dict,
             retries: int = 1, pause: int = 60) -> str:
    """Call a tool, retrying once on quota errors."""
    result = mcp.call_tool(tool, args)
    for _ in range(retries):
        if "Quota exceeded" not in result:
            break
        time.sleep(pause)
        result = mcp.call_tool(tool, args)
    return result
