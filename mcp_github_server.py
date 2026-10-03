"""
MCP server: search_github
Searches GitHub for repositories or code via the public REST API (no
extra dependency — stdlib urllib, same approach as mcp_google_server.py).

Auth is optional: with no token, GitHub's unauthenticated rate limits apply
(60 req/hour general, ~10 req/min for code search). Set GITHUB_TOKEN in the
environment (or lmjarvis/.env) for a classic PAT with at least "public_repo"
scope to raise those limits — never hardcode a real token here.
"""
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("GitHub-Search")

API_ROOT      = "https://api.github.com"
MAX_RESULTS   = 10
FETCH_TIMEOUT = 10


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader — mirrors mcp_manager.py's loader. Never
    overrides a var already set in the real environment."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(Path(__file__).resolve().parent / ".env")
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")


def _headers() -> dict:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "jarvis-code-mcp",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return headers


def _get(path: str, params: dict) -> dict:
    url = f"{API_ROOT}{path}?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=_headers())
    with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _search_repositories(query: str, num_results: int) -> str:
    data = _get("/search/repositories", {
        "q": query, "sort": "stars", "order": "desc", "per_page": num_results,
    })
    items = data.get("items", [])
    if not items:
        return f"No GitHub repositories found for: '{query}'."
    lines = [f"GitHub repository results for '{query}':\n"]
    for i, repo in enumerate(items, 1):
        desc = (repo.get("description") or "").strip()
        lines.append(
            f"{i}. {repo.get('full_name')} (★ {repo.get('stargazers_count', 0)})\n"
            f"   {repo.get('html_url')}\n"
            f"   {desc}\n"
        )
    return "\n".join(lines)


def _search_code(query: str, num_results: int) -> str:
    data = _get("/search/code", {"q": query, "per_page": num_results})
    items = data.get("items", [])
    if not items:
        return f"No GitHub code results found for: '{query}'."
    lines = [f"GitHub code search results for '{query}':\n"]
    for i, item in enumerate(items, 1):
        repo = item.get("repository", {}) or {}
        lines.append(
            f"{i}. {item.get('path')} in {repo.get('full_name')}\n"
            f"   {item.get('html_url')}\n"
        )
    return "\n".join(lines)


@mcp.tool()
def search_github(query: str, search_type: str = "repositories", num_results: int = 5) -> str:
    """
    Search GitHub for existing repositories or code that solve a given problem.
    Use search_type="repositories" (default) to find relevant projects/libraries,
    or search_type="code" to find actual source snippets matching the query
    (e.g. a specific function signature or error-handling pattern).

    :param query: GitHub search query. Supports GitHub's search qualifiers,
                  e.g. "sieve of eratosthenes language:python".
    :param search_type: "repositories" or "code".
    :param num_results: How many results to return (default 5, max 10).
    """
    num_results = max(1, min(int(num_results or 5), MAX_RESULTS))
    sys.stderr.write(f"[MCP LOG] GitHub {search_type} search for: '{query}'\n")
    sys.stderr.flush()
    try:
        if search_type == "code":
            return _search_code(query, num_results)
        return _search_repositories(query, num_results)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            return (
                f"[GitHub search error: {e.code} {e.reason} — rate-limited or auth required. "
                f"Set GITHUB_TOKEN in .env for higher limits.]"
            )
        return f"[GitHub search error: {e.code} {e.reason}]"
    except Exception as e:
        sys.stderr.write(f"[MCP ERROR] {e}\n")
        sys.stderr.flush()
        return f"[GitHub search error: {e}]"


if __name__ == "__main__":
    mcp.run(transport="stdio")
