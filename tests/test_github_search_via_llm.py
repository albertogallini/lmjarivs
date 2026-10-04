"""
GitHub-search (search_github) live-LLM integration tests for the CLI coding agent.

Each test drives cli.agent.run() against a real LM Studio model and verifies:
  1. The LLM produced a non-empty final answer
  2. search_github was actually invoked (captured from the mutated conversation)

LM Studio must be running on localhost:1234 with deepseek-r1-distill-qwen-14b
available (JIT-loadable). Run:
    venv/bin/python -m pytest tests/test_github_search_via_llm.py -v -s --timeout=400 -m integration

Skip (unit-tests only):
    venv/bin/python -m pytest -m "not integration"
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, ".")

from cli.agent import run as agent_run

pytestmark = pytest.mark.integration

MODEL   = "deepseek-r1-distill-qwen-14b"
ROUNDS  = 4      # only need to confirm the tool gets called, not a full follow-through
TOKENS  = 2048
BUDGET  = 16000
TIMEOUT = 400    # reasoning model — chain-of-thought eats time before the first token
                 # (matches AGENT_TIMEOUT in tests/test_mcp_via_llm.py, established there
                 # after 180s caused false-negative timeouts on this same model class)


def _tool_calls(conv: list[dict]) -> list[str]:
    names = []
    for msg in conv:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                names.append(tc["function"]["name"])
    return names


def _ask(task: str, root: Path, *, retries: int = 5, retry_base: float = 15.0
          ) -> tuple[str, list[str]]:
    """
    Run the CLI agent on a question-shaped (no target file) task, with
    exponential-backoff retry on transient LM Studio 500s — same pattern as
    tests/test_llm_coding_challenges.py's _run().
    Returns (answer, tool_names_called).
    """
    last_err: Exception | None = None
    for attempt in range(retries):
        if attempt:
            time.sleep(retry_base * (2 ** (attempt - 1)))   # 15, 30, 60, 120 s
        conv: list[dict] = []
        try:
            answer = asyncio.run(asyncio.wait_for(
                agent_run(task, "", root, "Python", conv,
                          model=MODEL, max_tokens=TOKENS,
                          max_rounds=ROUNDS, context_budget=BUDGET),
                timeout=TIMEOUT,
            ))
            return answer or "", _tool_calls(conv)
        except Exception as e:
            last_err = e
            if "500" in str(e):
                continue   # LM Studio transient overload — retry
            raise
    raise RuntimeError(f"agent_run failed after {retries} attempts") from last_err


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path


class TestGitHubSearchViaLLM:

    def test_sieve_of_eratosthenes_repo(self, root):
        answer, calls = _ask(
            "Search GitHub for an existing Python implementation of the Sieve of "
            "Eratosthenes and tell me what repository you found.", root)
        assert answer
        assert "search_github" in calls, f"Expected search_github call; tools used: {calls}"

    def test_json_schema_validator_library(self, root):
        answer, calls = _ask(
            "Find a popular GitHub repository for a Python JSON schema validator "
            "library and tell me its name.", root)
        assert answer
        assert "search_github" in calls, f"Expected search_github call; tools used: {calls}"

    def test_lru_cache_code_example(self, root):
        answer, calls = _ask(
            "Search GitHub for code examples of an LRU cache implementation in "
            "Python and summarize what you find.", root)
        assert answer
        assert "search_github" in calls, f"Expected search_github call; tools used: {calls}"

    def test_simple_http_server_project(self, root):
        answer, calls = _ask(
            "Find an existing open-source GitHub project that implements a simple "
            "HTTP server in Python.", root)
        assert answer
        assert "search_github" in calls, f"Expected search_github call; tools used: {calls}"

    def test_astar_pathfinding_repo(self, root):
        answer, calls = _ask(
            "Search GitHub for a repository that implements the A* pathfinding "
            "algorithm in Python and tell me what you found.", root)
        assert answer
        assert "search_github" in calls, f"Expected search_github call; tools used: {calls}"

    def test_merge_sorted_linked_lists_code(self, root):
        answer, calls = _ask(
            "Look on GitHub for existing code that merges two sorted linked lists "
            "in Python and tell me what you found.", root)
        assert answer
        assert "search_github" in calls, f"Expected search_github call; tools used: {calls}"

    def test_rate_limiter_repo(self, root):
        answer, calls = _ask(
            "Find a GitHub repository implementing a basic rate limiter in Python.", root)
        assert answer
        assert "search_github" in calls, f"Expected search_github call; tools used: {calls}"

    def test_csv_parsing_library(self, root):
        answer, calls = _ask(
            "Search GitHub for a popular library for parsing CSV files in Python.", root)
        assert answer
        assert "search_github" in calls, f"Expected search_github call; tools used: {calls}"

    def test_binary_search_code_example(self, root):
        answer, calls = _ask(
            "Find GitHub code examples for implementing binary search in Python.", root)
        assert answer
        assert "search_github" in calls, f"Expected search_github call; tools used: {calls}"

    def test_markdown_to_html_converter_repo(self, root):
        answer, calls = _ask(
            "Search GitHub for a repository implementing a simple Markdown-to-HTML "
            "converter in Python.", root)
        assert answer
        assert "search_github" in calls, f"Expected search_github call; tools used: {calls}"
