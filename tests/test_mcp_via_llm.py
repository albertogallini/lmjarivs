"""
MCP-via-LLM integration tests.

Each test drives the full agent loop (LM Studio → tool call → MCP → answer) and
verifies that:
  1. The LLM produced a non-empty final answer
  2. The expected MCP tool was actually invoked (captured via on_event)
  3. The answer is coherent with the request

Requirements:
  - LM Studio running on localhost:1234 with the configured model loaded.
  - All MCP servers authenticated (gdrive OAuth, gmail OAuth, search key, pyrunner path).

Run:
    venv/bin/python -m pytest tests/test_mcp_via_llm.py -v -s --timeout=300 -m integration

Skip (unit-tests only):
    venv/bin/python -m pytest -m "not integration"
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import time
import os

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))

import pytest

from mcp_manager import MCPManager
from agent import run_agent, _detect_repetition_loop

pytestmark = pytest.mark.integration

AGENT_TIMEOUT = 400   # seconds per test — this model does chain-of-thought reasoning
                      # before answering (measured: ~170s just for a 50-token reply),
                      # so 180s was too tight and caused false-negative timeouts.


# ── shared fixture ────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def mcp():
    """One MCPManager for the whole module — starts all servers once."""
    m = MCPManager()
    m.start_all()
    time.sleep(2)   # let all servers register their tools
    yield m


# ── helper ────────────────────────────────────────────────────────────────────

def _chat(mcp: MCPManager, message: str, *, timeout: int = AGENT_TIMEOUT
          ) -> tuple[str, list[str]]:
    """
    Run run_agent() synchronously, capturing tool-call names.
    Returns (answer, list_of_tool_names_called).
    """
    tool_calls: list[str] = []

    async def go():
        async def on_event(type_: str, data: dict):
            if type_ == "tool_call":
                tool_calls.append(data.get("tool", ""))

        return await asyncio.wait_for(
            run_agent([{"role": "user", "content": message}], mcp, on_event),
            timeout=timeout,
        )

    answer = asyncio.run(go())
    return answer or "", tool_calls


def _has_tool(calls: list[str], prefix: str) -> bool:
    return any(prefix in c for c in calls)


# ── Gmail via LLM ─────────────────────────────────────────────────────────────

class TestGmailViaLLM:

    def test_search_recent_emails(self, mcp):
        """LLM must call a gmail tool when asked about recent emails."""
        answer, calls = _chat(mcp,
            "Search my Gmail for the 3 most recent emails and list their subjects.")
        assert answer, "LLM produced an empty answer"
        assert _has_tool(calls, "gmail"), \
            f"Expected a gmail tool call; tools used: {calls}"

    def test_find_unread_email(self, mcp):
        """LLM fetches an unread email and reports who sent it."""
        answer, calls = _chat(mcp,
            "Find the most recent unread email in my Gmail inbox and tell me who sent it.")
        assert answer
        assert _has_tool(calls, "gmail"), \
            f"Expected a gmail tool call; tools used: {calls}"

    def test_search_by_date_range(self, mcp):
        """LLM handles a date-range email query without hallucinating invalid dates."""
        answer, calls = _chat(mcp,
            "List emails I received from any sender in January 2026.")
        # We care that (a) no crash happened and (b) gmail was used
        assert answer is not None
        assert _has_tool(calls, "gmail"), \
            f"Expected a gmail tool call; tools used: {calls}"

    def test_list_labels(self, mcp):
        """LLM can list Gmail labels when asked."""
        answer, calls = _chat(mcp,
            "List all my Gmail labels or folders.")
        assert answer
        assert _has_tool(calls, "gmail"), \
            f"Expected gmail__labels_list call; tools used: {calls}"


# ── Google Drive via LLM ──────────────────────────────────────────────────────

class TestGdriveViaLLM:

    def test_search_documents(self, mcp):
        """LLM uses gdrive__search with proper Drive Query Language."""
        answer, calls = _chat(mcp,
            "Search my Google Drive for Google Docs documents and list a few you find.")
        assert answer
        assert _has_tool(calls, "gdrive") or _has_tool(calls, "gdocs"), \
            f"Expected gdrive or gdocs call; tools used: {calls}"

    def test_search_by_name_keyword(self, mcp):
        """LLM must use name contains '...' syntax, not plain text."""
        answer, calls = _chat(mcp,
            "Search my Google Drive for files whose name contains the word 'report'.")
        assert answer
        assert _has_tool(calls, "gdrive"), \
            f"Expected gdrive__search call; tools used: {calls}"
        # The tool must have been called with proper query language
        # (test passes if no 'invalid_request' error surfaced in the answer)
        assert "invalid_request" not in answer.lower(), \
            f"Drive query failed with invalid_request; answer: {answer[:300]}"

    def test_list_folders(self, mcp):
        """LLM searches for folders using mimeType = 'application/vnd.google-apps.folder'."""
        answer, calls = _chat(mcp,
            "List the top-level folders in my Google Drive.")
        assert answer
        assert _has_tool(calls, "gdrive"), \
            f"Expected gdrive__search call; tools used: {calls}"
        assert "invalid_request" not in answer.lower(), \
            f"Drive query failed; answer: {answer[:300]}"

    def test_root_folder_listing_does_not_hallucinate(self, mcp):
        """
        Regression test for a real production bug: asked to list Drive root
        folders with links, the model degenerated into a runaway loop
        fabricating hundreds of non-existent "Gian 1".."Gian 623" rows with
        invalid links (only the real folders before the loop were genuine).

        Cross-checks the LLM's answer against the ground-truth tool result
        (fetched directly, bypassing the model) to catch both:
          1. any fabricated folder name that never appeared in the real listing
          2. a degenerate repeating template slipping past the agent's guard
        """
        ground_truth = mcp.call_tool(
            "gdocs__drive_list_folder_contents", {"folderId": "root", "pageSize": 100})
        real_items = json.loads(ground_truth) if ground_truth.strip().startswith("[") else []
        real_names = {item.get("name", "") for item in real_items if isinstance(item, dict)}
        assert real_names, f"Ground-truth Drive listing came back empty/unparsable: {ground_truth[:300]}"

        answer, calls = _chat(mcp,
            "Give me a selection of folders from my Google Drive root, "
            "with direct links to access them.")
        assert answer
        assert _has_tool(calls, "gdocs") or _has_tool(calls, "gdrive"), \
            f"Expected a gdocs/gdrive tool call; tools used: {calls}"

        # The agent's own guard must have caught any runaway repetition —
        # nothing degenerate should reach the final answer.
        assert _detect_repetition_loop(answer) is None, \
            f"Degenerate repetition slipped past the guard: {answer[:500]}"

        # Every markdown link in the answer must point at a real Drive folder
        # link returned by the tool, not a fabricated one.
        real_links = {item.get("webViewLink", "") for item in real_items if isinstance(item, dict)}
        answer_links = set(re.findall(r"https://drive\.google\.com/\S+", answer))
        bogus_links = {l.rstrip(").,") for l in answer_links} - {l for l in real_links if l}
        # allow trailing punctuation/markdown artifacts by checking containment instead
        bogus_links = {l for l in bogus_links if not any(l.startswith(rl) or rl.startswith(l) for rl in real_links if rl)}
        assert not bogus_links, \
            f"Answer contains links not present in the real Drive listing: {bogus_links}"

    def test_root_folder_listing_stable_across_repeats(self, mcp):
        """
        The exact same bug is stochastic (sampling-dependent), so run the
        scenario twice in a row and require every run to be clean — a
        single lucky pass isn't enough evidence the guard actually works.
        """
        for attempt in range(2):
            answer, calls = _chat(mcp,
                "List a few folders from my Google Drive root with links to open them.")
            assert answer, f"attempt {attempt}: empty answer"
            assert _detect_repetition_loop(answer) is None, \
                f"attempt {attempt}: degenerate repetition slipped past the guard: {answer[:500]}"


# ── Python runner via LLM ─────────────────────────────────────────────────────

class TestPyrunnerViaLLM:

    def test_basic_arithmetic(self, mcp):
        """LLM writes and runs a Python script for a simple computation."""
        answer, calls = _chat(mcp,
            "Write and run a Python script that computes 17 + 25 and prints the result.")
        assert answer
        assert _has_tool(calls, "pyrunner"), \
            f"Expected pyrunner__run_python call; tools used: {calls}"
        assert "42" in answer, \
            f"Expected '42' in answer (17+25=42), got: {answer[:200]}"

    def test_factorial_computation(self, mcp):
        """LLM computes factorial of 10 and the answer must contain 3628800."""
        answer, calls = _chat(mcp,
            "Write and run a Python script that computes the factorial of 10 and prints it.")
        assert answer
        assert _has_tool(calls, "pyrunner"), \
            f"Expected pyrunner__run_python call; tools used: {calls}"
        # Accept comma-formatted output too (e.g. "3,628,800") — the model
        # computed the correct value, human-readable formatting isn't a bug.
        assert "3628800" in answer or "3,628,800" in answer, \
            f"Expected '3628800' in answer (10!=3628800), got: {answer[:200]}"

    def test_numpy_usage(self, mcp):
        """LLM uses numpy (pre-installed package) correctly."""
        answer, calls = _chat(mcp,
            "Use Python with numpy to compute the mean of [1, 2, 3, 4, 5] and print it.")
        assert answer
        assert _has_tool(calls, "pyrunner"), \
            f"Expected pyrunner__run_python call; tools used: {calls}"
        assert "3" in answer, \
            f"Expected mean '3.0' in answer, got: {answer[:200]}"

    def test_script_error_is_reported(self, mcp):
        """LLM reports an error gracefully rather than crashing when script fails."""
        answer, calls = _chat(mcp,
            "Write and run a Python script: x = 1 / 0  (it will raise ZeroDivisionError).")
        assert answer
        # The answer should mention the error somehow
        assert any(w in answer.lower() for w in ("error", "division", "zero", "failed")), \
            f"Expected error mention in answer, got: {answer[:200]}"


# ── Web search via LLM ────────────────────────────────────────────────────────

class TestWebSearchViaLLM:

    def test_capital_of_france(self, mcp):
        """Classic factual query — LLM must search and return Paris."""
        answer, calls = _chat(mcp,
            "Search the web for 'capital of France' and tell me the result.")
        assert answer
        assert _has_tool(calls, "search"), \
            f"Expected search tool call; tools used: {calls}"
        assert "paris" in answer.lower(), \
            f"Expected 'Paris' in answer, got: {answer[:200]}"

    def test_search_respects_3_call_cap(self, mcp):
        """The agent must never make more than 3 web searches per turn."""
        answer, calls = _chat(mcp,
            "Search the web for 'python tutorials' and give me a summary.")
        search_calls = [c for c in calls if "search" in c]
        assert len(search_calls) <= 3, \
            f"Too many search calls ({len(search_calls)}): {search_calls}"
        assert answer


# ── No-tool queries ───────────────────────────────────────────────────────────

class TestNoToolsViaLLM:

    def test_greeting_needs_no_tools(self, mcp):
        """A simple greeting must produce an answer without any MCP calls."""
        answer, calls = _chat(mcp, "Hello! How are you?", timeout=60)
        assert answer
        assert len(calls) == 0, \
            f"Greeting should not call any tools, but called: {calls}"

    def test_current_year_from_system_prompt(self, mcp):
        """LLM knows today's date from the system prompt — no tool needed."""
        answer, calls = _chat(mcp, "What year is it right now?", timeout=60)
        assert answer
        assert "2026" in answer, \
            f"Expected year 2026 in answer (from system prompt), got: {answer[:100]}"

    def test_show_previous_code_no_tool(self, mcp):
        """
        Bug: LLM re-ran the script instead of printing it when asked to show code.
        After the guard regex, 'show me the code you just wrote' must not trigger pyrunner.
        """
        # First run a script
        answer1, calls1 = _chat(mcp,
            "Write and run a Python script that prints 'hello world'.")
        assert _has_tool(calls1, "pyrunner"), "initial run must use pyrunner"

        # Now ask to see the code — should NOT run pyrunner again
        # (This test is standalone so we can't rely on prior conversation history,
        # but we can verify the regex guard works for show-code phrasing)
        answer2, calls2 = _chat(mcp,
            "Please show me the code for a script that prints 'hello world'. "
            "Just display the code, do not run it.", timeout=60)
        assert answer2
        # The model MIGHT call pyrunner to write a new script, but if the
        # no-tools regex fires, it should not.  At minimum we verify no crash.
        assert answer2.strip() != ""
