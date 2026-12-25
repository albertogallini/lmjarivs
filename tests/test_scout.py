"""
Unit tests for cli.scout (Mark1-Gatherer) — the reconnaissance subagent
that decides whether a task needs external research (web/GitHub) before
anyone designs or writes code, and gathers it if so.

Run with: python -m pytest tests/test_scout.py -v
"""
import asyncio
import json
import sys

sys.path.insert(0, ".")

from pathlib import Path

from cli import scout


class TestGather:
    def test_no_search_needed_returns_text_directly(self, monkeypatch, tmp_path):
        async def fake_stream_llm(payload, printer=None):
            assert payload["messages"][-1]["content"] == "TASK: rename a variable"
            return "No external research needed -- this is self-contained.", None, None

        monkeypatch.setattr(scout.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(scout.gather("rename a variable", None, model="m", root=tmp_path))
        assert "No external research needed" in result

    def test_feedback_included_in_user_message(self, monkeypatch, tmp_path):
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["user_msg"] = payload["messages"][-1]["content"]
            return "ok", None, None

        monkeypatch.setattr(scout.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(scout.gather("fix it", "earlier pass missed the real cause",
                                  model="m", root=tmp_path))
        assert "earlier pass missed the real cause" in seen["user_msg"]

    def test_performs_a_search_then_summarizes(self, monkeypatch, tmp_path):
        calls = []

        async def fake_stream_llm(payload, printer=None):
            calls.append(payload)
            if len(calls) == 1:
                return None, [{
                    "id": "s1", "type": "function",
                    "function": {"name": "search_web", "arguments": json.dumps({"query": "q"})},
                }], None
            # second call must have the tool result in context
            tool_msgs = [m for m in payload["messages"] if m.get("role") == "tool"]
            assert tool_msgs and tool_msgs[-1]["content"] == "[search result]"
            return "Found prior art for this.", None, None

        monkeypatch.setattr(scout.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(scout.cli_tools, "dispatch", lambda name, args, root: "[search result]")

        result = asyncio.run(scout.gather("add a rate limiter", None, model="m", root=tmp_path))
        assert result == "Found prior art for this."
        assert len(calls) == 2

    def test_search_budget_capped_then_forced_to_summarize(self, monkeypatch, tmp_path):
        calls = []

        async def fake_stream_llm(payload, printer=None):
            calls.append(payload)
            if len(calls) <= scout._MAX_SEARCH_CALLS:
                return None, [{
                    "id": f"s{len(calls)}", "type": "function",
                    "function": {"name": "search_web", "arguments": json.dumps({"query": "q"})},
                }], None
            return "Enough was gathered.", None, None

        monkeypatch.setattr(scout.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(scout.cli_tools, "dispatch", lambda name, args, root: "[r]")

        result = asyncio.run(scout.gather("task", None, model="m", root=tmp_path))
        assert result == "Enough was gathered."
        # _MAX_SEARCH_CALLS tool-call rounds + 1 final round, no extra forced follow-up needed
        assert len(calls) == scout._MAX_SEARCH_CALLS + 1

    def test_blank_response_forces_a_followup_then_falls_back(self, monkeypatch, tmp_path):
        calls = []

        async def fake_stream_llm(payload, printer=None):
            calls.append(payload)
            return "", None, None

        monkeypatch.setattr(scout.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(scout.gather("task", None, model="m", root=tmp_path))
        assert result == "No external research needed -- this is self-contained."
        assert len(calls) == 2  # original attempt + one forced "stop looking things up" follow-up

    def test_degrades_gracefully_if_llm_call_fails(self, monkeypatch, tmp_path):
        async def fake_stream_llm(payload, printer=None):
            raise RuntimeError("LM Studio unreachable")

        monkeypatch.setattr(scout.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(scout.gather("task", None, model="m", root=tmp_path))
        assert "itself failed to run" in result
        assert "no external findings" in result

    def test_updates_the_live_context_counter_before_each_call(self, monkeypatch, tmp_path):
        """
        Regression: diagnosed live -- the footer's "ctx X/Y tok" counter is
        only ever updated from cli.agent.run() (BleedingEdge-Coder's own
        loop). Mark1-Gatherer (like every other role) calls _stream_llm
        directly and never reported its own context usage, so a user
        watching the footer during Gatherer/Spec/Architect/Tester/Rescue-
        User's turns saw it frozen at 0 the whole time, looking broken.
        """
        ctx_calls = []
        monkeypatch.setattr(scout, "run_stats_update_ctx", lambda n: ctx_calls.append(n))

        async def fake_stream_llm(payload, printer=None):
            return "No external research needed -- this is self-contained.", None, None

        monkeypatch.setattr(scout.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(scout.gather("rename a variable", None, model="m", root=tmp_path))
        assert ctx_calls and ctx_calls[0] > 0


class TestSkillsWiring:
    def test_read_skill_tool_is_available(self):
        names = {t["function"]["name"] for t in scout._GATHERER_TOOLS}
        assert "read_skill" in names

    def test_discovery_block_for_squad_scout_is_injected_into_system_message(
        self, monkeypatch, tmp_path
    ):
        from cli import skills

        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()
        (skills_dir / "a.md").write_text(
            "---\nname: a-skill\ndescription: Does A\ntriggers: alpha\n"
            "applies_to: squad:scout\n---\n\nBody.\n"
        )
        monkeypatch.setattr(skills, "SKILLS_ROOT", skills_dir)

        captured = {}

        async def fake_stream_llm(payload, printer=None):
            captured["system"] = payload["messages"][0]["content"]
            return "No external research needed -- this is self-contained.", None, None

        monkeypatch.setattr(scout.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(scout.gather("task", None, model="m", root=tmp_path))
        assert "a-skill" in captured["system"]

    def test_no_skills_present_still_produces_the_plain_system_prompt(self, monkeypatch, tmp_path):
        from cli import skills

        monkeypatch.setattr(skills, "SKILLS_ROOT", tmp_path / "empty-skills")

        captured = {}

        async def fake_stream_llm(payload, printer=None):
            captured["system"] = payload["messages"][0]["content"]
            return "No external research needed -- this is self-contained.", None, None

        monkeypatch.setattr(scout.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(scout.gather("task", None, model="m", root=tmp_path))
        assert captured["system"] == scout._SYSTEM


class TestSystemPromptClarifiesNoLocalFileAccess:
    """
    Regression: diagnosed live, two iterations deep.
      1. With NO file tools at all, a task mentioning a local file sent
         Mark1-Gatherer into a long, confused reasoning spiral ("I cannot
         access main.py... please provide its content"), treating its own
         tool limitation as a blocker instead of answering its actual
         question (is EXTERNAL research needed?).
      2. A first fix just told it not to COMPLAIN about lacking file
         tools -- diagnosed live again: it still burned a huge amount of
         verbose reasoning re-deriving "I cannot access local files" even
         though the prompt said not to mention it, because the
         underlying limitation was still real. The actual fix is to
         remove the limitation: give it the SAME read-only read_file/
         list_files/search_codebase tools Mark2-Architect/FRIDAY-Spec
         already have, so there is nothing to be confused about -- it
         can glance at a mentioned file for free, or simply not bother.
    """

    def test_tool_list_includes_read_only_file_tools_alongside_search(self):
        names = {t["function"]["name"] for t in scout._GATHERER_TOOLS}
        assert {"search_web", "search_github", "read_file", "list_files", "search_codebase"} <= names
        # Still never edit/shell/view_image -- read-only grounding only.
        assert not names & {"edit_file", "write_file", "run_command", "view_image"}

    def test_system_prompt_tells_it_to_use_the_tools_not_complain(self):
        assert "read_file/list_files/search_codebase" in scout._SYSTEM
        assert 'never say you "cannot access"' in scout._SYSTEM.lower()
