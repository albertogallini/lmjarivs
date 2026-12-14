"""
Unit tests for cli.spec (FRIDAY-Spec) — the Definition-of-Done subagent
that turns the task and Mark1-Gatherer's findings into a short, falsifiable
checklist before Mark2-Architect designs anything or BleedingEdge-Coder
writes a line of code.

Run with: python -m pytest tests/test_spec.py -v
"""
import asyncio
import json
import sys

sys.path.insert(0, ".")

from pathlib import Path

from cli import scout, spec


class TestDefine:
    def test_checklist_produced_directly_without_lookups(self, monkeypatch, tmp_path):
        async def fake_stream_llm(payload, printer=None):
            return "- must do X\n- Out of scope: Y", None, None

        monkeypatch.setattr(spec.coding_agent, "_stream_llm", fake_stream_llm)

        checklist = asyncio.run(spec.define(
            "add a rate limiter", "no external research needed", "CODEBASE OVERVIEW",
            tmp_path, model="m"))
        assert checklist == "- must do X\n- Out of scope: Y"

    def test_user_message_names_gatherer_by_its_real_codename(self, monkeypatch, tmp_path):
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["user_msg"] = payload["messages"][-1]["content"]
            return "- a checklist item", None, None

        monkeypatch.setattr(spec.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(spec.define("task", "some findings", "ctx", tmp_path, model="m"))
        assert f"{scout.CODENAME}'S FINDINGS" in seen["user_msg"]
        assert "some findings" in seen["user_msg"]

    def test_looks_up_the_real_codebase_before_finalizing(self, monkeypatch, tmp_path):
        calls = []

        async def fake_stream_llm(payload, printer=None):
            calls.append(payload)
            if len(calls) == 1:
                return None, [{
                    "id": "r1", "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "foo.py"})},
                }], None
            tool_msgs = [m for m in payload["messages"] if m.get("role") == "tool"]
            assert tool_msgs and tool_msgs[-1]["content"] == "def bar(): ..."
            return "- foo.py's bar() must still work\n- Out of scope: new endpoints", None, None

        monkeypatch.setattr(spec.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(spec.cli_tools, "dispatch", lambda name, args, root: "def bar(): ...")

        checklist = asyncio.run(spec.define("task", "findings", "ctx", tmp_path, model="m"))
        assert "Out of scope" in checklist
        assert len(calls) == 2

    def test_lookup_budget_capped_then_forced_to_finalize(self, monkeypatch, tmp_path):
        calls = []

        async def fake_stream_llm(payload, printer=None):
            calls.append(payload)
            if len(calls) <= spec._MAX_LOOKUP_CALLS:
                return None, [{
                    "id": f"r{len(calls)}", "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "f.py"})},
                }], None
            return "- final checklist item\n- Out of scope: everything else", None, None

        monkeypatch.setattr(spec.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(spec.cli_tools, "dispatch", lambda name, args, root: "[contents]")

        checklist = asyncio.run(spec.define("task", "findings", "ctx", tmp_path, model="m"))
        assert "final checklist item" in checklist
        assert len(calls) == spec._MAX_LOOKUP_CALLS + 1

    def test_blank_response_forces_a_followup_then_falls_back(self, monkeypatch, tmp_path):
        calls = []

        async def fake_stream_llm(payload, printer=None):
            calls.append(payload)
            return "", None, None

        monkeypatch.setattr(spec.coding_agent, "_stream_llm", fake_stream_llm)

        checklist = asyncio.run(spec.define("task", "findings", "ctx", tmp_path, model="m"))
        assert checklist == "(no checklist produced -- judge against the task description alone.)"
        assert len(calls) == 2

    def test_degrades_gracefully_if_llm_call_fails(self, monkeypatch, tmp_path):
        async def fake_stream_llm(payload, printer=None):
            raise RuntimeError("LM Studio unreachable")

        monkeypatch.setattr(spec.coding_agent, "_stream_llm", fake_stream_llm)

        checklist = asyncio.run(spec.define("task", "findings", "ctx", tmp_path, model="m"))
        assert "failed to run" in checklist
        assert "Judge against the task description alone" in checklist

    def test_updates_the_live_context_counter_before_each_call(self, monkeypatch, tmp_path):
        """Regression: see cli.scout's identical test -- the footer's
        "ctx X/Y tok" counter never moved during FRIDAY-Spec's turn either,
        since it only ever got updated from cli.agent.run()."""
        ctx_calls = []
        monkeypatch.setattr(spec, "run_stats_update_ctx", lambda n: ctx_calls.append(n))

        async def fake_stream_llm(payload, printer=None):
            return "checklist text", None, None

        monkeypatch.setattr(spec.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(spec.define("task", "findings", "ctx", tmp_path, model="m"))
        assert ctx_calls and ctx_calls[0] > 0
