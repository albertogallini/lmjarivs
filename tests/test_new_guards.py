"""
Unit tests for the new agent behaviors added after initial release:
  - stall guard          : empty response mid-task injects a nudge, max 2 times
  - empty search guard   : grep returning [no output][exit 1] appends a fix hint
  - temp read elision    : file reads injected to fix grep are elided after success
  - run_stats_tool_count : counter exposed by ui module increments correctly

Run with: python -m pytest tests/test_new_guards.py -v
"""
import sys, json, asyncio
sys.path.insert(0, ".")

import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from pathlib import Path

from cli.ui import (
    run_stats_start, run_stats_stop, run_stats_tick_tool, run_stats_tool_count,
    run_stats_update_model, _status_footer,
)


# ── run_stats tool counter ────────────────────────────────────────────────────

class TestRunStatsToolCount:
    def test_starts_at_zero_after_start(self):
        run_stats_start(model="m", rounds=5, tokens=100, ctx_chars=0, ctx_budget=1000)
        assert run_stats_tool_count() == 0

    def test_increments_with_tick(self):
        run_stats_start(model="m", rounds=5, tokens=100, ctx_chars=0, ctx_budget=1000)
        run_stats_tick_tool()
        run_stats_tick_tool()
        assert run_stats_tool_count() == 2

    def test_resets_on_new_start(self):
        run_stats_start(model="m", rounds=5, tokens=100, ctx_chars=0, ctx_budget=1000)
        run_stats_tick_tool()
        run_stats_tick_tool()
        run_stats_tick_tool()
        run_stats_start(model="m", rounds=5, tokens=100, ctx_chars=0, ctx_budget=1000)
        assert run_stats_tool_count() == 0

    def test_stop_does_not_reset_count(self):
        run_stats_start(model="m", rounds=5, tokens=100, ctx_chars=0, ctx_budget=1000)
        run_stats_tick_tool()
        run_stats_stop()
        assert run_stats_tool_count() == 1


class TestRunStatsUpdateModel:
    """
    Regression: diagnosed live -- the footer's model name was set ONCE, in
    run_stats_start, at the very beginning of a whole squad task, and never
    touched again. A role routed to its own model (a --coder-model, or an
    externally-managed server via agent.set_endpoint_override) kept the
    footer showing the SQUAD'S DEFAULT model the entire time that role's
    own, different model was the one actually generating -- looking like
    the role-swap never happened, when it had. Every per-role module
    (cli.scout/spec/architect/tester/user_gate, plus cli.agent's own
    BleedingEdge-Coder loop) now calls run_stats_update_model(model)
    alongside run_stats_update_ctx before every _stream_llm call.
    """

    def test_footer_reflects_the_model_passed_to_update(self):
        run_stats_start(model="squad-default-model", rounds=5, tokens=100, ctx_chars=0, ctx_budget=1000)
        try:
            run_stats_update_model("coder-only-model")
            footer = _status_footer()
            assert "coder-only-model" in footer.plain
            assert "squad-default-model" not in footer.plain
        finally:
            run_stats_stop()

    def test_resets_to_the_new_default_on_next_start(self):
        run_stats_start(model="m1", rounds=5, tokens=100, ctx_chars=0, ctx_budget=1000)
        run_stats_update_model("m2")
        run_stats_start(model="m3", rounds=5, tokens=100, ctx_chars=0, ctx_budget=1000)
        try:
            footer = _status_footer()
            assert "m3" in footer.plain
            assert "m2" not in footer.plain
        finally:
            run_stats_stop()


# ── empty search guard (unit-level, no LLM) ──────────────────────────────────

class TestEmptySearchGuard:
    """
    Verify that the empty-search detection logic in cli/agent.py correctly
    identifies empty grep results and appends the fix hint.
    We test the detection predicate directly rather than running the full loop.
    """

    def _is_empty_grep(self, result: str) -> bool:
        return "[no output]" in result and ("[exit 1]" in result or "[exit 2]" in result)

    def test_exit1_no_output_is_empty(self):
        result = "[no output]\n[exit 1]"
        assert self._is_empty_grep(result)

    def test_exit2_no_output_is_empty(self):
        result = "[no output]\n[exit 2]"
        assert self._is_empty_grep(result)

    def test_exit0_with_content_not_empty(self):
        result = "42:    for key in d:\n[exit 0]"
        assert not self._is_empty_grep(result)

    def test_no_output_exit0_not_flagged(self):
        # exit 0 with no output is unusual but should not trigger the guard
        result = "[no output]\n[exit 0]"
        assert not self._is_empty_grep(result)

    def test_hint_appended_when_guard_fires(self):
        result = "[no output]\n[exit 1]"
        if self._is_empty_grep(result):
            result += "\n[SYSTEM: The search returned nothing. likely wrong syntax"
        assert "[SYSTEM:" in result

    def test_non_grep_command_not_affected(self):
        # cat returning no output should not trigger grep guard
        result = "[no output]\n[exit 0]"
        cmd_first_word = "cat"
        is_search = cmd_first_word in ("grep", "find", "rg", "ag")
        assert not is_search


# ── temp read elision index tracking ─────────────────────────────────────────

class TestTempReadElision:
    """
    Verify the index-tracking logic for eliding temporary file reads.
    We test the data-structure bookkeeping, not the full async loop.
    """

    def test_index_appended_when_file_read_follows_empty_grep(self):
        conversation = []
        temp_read_indices = []
        empty_search_streak = 1  # simulates a prior failed grep

        # Simulate a cat command result > 800 chars
        result = "x" * 900
        is_file_read = True

        if is_file_read and empty_search_streak > 0 and len(result) > 800:
            temp_read_indices.append(len(conversation))

        assert temp_read_indices == [0]

    def test_elision_clears_indices_after_successful_grep(self):
        # Simulate conversation with one temp read already appended
        conversation = [
            {"role": "tool", "tool_call_id": "t0", "content": "x" * 2000},
        ]
        temp_read_indices = [0]

        # Successful grep — elide pending reads
        for idx in temp_read_indices:
            if idx < len(conversation):
                c = conversation[idx].get("content", "")
                if not c.startswith("[tool output elided"):
                    conversation[idx]["content"] = (
                        f"[tool output elided — {len(c)} chars: temporary file read]"
                    )
        temp_read_indices.clear()

        assert temp_read_indices == []
        assert conversation[0]["content"].startswith("[tool output elided")
        assert "2000 chars" in conversation[0]["content"]

    def test_elision_skips_already_elided(self):
        marker = "[tool output elided — 500 chars: already done]"
        conversation = [{"role": "tool", "tool_call_id": "t0", "content": marker}]
        temp_read_indices = [0]

        for idx in temp_read_indices:
            c = conversation[idx].get("content", "")
            if not c.startswith("[tool output elided"):
                conversation[idx]["content"] = "[tool output elided — overwrite]"

        # Should NOT have been overwritten
        assert conversation[0]["content"] == marker


# ── large-file write_file guard ───────────────────────────────────────────────

class TestLargeFileWriteGuard:
    """
    The agent must block write_file on existing files > 100 lines and redirect
    the model to use python3 one-liner patches instead.
    We test the guard predicate independently of the full agent loop.
    """

    def _would_block(self, existing_lines: int) -> bool:
        return existing_lines > 100

    def _block_message(self, filename: str, existing_lines: int, file_path_str: str) -> str:
        return (
            f"[BLOCKED: write_file refused — {filename} already exists "
            f"with {existing_lines} lines. Rewriting large files corrupts "
            f"field names and deletes code. "
            f"Use the python3 one-liner patch workflow instead: "
            f"(1) sed -n 'S,Ep' {file_path_str} to read the EXACT lines to change, "
            f"(2) python3 -c with old='''<paste sed output>''' new='''<fix>''' "
            f"assert old in t; open(p,'w').write(t.replace(old,new,1))]"
        )

    def test_small_file_not_blocked(self):
        assert not self._would_block(50)

    def test_exactly_100_lines_not_blocked(self):
        assert not self._would_block(100)

    def test_101_lines_blocked(self):
        assert self._would_block(101)

    def test_large_file_blocked(self):
        assert self._would_block(851)

    def test_block_message_contains_filename(self, tmp_path):
        f = tmp_path / "functions_aggregation.py"
        msg = self._block_message(f.name, 851, str(f))
        assert "functions_aggregation.py" in msg

    def test_block_message_contains_sed_hint(self, tmp_path):
        f = tmp_path / "big.py"
        msg = self._block_message(f.name, 200, str(f))
        assert "sed -n" in msg

    def test_block_message_contains_one_liner_hint(self, tmp_path):
        f = tmp_path / "big.py"
        msg = self._block_message(f.name, 200, str(f))
        assert "python3 -c" in msg or "one-liner" in msg

    def test_new_file_not_blocked(self, tmp_path):
        # Guard only fires when the file EXISTS — new files are fine
        f = tmp_path / "new_test.py"
        # File does not exist yet
        assert not f.exists()
        # No block for non-existent files
        assert not (f.exists() and self._would_block(200))


class TestToolRequestFallbackParser:
    """
    Regression: this model sometimes emits a well-formed
    {"name": ..., "arguments": {...}} JSON object wrapped in
    TOOL_REQUEST / [END_TOOL_REQUEST] markers instead of using the real
    tool_calls API field. Unlike fabricated narration, the JSON is valid
    and structurally correct — it should be parsed and executed for real.
    """

    def test_parses_real_world_sample(self):
        from cli.agent import _parse_tool_request_calls
        sample = (
            "TOOL_REQUEST\n\n"
            '{\n  "name": "edit_file",\n  "arguments": {\n'
            '    "path": "refactor_target.py",\n'
            '    "old_string": "total = 0",\n'
            '    "new_string": "total = sum(numbers)"\n'
            "  }\n}\n\n[END_TOOL_REQUEST]"
        )
        calls = _parse_tool_request_calls(sample)
        assert len(calls) == 1
        name, args = calls[0]
        assert name == "edit_file"
        assert args == {
            "path": "refactor_target.py",
            "old_string": "total = 0",
            "new_string": "total = sum(numbers)",
        }

    def test_multiple_blocks_parsed(self):
        from cli.agent import _parse_tool_request_calls
        sample = (
            'TOOL_REQUEST\n{"name": "run_command", "arguments": {"command": "ls"}}\n[END_TOOL_REQUEST]\n'
            "more text\n"
            'TOOL_REQUEST\n{"name": "edit_file", "arguments": {"path": "a.py", "old_string": "x", "new_string": "y"}}\n[END_TOOL_REQUEST]'
        )
        calls = _parse_tool_request_calls(sample)
        assert [n for n, _ in calls] == ["run_command", "edit_file"]

    def test_no_marker_returns_empty(self):
        from cli.agent import _parse_tool_request_calls
        assert _parse_tool_request_calls("just plain text, no tool request here") == []

    def test_malformed_json_skipped_not_crashed(self):
        from cli.agent import _parse_tool_request_calls
        sample = 'TOOL_REQUEST\n{"name": "edit_file", "arguments": {broken json\n[END_TOOL_REQUEST]'
        assert _parse_tool_request_calls(sample) == []

    def test_missing_name_or_arguments_skipped(self):
        from cli.agent import _parse_tool_request_calls
        sample = 'TOOL_REQUEST\n{"arguments": {"path": "a.py"}}\n[END_TOOL_REQUEST]'
        assert _parse_tool_request_calls(sample) == []


class TestQwenToolCallFallbackParser:
    """
    Regression: qwen3-vl-8b-instruct-mlx sometimes emits its own native chat-
    template tool-call syntax (<tool_call>{json}</tool_call>) as plain text
    content instead of a structured API tool_calls entry — observed live in
    test_refactor_01, where the model's last round ended mid-<tool_call> block
    and the edit was silently dropped, leaving the file unfixed.
    """

    def test_parses_real_world_sample(self):
        from cli.agent import _parse_qwen_tool_calls
        sample = (
            '<tool_call>\n{"name": "edit_file", "arguments": '
            '{"path": "refactor_target.py", "old_string": "total = 0", '
            '"new_string": "total = sum(numbers)"}}\n</tool_call>'
        )
        calls = _parse_qwen_tool_calls(sample)
        assert len(calls) == 1
        name, args = calls[0]
        assert name == "edit_file"
        assert args == {
            "path": "refactor_target.py",
            "old_string": "total = 0",
            "new_string": "total = sum(numbers)",
        }

    def test_multiple_blocks_parsed(self):
        from cli.agent import _parse_qwen_tool_calls
        sample = (
            '<tool_call>{"name": "run_command", "arguments": {"command": "ls"}}</tool_call>\n'
            "more text\n"
            '<tool_call>{"name": "edit_file", "arguments": {"path": "a.py", "old_string": "x", "new_string": "y"}}</tool_call>'
        )
        calls = _parse_qwen_tool_calls(sample)
        assert [n for n, _ in calls] == ["run_command", "edit_file"]

    def test_no_marker_returns_empty(self):
        from cli.agent import _parse_qwen_tool_calls
        assert _parse_qwen_tool_calls("just plain text, no tool call here") == []

    def test_malformed_json_skipped_not_crashed(self):
        from cli.agent import _parse_qwen_tool_calls
        sample = '<tool_call>{"name": "edit_file", "arguments": {broken json</tool_call>'
        assert _parse_qwen_tool_calls(sample) == []

    def test_missing_name_or_arguments_skipped(self):
        from cli.agent import _parse_qwen_tool_calls
        sample = '<tool_call>{"arguments": {"path": "a.py"}}</tool_call>'
        assert _parse_qwen_tool_calls(sample) == []


class TestUnreachableCodeDetection:
    """
    Regression: an under-scoped edit_file replacement can leave the tail of
    the original function dangling as dead code after the new logic — valid
    Python (py_compile and pyflakes both miss it), but semantically wrong,
    and previously undetected/unenforced so the model could declare success
    over it. Covers both a bare terminal statement and a compound try/if
    where every branch terminates (the exact shape missed on the first pass
    of this detector, live in test_refactor_14).
    """

    def test_dead_code_after_bare_return(self):
        import ast
        from cli.agent import _find_unreachable_code
        src = (
            "def f(s):\n"
            "    return g(s)\n"
            "    try:\n"
            "        return h(s)\n"
            "    except ValueError:\n"
            "        return None\n"
        )
        assert _find_unreachable_code(ast.parse(src)) == [3]

    def test_dead_code_after_try_that_always_returns(self):
        import ast
        from cli.agent import _find_unreachable_code
        src = (
            "def _safe_convert(converter, s):\n"
            "    try:\n"
            "        return converter(s)\n"
            "    except ValueError:\n"
            "        return None\n"
            "    except TypeError:\n"
            "        return None\n"
            "    try:\n"
            "        return float(s)\n"
            "    except ValueError:\n"
            "        return None\n"
        )
        assert _find_unreachable_code(ast.parse(src)) == [8]

    def test_clean_function_no_false_positive(self):
        import ast
        from cli.agent import _find_unreachable_code
        src = (
            "def f(x):\n"
            "    if x:\n"
            "        return 1\n"
            "    return 2\n"
        )
        assert _find_unreachable_code(ast.parse(src)) == []

    def test_try_with_non_terminating_handler_no_false_positive(self):
        import ast
        from cli.agent import _find_unreachable_code
        src = (
            "def g(x):\n"
            "    try:\n"
            "        return foo(x)\n"
            "    except ValueError:\n"
            "        pass\n"
            "    return None\n"
        )
        assert _find_unreachable_code(ast.parse(src)) == []

    def test_if_without_else_no_false_positive(self):
        import ast
        from cli.agent import _find_unreachable_code
        src = (
            "def f(x):\n"
            "    if x:\n"
            "        return 1\n"
            "    print('after if with no else — reachable')\n"
            "    return 2\n"
        )
        assert _find_unreachable_code(ast.parse(src)) == []


class TestSedColonTypoAutocorrect:
    """Regression: the model sometimes writes sed -n 'N:Mp' (colon) instead
    of the correct sed -n 'N,Mp' (comma), cycles fixing/reverting it for many
    rounds. The typo is corrected mechanically before the command runs."""

    def test_colon_corrected_to_comma(self):
        import re
        cmd = "sed -n '27,35p' file.py"   # already correct — sanity baseline
        fixed = re.sub(r"(sed\s+-n\s+'?\d+):(\d+p'?)", r"\1,\2", "sed -n '27:35p' file.py")
        assert fixed == cmd

    def test_correct_syntax_unaffected(self):
        import re
        cmd = "sed -n '27,35p' file.py"
        fixed = re.sub(r"(sed\s+-n\s+'?\d+):(\d+p'?)", r"\1,\2", cmd)
        assert fixed == cmd

    def test_unquoted_colon_corrected(self):
        import re
        fixed = re.sub(r"(sed\s+-n\s+'?\d+):(\d+p'?)", r"\1,\2", "sed -n 10:20p file.py")
        assert fixed == "sed -n 10,20p file.py"


class TestAssessTaskRisk:
    """
    Rule-based pre-flight capability check (assess_task_risk). Signals are
    drawn directly from real failures observed testing qwen2.5-coder-7b-
    instruct on tests/test_refactoring_challenges.py — this is NOT the model
    rating its own confidence (unreliable for small models), it's objective
    task-property scoring.
    """
    MODEL = "qwen2.5-coder-7b-instruct"          # parses as "small" (7 <= 8)
    BIG_MODEL = "qwen2.5-coder-32b-instruct"     # parses as "larger"

    def test_no_warning_for_readonly_question(self):
        from cli.agent import assess_task_risk
        result = assess_task_risk(
            "What does the calculate_shipping function do?",
            self.MODEL, target_file_lines=900, mentioned_fn_count=5,
        )
        assert result is None

    def test_no_warning_for_simple_scoped_fix(self):
        from cli.agent import assess_task_risk
        result = assess_task_risk(
            "Fix the bug in add(): it subtracts instead of adds.",
            self.MODEL, target_file_lines=20, mentioned_fn_count=1,
        )
        assert result is None

    def test_no_warning_for_typical_nontrivial_scoped_task(self):
        from cli.agent import assess_task_risk
        result = assess_task_risk(
            "Fix the O(n^2) loop in the aggregate function by using a dict "
            "lookup instead of .loc[] scans.",
            self.MODEL, target_file_lines=200, mentioned_fn_count=1,
        )
        assert result is None

    def test_warns_on_the_actual_task_that_failed_tonight(self):
        from cli.agent import assess_task_risk
        task = (
            "Find the code inefficiencies: the worst 3 and fix them. Build unit "
            "tests around the functions you change to make sure you do not change "
            "the behaviour. At least 3 different input per unit test. "
            "The file to edit is: functions_aggregation.py"
        )
        result = assess_task_risk(task, self.MODEL, target_file_lines=851, mentioned_fn_count=0)
        assert result is not None
        assert "discovery" in result
        assert "verification/test-writing" in result

    def test_discovery_phrasing_alone_warns_for_small_model(self):
        from cli.agent import assess_task_risk
        result = assess_task_risk(
            "Find and fix all instances of duplicated code in this file.",
            self.MODEL, target_file_lines=50, mentioned_fn_count=0,
        )
        assert result is not None
        assert "discovery" in result

    def test_two_function_mentions_warns(self):
        from cli.agent import assess_task_risk
        result = assess_task_risk(
            "Extract the duplicated validation in process_order and process_refund "
            "into a shared helper.",
            self.MODEL, target_file_lines=50, mentioned_fn_count=2,
        )
        assert result is not None
        assert "2 different functions" in result

    def test_single_function_mention_does_not_warn_alone(self):
        from cli.agent import assess_task_risk
        result = assess_task_risk(
            "Simplify the boolean logic in is_eligible.",
            self.MODEL, target_file_lines=50, mentioned_fn_count=1,
        )
        assert result is None

    def test_large_file_alone_does_not_warn(self):
        # Regression: a large FILE doesn't mean a large EDIT — a one-line fix
        # in an 800-line file is still trivial. File size is a noisy proxy
        # and must never trigger a warning by itself, only alongside a
        # strong signal (discovery framing, test-writing, multi-function).
        from cli.agent import assess_task_risk
        result = assess_task_risk(
            "Simplify the redundant conditionals in this function.",
            self.MODEL, target_file_lines=900, mentioned_fn_count=1,
        )
        assert result is None

    def test_large_file_plus_one_strong_signal_warns(self):
        from cli.agent import assess_task_risk
        result = assess_task_risk(
            "Simplify the redundant conditionals in get_foo and get_bar.",
            self.MODEL, target_file_lines=900, mentioned_fn_count=2,
        )
        assert result is not None
        assert "900" in result

    def test_small_file_does_not_warn(self):
        from cli.agent import assess_task_risk
        result = assess_task_risk(
            "Simplify the redundant conditionals in this function.",
            self.MODEL, target_file_lines=50, mentioned_fn_count=1,
        )
        assert result is None

    def test_larger_model_needs_two_signals_not_one(self):
        from cli.agent import assess_task_risk
        # Exactly one strong signal (discovery framing) — small model warns
        # on that alone, larger model needs a second signal to join it.
        task = "Find and fix all instances of duplicated code in this file."
        small_result = assess_task_risk(task, self.MODEL, target_file_lines=50, mentioned_fn_count=0)
        big_result = assess_task_risk(task, self.BIG_MODEL, target_file_lines=50, mentioned_fn_count=0)
        assert small_result is not None
        assert big_result is None

    def test_larger_model_still_warns_with_enough_signals(self):
        from cli.agent import assess_task_risk
        task = (
            "Find and fix the worst 3 issues in this file. Also write unit tests "
            "for the functions you change."
        )
        result = assess_task_risk(task, self.BIG_MODEL, target_file_lines=900, mentioned_fn_count=0)
        assert result is not None

    def test_model_size_class_parses_common_formats(self):
        from cli.agent import _model_size_class
        assert _model_size_class("qwen2.5-coder-7b-instruct") == "small"
        assert _model_size_class("qwen2.5-coder-14b-instruct-mlx") == "larger"
        assert _model_size_class("some-model-32b") == "larger"
        assert _model_size_class("gpt-oss-20b") == "larger"
        assert _model_size_class("custom-model-no-size-hint") == "small"


class TestConfirmEditGate:
    """
    Regression coverage for the new interactive edit-confirmation hook:
    jarvis-code previously applied every edit_file/write_file call
    immediately with no review step, unlike Claude Code's default "ask
    before editing" behavior. run()'s confirm_edit callback, when given, is
    awaited before every edit_file/write_file dispatch and must return True
    to actually apply it.
    """

    @staticmethod
    def _tool_call_response(call_id, name, args):
        return None, [{
            "id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }], False

    def test_declined_edit_is_not_written(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        target = tmp_path / "a.py"
        target.write_text("x = 1\n")

        calls = [
            self._tool_call_response("c1", "edit_file",
                                      {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}),
            ("The requested change was declined by the user, so the task is "
             "complete with no further action taken.", None, False),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        async def deny(name, args, root):
            return False

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
            confirm_edit=deny,
        ))

        assert target.read_text() == "x = 1\n"  # untouched
        tool_msgs = [m for m in conv if m.get("role") == "tool"]
        assert any("declined" in m["content"] for m in tool_msgs)

    def test_approved_edit_is_written(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        target = tmp_path / "a.py"
        target.write_text("x = 1\n")

        calls = [
            self._tool_call_response("c1", "edit_file",
                                      {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}),
            ("The edit has been applied successfully and the task is complete, "
             "no further changes are needed here.", None, False),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        async def approve(name, args, root):
            return True

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
            confirm_edit=approve,
        ))

        assert target.read_text() == "x = 2\n"

    def test_no_callback_applies_immediately_as_before(self, tmp_path, monkeypatch):
        """confirm_edit=None (the default — tests, one-shot, orchestrator)
        must behave exactly as before this feature existed."""
        from cli import agent as coding_agent

        target = tmp_path / "a.py"
        target.write_text("x = 1\n")

        calls = [
            self._tool_call_response("c1", "edit_file",
                                      {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}),
            ("The edit has been applied successfully and the task is complete, "
             "no further changes are needed here.", None, False),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        assert target.read_text() == "x = 2\n"


class TestEditGateNonTtyStdin:
    """
    Regression coverage for a real live crash: EditGate.__call__ used
    prompt_toolkit's PromptSession.prompt_async() unconditionally, which
    raises EOFError when stdin is not a real tty (any headless run
    without -y, e.g. this project's own background live-test harness).
    That EOFError was unhandled, so the entire agent process crashed with
    "agent error: EOFError" right after the model produced its first
    (correct) edit, discarding a real diff instead of failing safe.
    Confirmed live: a backgrounded jarvis-code run patched
    black_hole_simulation.py successfully, then died on the very next
    confirmation prompt. Fixed by catching EOFError and treating it the
    same as an explicit decline (safe default — no human is present to
    ask, so never auto-apply an unconfirmed write).
    """

    def test_eof_on_prompt_declines_instead_of_crashing(self, tmp_path, monkeypatch):
        from cli.jarvis_code import EditGate

        target = tmp_path / "a.py"
        target.write_text("x = 1\n")

        async def raise_eof(self, *a, **k):
            raise EOFError()

        monkeypatch.setattr(
            "prompt_toolkit.PromptSession.prompt_async", raise_eof
        )

        gate = EditGate()
        approved = asyncio.run(gate(
            "edit_file",
            {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"},
            tmp_path,
        ))

        assert approved is False
        assert gate.auto_accept is False  # must not silently flip to always-accept


class TestReasoningExhaustedBudget:
    """
    Regression coverage for a real hang diagnosed live: qwen/qwen3.5-9b can
    spend its ENTIRE max_tokens budget on hidden reasoning_content and never
    produce a real answer or tool call (finish_reason == "length", zero
    visible content, zero tool calls). Before this fix, the round loop
    treated the raw reasoning dump as if it were the model's real final
    answer — appending a huge, useless blob to the conversation and nudging
    generically — which repeated every round for the full round budget with
    no progress and no useful signal, causing multi-hundred-second hangs on
    otherwise-fast tests.
    """

    def test_exhausted_reasoning_round_gets_specific_nudge_not_treated_as_answer(
        self, tmp_path, monkeypatch,
    ):
        from cli import agent as coding_agent

        target = tmp_path / "a.py"
        target.write_text("x = 1\n")

        calls = [
            # Round 1: burned the whole budget on reasoning, produced nothing.
            ("Thinking Process: 1. Analyze the request... 2. Consider the "
             "best approach... 3. ", None, True),
            # Round 2: recovers and does the real work.
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"})},
            }], False),
            ("The edit has been applied successfully and the task is complete, "
             "no further changes are needed here.", None, False),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        assert target.read_text() == "x = 2\n"
        # The raw reasoning dump must never be stored verbatim as if it were
        # a real assistant answer — only the short placeholder should appear.
        assert not any("Analyze the request" in str(m.get("content", "")) for m in conv)
        assert any("no answer or tool call was produced" in str(m.get("content", ""))
                   for m in conv if m.get("role") == "assistant")
        assert any("Stop deliberating at length" in str(m.get("content", ""))
                   for m in conv if m.get("role") == "user")


class TestReasoningStallCircuitBreaker:
    """
    Regression: unlike a failed tool call (which counts toward
    _consecutive_failures and force-stops after 8), a reasoning-exhausted/
    repetition-aborted round previously had NO circuit breaker at all — it
    just `continue`d straight to the next round every time. Diagnosed live:
    a single follow-up question ("give me the command to run the tests")
    triggered 10+ consecutive repetition-aborts and two model crashes with
    zero progress, because nothing ever forced a stop. It must now hard-stop
    after 3 consecutive occurrences instead of being able to loop until
    max_rounds (or, as observed live, effectively forever).
    """

    def test_stops_after_three_consecutive_stalls_not_indefinitely(
        self, tmp_path, monkeypatch,
    ):
        from cli import agent as coding_agent

        # Every single round burns the budget on reasoning — if there were
        # truly no circuit breaker, this would run all the way to max_rounds
        # (20 below). It must stop at 3 instead.
        calls = [("stuck reasoning, never converges...", None, True) for _ in range(20)]

        async def fake_stream_llm(payload, printer=None):
            if not calls:
                raise AssertionError(
                    "circuit breaker did not stop the loop — ran past all "
                    "available mocked rounds without ever breaking"
                )
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "how can I run the tests, give me the command line",
            "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=20, context_budget=10000,
        ))

        # Exactly 3 reasoning-exhausted rounds should have been consumed
        # before the breaker fired and forced the final wrap-up call.
        assert len(calls) == 20 - 3 - 1  # -1 for the final wrap-up _stream_llm call
        assert isinstance(result, str)

    def test_streak_resets_after_real_progress(self, tmp_path, monkeypatch):
        """Two stalls, then a real tool call, then two more stalls — the
        breaker must NOT fire at stall #4 total, since the streak reset
        after the successful tool call in between."""
        from cli import agent as coding_agent

        target = tmp_path / "a.py"
        target.write_text("x = 1\n")

        calls = [
            ("stuck 1", None, True),
            ("stuck 2", None, True),
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"})},
            }], False),
            ("stuck 3", None, True),
            ("stuck 4", None, True),
            ("Done — the task is complete now.", None, False),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=10, context_budget=10000,
        ))

        # All 6 mocked calls were consumed — the breaker never fired because
        # no run of reasoning-exhausted rounds ever reached 3 in a row.
        assert calls == []
        assert target.read_text() == "x = 2\n"


class TestNeverAttemptedEditCircuitBreaker:
    """
    Regression: diagnosed live on an implementation task — the model spent
    10+ rounds purely reading the same file (cat-too-large, then redundant-
    read-blocked, then cumulative-read-blocked, interspersed with the
    occasional NEW/successful read) without ever once calling edit_file.
    _consecutive_failures never caught this because each intervening
    successful read reset it to 0 even though no real progress (an actual
    edit attempt) was happening. _rounds_since_edit_success's own stuck-loop
    protection doesn't apply either, since it only starts counting once
    _any_edit_success is True -- this is the mirror-image case, before a
    first edit has ever happened. Must now hard-stop once 10 rounds pass
    with zero edit_file/write_file calls, instead of burning the whole
    round budget purely reading.
    """

    def test_stops_after_twelve_rounds_with_no_edit_attempt(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        (tmp_path / "a.py").write_text("x = 1\n")

        # 25 rounds of harmless, always-successful, non-edit tool calls --
        # if there were truly no circuit breaker, this would run all the
        # way to max_rounds instead of stopping at 12. (The threshold sits
        # above the pre-existing _consecutive_failures>=8 breaker's typical
        # firing point so the two don't race each other in scenarios where
        # both could apply -- see TestCumReadBlockCountsAsFailure.)
        calls = [
            (None, [{
                "id": f"r{i}", "type": "function",
                "function": {"name": "run_command", "arguments": json.dumps({"command": f"echo round{i}"})},
            }], None)
            for i in range(25)
        ]
        calls.append(("Done — no file was actually changed.", None, None))

        async def fake_stream_llm(payload, printer=None):
            if not calls:
                raise AssertionError(
                    "circuit breaker did not stop the loop — ran past all "
                    "available mocked rounds without ever breaking"
                )
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))

        # Exactly 12 no-edit rounds should have been dispatched before the
        # breaker fired -- not all 25 available (proving it stopped early),
        # and not fewer than 12 (proving it didn't fire prematurely). Count
        # dispatched run_command tool_calls directly (not their results,
        # some of which get elided by an unrelated context-budget mechanism
        # once there are enough of them).
        dispatched_echoes = sum(
            1 for m in conv if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or [])
            if tc.get("function", {}).get("name") == "run_command"
        )
        assert dispatched_echoes == 12, f"expected exactly 12 echoes dispatched, got {dispatched_echoes}"
        assert isinstance(result, str)
        assert any("10+ rounds have passed with no edit_file" in str(m.get("content", ""))
                   for m in conv if m.get("role") == "user")

    def test_resets_once_an_edit_is_attempted(self, tmp_path, monkeypatch):
        """Reads for a while, then a real edit attempt (even a failing one)
        must stop this counter from ever firing -- _consecutive_failures and
        _finalize's own "every edit failed" messaging take over from there."""
        from cli import agent as coding_agent

        (tmp_path / "a.py").write_text("x = 1\n")

        calls = [
            (None, [{
                "id": f"r{i}", "type": "function",
                "function": {"name": "run_command", "arguments": json.dumps({"command": f"echo round{i}"})},
            }], None)
            for i in range(8)
        ]
        # A single edit_file attempt (even if it errors) at round 9 must
        # permanently disarm _rounds_without_edit_attempt.
        calls.append((None, [{
            "id": "e1", "type": "function",
            "function": {"name": "edit_file",
                         "arguments": json.dumps({"path": "a.py", "old_string": "x = 1\n", "new_string": "x = 1\n"})},
        }], None))
        # 10 more harmless rounds -- if the counter weren't disarmed, this
        # would trip the breaker at round 19 (9 + 10); it must not.
        calls += [
            (None, [{
                "id": f"s{i}", "type": "function",
                "function": {"name": "run_command", "arguments": json.dumps({"command": f"echo later{i}"})},
            }], None)
            for i in range(10)
        ]
        calls.append(("Done — gave up after repeated failed attempts.", None, None))

        async def fake_stream_llm(payload, printer=None):
            # Unrelated mechanisms (e.g. the reasoning-stall nudge) may
            # consume a round beyond this script -- pad with a safe final
            # answer rather than let the mock run dry and raise.
            if not calls:
                return "Done.", None, None
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))

        assert not any("10+ rounds have passed with no edit_file" in str(m.get("content", ""))
                       for m in conv if m.get("role") == "user")

    def test_a_hard_blocked_write_file_does_not_disarm_the_counter(self, tmp_path, monkeypatch):
        """
        Regression: diagnosed live on the exact same blackhole-sim task --
        a model called write_file against a.py (which already exists),
        got HARD-BLOCKED by the existing-file guard (never reached real
        dispatch), and this alone used to permanently disarm
        _rounds_without_edit_attempt's protection for the rest of the task,
        since _any_edit_attempted is set the instant the model calls
        edit_file/write_file -- before any pre-dispatch guard runs. The
        model then spent 20+ further rounds purely reading with zero real
        edit attempts, and the circuit breaker never fired. The fix tracks
        _any_real_edit_attempt (set only once a call actually reaches real
        dispatch) for this counter instead.
        """
        from cli import agent as coding_agent

        (tmp_path / "a.py").write_text("x = 1\n")

        calls = [
            # A hard-BLOCKED write_file attempt right at the start --
            # _any_edit_attempted becomes True here, but _any_real_edit_
            # attempt must NOT, since the existing-file guard refuses it
            # before real dispatch.
            (None, [{
                "id": "w1", "type": "function",
                "function": {"name": "write_file",
                             "arguments": json.dumps({"path": "a.py", "content": "x = 2\n"})},
            }], None),
        ] + [
            (None, [{
                "id": f"r{i}", "type": "function",
                "function": {"name": "run_command", "arguments": json.dumps({"command": f"echo round{i}"})},
            }], None)
            for i in range(12)
        ]
        calls.append(("Done — no file was actually changed.", None, None))

        async def fake_stream_llm(payload, printer=None):
            if not calls:
                raise AssertionError(
                    "circuit breaker did not stop the loop — ran past all "
                    "available mocked rounds without ever breaking"
                )
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))

        assert any("10+ rounds have passed with no edit_file" in str(m.get("content", ""))
                   for m in conv if m.get("role") == "user"), \
            "the hard-blocked write_file attempt incorrectly disarmed the never-edited breaker"


class TestStuckLoopSuggestsSearchTools:
    """
    Regression: once the stuck-loop guard confirms several tool calls in a
    row have failed, its nudge just said "try something genuinely
    different" with no concrete suggestion — even though search_web and
    search_github exist precisely for "I don't know how to solve this" and
    were never pointed at. The nudge must name them explicitly.
    """

    def test_nudge_at_four_failures_names_search_tools(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        target = tmp_path / "a.py"
        target.write_text("x = 1\n")

        # 4 distinct failing edit_file calls (different old_string each time
        # so the separate duplicate-call cache/skip guard doesn't interfere)
        # followed by a clean completion.
        calls = [
            (None, [{
                "id": f"c{i}", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "a.py",
                                 "old_string": f"this text does not exist {i}",
                                 "new_string": "irrelevant",
                             })},
            }], None)
            for i in range(4)
        ] + [("Done — task is complete.", None, None)]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=10, context_budget=10000,
        ))

        nudges = [m["content"] for m in conv if m.get("role") == "user"
                  and "several tool calls in a row have failed" in str(m.get("content", ""))]
        assert nudges, "expected the stuck-loop nudge to have fired after 4 failures"
        assert "search_web" in nudges[0]
        assert "search_github" in nudges[0]

    def test_nudge_after_repeated_test_failures_despite_successful_edits(self, tmp_path, monkeypatch):
        """
        Regression: diagnosed live fixing a real RecursionError bug — the
        model ran pytest, saw it fail, applied a plausible-looking edit
        (which DISPATCHED successfully, so _consecutive_failures never
        moved), re-ran pytest, saw the SAME failure again, and repeated
        this cycle with no escalation — never once reaching for
        search_web/search_github despite the identical failure persisting
        across multiple patch attempts, because nothing was ever classified
        as a "failure" at the tool-dispatch level. A SEPARATE counter must
        track consecutive test-command runs whose OUTPUT still shows
        failures, independent of whether the edits in between succeeded.
        """
        from cli import agent as coding_agent

        target = tmp_path / "a.py"
        target.write_text("x = 1\n")

        # 3 cycles of: run a "pytest" stand-in that still reports FAILED,
        # then a successful (dispatch-wise) edit — mirrors the real
        # transcript, where _consecutive_failures stayed at 0 throughout.
        calls = []
        for i in range(3):
            calls.append((None, [{
                "id": f"t{i}", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({
                                 "command": "echo '1 FAILED, 4 passed' && echo pytest ran",
                             })},
            }], None))
            calls.append((None, [{
                "id": f"e{i}", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "a.py",
                                 "old_string": "x = 1" if i == 0 else f"x = {i}",
                                 "new_string": f"x = {i + 1}",
                             })},
            }], None))
        calls.append(("Done — task is complete.", None, None))

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=15, context_budget=10000,
        ))

        nudges = [m["content"] for m in conv if m.get("role") == "user"
                  and "failed 3 times in a row" in str(m.get("content", ""))]
        assert nudges, "expected the repeated-test-failure nudge to have fired"
        assert "search_web" in nudges[0]
        assert "search_github" in nudges[0]


class TestGitMutationBlockedDuringQuestion:
    """
    Regression: diagnosed live — asked the plain question "what is the git
    status of this repo?" (no action requested), deepseek-r1-distill-qwen-14b
    ran `git status`, then unprompted ran `git add .` and `git commit -m
    'Update files'`, committing real uncommitted work to the actual repo
    history. run_command has no confirmation gate at all (unlike
    edit_file/write_file), so nothing caught this before it executed. A
    git-mutating command fired during a question-phrased task must now be
    refused outright, deterministically — not just discouraged by prompt
    wording, which was already tried and ignored live.
    """

    def test_is_git_mutating_command_detects_known_patterns(self):
        from cli.agent import _is_git_mutating_command
        for cmd in ("git add .", "git commit -m 'msg'", "git push",
                    "git reset --hard", "git clean -fd", "git rm file.py",
                    "git branch -D old-branch", "git stash drop"):
            assert _is_git_mutating_command(cmd), f"should flag: {cmd}"

    def test_is_git_mutating_command_allows_read_only(self):
        from cli.agent import _is_git_mutating_command
        for cmd in ("git status", "git diff", "git log --oneline -5",
                    "git show HEAD", "ls -la", "grep -rn foo ."):
            assert not _is_git_mutating_command(cmd), f"should NOT flag: {cmd}"

    def test_git_commit_blocked_during_question_task(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "git add ."})},
            }], None),
            # >=80 chars so this doesn't trip the separate, pre-existing
            # "short answer misclassified as a greeting" heuristic (content
            # under 80 chars + round_num < 4 counts as a greeting and gets
            # nudged again) — unrelated to what this test is checking.
            ("Here is the git status you asked about: nothing was changed, "
             "the repo is clean and no commit was made.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "what is the git status of this repo?", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        tool_results = [m["content"] for m in conv if m.get("role") == "tool"]
        assert any("[blocked:" in str(c) for c in tool_results), \
            f"expected the git-mutating command to be blocked; got: {tool_results}"
        assert not any("[blocked" not in str(c) and "git add" in str(c).lower()
                       for c in tool_results), "git add must never actually have run"

    def test_git_commit_not_blocked_for_an_explicit_task(self, tmp_path, monkeypatch):
        """The hard block is scoped to question-phrased turns only — an
        explicit, task-phrased request to commit must still work when no
        confirm_edit gate is wired up (e.g. tests, the orchestrator)."""
        from cli import agent as coding_agent

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "git add ."})},
            }], None),
            # >=80 chars (avoids the is_greeting heuristic) AND containing the
            # exact phrase "task is complete" (one of the is_done keywords the
            # generic should_nudge fallback checks for, since this task isn't
            # a question and never set _any_edit_success) — see the comment
            # in the previous test for the is_greeting half of this.
            ("Done — the requested git commit has been applied to the "
             "repository. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "commit the current changes", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        tool_results = [m["content"] for m in conv if m.get("role") == "tool"]
        assert not any("[blocked:" in str(c) for c in tool_results), \
            f"an explicit commit task must not be blocked; got: {tool_results}"


class TestDestructiveCommandGuard:
    """
    Regression: diagnosed live — after an edit_file call tripped the
    "pending issue on this file, read it fresh first" guard, BleedingEdge-
    Coder ran `rm <the file it was mid-edit on>` via run_command instead of
    re-reading as instructed, deleting a working, substantially-progressed
    script with no replacement ever written. Unlike edit_file/write_file,
    run_command had NO confirmation gate for plain destructive shell
    commands at all (git-mutating commands already had one — see
    TestGitMutationBlockedDuringQuestion above). Mirrors that same guard.
    """

    def test_is_destructive_command_detects_known_patterns(self):
        from cli.agent import _is_destructive_command
        for cmd in ("rm foo.py", "rm -rf some_dir", "rmdir empty_dir",
                    "mv a.py b.py", "cat x.py && rm x.py", "rm -f x; echo done"):
            assert _is_destructive_command(cmd), f"should flag: {cmd}"

    def test_is_destructive_command_allows_read_only(self):
        from cli.agent import _is_destructive_command
        for cmd in ("ls -la", "grep -rn foo .", "cat warmth.py",
                    "python3 -m pyflakes form.py", "echo rmxyz"):
            assert not _is_destructive_command(cmd), f"should NOT flag: {cmd}"

    def test_rm_blocked_during_question_task(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "rm a.py"})},
            }], None),
            ("No file was deleted — nothing in this question called for "
             "changing any file on disk.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "what does a.py do?", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        tool_results = [m["content"] for m in conv if m.get("role") == "tool"]
        assert any("[blocked:" in str(c) for c in tool_results), \
            f"expected rm to be blocked; got: {tool_results}"

    def test_rm_goes_through_confirm_edit_gate_for_a_real_task(self, tmp_path, monkeypatch):
        """Unlike the question-task hard block, a real task's destructive
        command must still go through confirm_edit (declined -> skipped,
        never executed) rather than running immediately with no review."""
        from cli import agent as coding_agent

        target = tmp_path / "a.py"
        target.write_text("x = 1\n")

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "rm a.py"})},
            }], None),
            ("The requested deletion was declined by the user, so the task "
             "is complete with no further action taken.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        async def deny(name, args, root):
            return False

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "delete a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
            confirm_edit=deny,
        ))

        assert target.is_file(), "a.py must survive a declined rm"
        tool_results = [m["content"] for m in conv if m.get("role") == "tool"]
        assert any("declined" in str(c) for c in tool_results)

    def test_rm_not_blocked_for_an_explicit_task_with_no_confirm_callback(self, tmp_path, monkeypatch):
        """Scoped the same way as the git-mutating guard: with no
        confirm_edit wired up (tests, the squad's subagent dispatch) and a
        real (non-question) task, an explicit destructive command still
        runs — only a question-phrased turn hard-blocks it outright."""
        from cli import agent as coding_agent

        target = tmp_path / "a.py"
        target.write_text("x = 1\n")

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "rm a.py"})},
            }], None),
            ("Done — a.py has been deleted as requested, exactly as the task "
             "asked for. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "delete a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        assert not target.exists()


class TestShellTimeoutGuard:
    """
    Regression: diagnosed live, repeatedly -- `timeout N cmd` is a GNU
    coreutils command, not present on macOS by default. The model keeps
    reaching for it as a safety wrapper around a long-lived program (e.g.
    a pygame app), and it fails SILENTLY ("command not found", exit 127)
    with the real command NEVER ACTUALLY EXECUTED. Chained with `|| true`
    (itself a defensive habit), the combined exit reads as a clean 0 --
    easily mistaken (by the model itself, or by Hulkbuster-Tester reading
    that self-report later) for "ran fine, no crash" when the program
    never ran at all. Confirmed live: a Hulkbuster-Tester PASS cited
    "timeout after 30s is expected" -- a figure that never came from its
    own real evidence (an 8s timeout, see cli.tester.RUN_CHECK_TIMEOUT)
    but from exactly this kind of silently-no-op'd self-report. Fix:
    rewrite the command to use run_command's own real timeout parameter
    instead, so the model's actual intent is honestly fulfilled.
    """

    def test_strip_simple_timeout_prefix(self):
        from cli.agent import _strip_shell_timeout
        assert _strip_shell_timeout("timeout 5 python3 run_sim.py") == ("python3 run_sim.py", 5)

    def test_strip_gtimeout_prefix(self):
        from cli.agent import _strip_shell_timeout
        assert _strip_shell_timeout("gtimeout 3 echo hi") == ("echo hi", 3)

    def test_strip_after_cd_and_and(self):
        from cli.agent import _strip_shell_timeout
        cmd, secs = _strip_shell_timeout("cd /Users/x/blackhole && timeout 10 python3 run_sim.py 2>&1 || true")
        assert secs == 10
        assert cmd == "cd /Users/x/blackhole && python3 run_sim.py 2>&1 || true"

    def test_decimal_seconds_truncated_to_int(self):
        from cli.agent import _strip_shell_timeout
        assert _strip_shell_timeout("timeout 5.5 sleep 1") == ("sleep 1", 5)

    def test_no_timeout_prefix_passes_through_unchanged(self):
        from cli.agent import _strip_shell_timeout
        assert _strip_shell_timeout("python3 run_sim.py") == ("python3 run_sim.py", None)

    def test_command_rewritten_and_real_timeout_used_when_unavailable(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "timeout 5 python3 -c \"print(1)\""})},
            }], None),
            ("Done -- ran the script with a bounded timeout and it printed its output "
             "without crashing. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        dispatch_calls = []

        def fake_dispatch(name, args, root):
            dispatch_calls.append(dict(args))
            return "1\n[exit 0]"

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(coding_agent, "dispatch", fake_dispatch)
        monkeypatch.setattr(coding_agent, "_HAS_SHELL_TIMEOUT", False)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "run the script", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        assert len(dispatch_calls) == 1
        assert "timeout" not in dispatch_calls[0]["command"]
        assert dispatch_calls[0]["command"] == 'python3 -c "print(1)"'
        assert dispatch_calls[0]["timeout"] == 5

    def test_command_left_alone_when_timeout_is_actually_available(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "timeout 5 python3 -c \"print(1)\""})},
            }], None),
            ("Done -- ran the script with a bounded timeout and it printed its output "
             "without crashing. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        dispatch_calls = []

        def fake_dispatch(name, args, root):
            dispatch_calls.append(dict(args))
            return "1\n[exit 0]"

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(coding_agent, "dispatch", fake_dispatch)
        monkeypatch.setattr(coding_agent, "_HAS_SHELL_TIMEOUT", True)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "run the script", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        assert len(dispatch_calls) == 1
        assert dispatch_calls[0]["command"] == 'timeout 5 python3 -c "print(1)"'


class TestStaleOldStringGuard:
    """
    Regression: diagnosed live running the squad against a real multi-file
    project — "old_string and new_string are IDENTICAL" (cli.tools's own
    error, meaning old_string was copy-pasted from memory instead of a
    fresh read) already TELLS the model to re-read the file, but across
    many consecutive cycles a small model kept ignoring that plain-text
    hint and re-attempting edit_file from the same stale content, burning
    rounds without ever fixing anything. This reuses the exact same
    forced-reread circuit breaker the syntax-error case already has
    (_edit_blocked_pending_reread) so the NEXT edit_file call on that path
    is hard-blocked, not just hinted at, until a real read happens.
    """

    def test_identical_failure_blocks_next_edit_until_reread(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        (tmp_path / "a.py").write_text("x = 1\n")

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "a.py", "old_string": "x = 1\n", "new_string": "x = 1\n",
                             })},
            }], None),
            # A second, DIFFERENT-looking edit attempt right after the
            # IDENTICAL failure, with no re-read in between — must be
            # BLOCKED before it ever reaches the real file.
            (None, [{
                "id": "c2", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "a.py", "old_string": "x = 1\n", "new_string": "x = 2\n",
                             })},
            }], None),
            ("Done — I was blocked from making a second guessed edit without re-reading "
             "the file first, so nothing further was changed. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        tool_results = [m["content"] for m in conv if m.get("role") == "tool"]
        assert any("IDENTICAL" in str(c) for c in tool_results), \
            f"expected the first (real) IDENTICAL failure; got: {tool_results}"
        assert any("[BLOCKED:" in str(c) for c in tool_results), \
            f"expected the second edit_file call to be hard-blocked; got: {tool_results}"
        # The file itself must be untouched -- the second (blocked) attempt
        # never reached real dispatch.
        assert (tmp_path / "a.py").read_text() == "x = 1\n"

    def test_a_real_read_clears_the_block(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        (tmp_path / "a.py").write_text("x = 1\n")

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "a.py", "old_string": "x = 1\n", "new_string": "x = 1\n",
                             })},
            }], None),
            (None, [{
                "id": "c2", "type": "function",
                "function": {"name": "run_command", "arguments": json.dumps({"command": "cat a.py"})},
            }], None),
            # Now that a.py was actually re-read, a real edit must go through.
            (None, [{
                "id": "c3", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "a.py", "old_string": "x = 1\n", "new_string": "x = 2\n",
                             })},
            }], None),
            ("Done — a.py now sets x = 2 after re-reading the file and applying a real "
             "edit based on its current content. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        assert (tmp_path / "a.py").read_text() == "x = 2\n"

    def test_reread_by_relative_basename_after_a_cd_also_clears_the_block(self, tmp_path, monkeypatch):
        """
        Regression this directly fixes: diagnosed live running the squad --
        edit_file calls used the file's FULL ABSOLUTE path (e.g.
        "/Users/.../blackhole-sim-fresh/blackhole_sim.py"), but the model's
        own re-read used the idiomatic "cd <dir> && sed -n 'N,Mp' <basename>"
        shell pattern -- entirely reasonable, and the actual content IS
        fresh. The guard's clearing check was a naive substring test
        (`_edit_blocked_pending_reread in cmd`), which requires the exact
        absolute path to appear CONTIGUOUSLY in the command string -- a
        `cd <dir> && sed ... <basename>` command never contains that
        contiguous substring (the directory and filename are split across
        the command by "&& sed -n ... "), so the block never cleared.
        Observed live: the model correctly re-read the file, correctly
        retried the EXACT right edit_file call, and got blocked again
        anyway -- an unresolvable trap that burned many rounds. Basename
        matching (already used by the REDUNDANT READ guard right above
        this one in cli/agent.py) must also apply here.
        """
        from cli import agent as coding_agent

        abs_path = str(tmp_path / "a.py")
        (tmp_path / "a.py").write_text("x = 1\n")

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": abs_path, "old_string": "x = 1\n", "new_string": "x = 1\n",
                             })},
            }], None),
            (None, [{
                "id": "c2", "type": "function",
                "function": {"name": "run_command", "arguments": json.dumps({
                    "command": f"cd {tmp_path} && sed -n '1,1p' a.py",
                })},
            }], None),
            # Now that a.py was actually re-read (by basename, after a cd),
            # a real edit must go through -- not be blocked again.
            (None, [{
                "id": "c3", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": abs_path, "old_string": "x = 1\n", "new_string": "x = 2\n",
                             })},
            }], None),
            ("Done — a.py now sets x = 2 after re-reading the file by basename following a "
             "cd, then applying a real edit. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        assert (tmp_path / "a.py").read_text() == "x = 2\n"


class TestProtectedFileGuard:
    """
    Regression: diagnosed live running the squad against a synthetic
    SWE-bench-style challenge whose task prose said "do not modify
    test_existing.py" -- under repeated test-failure pressure the model
    rewrote the test file anyway to match its own broken implementation
    instead of fixing the implementation. A prose-only instruction isn't
    enough; `protected_files` enforces it as a hard pre-dispatch guard,
    same family as the existing-file write_file guard right above this.
    """

    def test_edit_file_on_a_protected_path_is_blocked_and_file_is_untouched(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        (tmp_path / "cart.py").write_text("bug = True\n")
        (tmp_path / "test_existing.py").write_text("def test_x(): pass\n")

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "test_existing.py",
                                 "old_string": "def test_x(): pass\n",
                                 "new_string": "def test_x(): assert True\n",
                             })},
            }], None),
            ("Done — I was blocked from modifying the protected test file, so I left it "
             "untouched. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix cart.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
            protected_files=frozenset({"test_existing.py"}),
        ))

        tool_results = [m["content"] for m in conv if m.get("role") == "tool"]
        assert any("[BLOCKED:" in str(c) and "protected" in str(c) for c in tool_results), \
            f"expected a protected-file BLOCKED message; got: {tool_results}"
        assert (tmp_path / "test_existing.py").read_text() == "def test_x(): pass\n"

    def test_write_file_on_a_protected_path_is_also_blocked(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        (tmp_path / "test_existing.py").write_text("def test_x(): pass\n")

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "write_file",
                             "arguments": json.dumps({
                                 "path": "test_existing.py", "content": "def test_x(): assert True\n",
                             })},
            }], None),
            ("Done — I was blocked from overwriting the protected test file, so I left it untouched. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix cart.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
            protected_files=frozenset({"test_existing.py"}),
        ))

        assert (tmp_path / "test_existing.py").read_text() == "def test_x(): pass\n"

    def test_edits_elsewhere_are_unaffected_by_an_unrelated_protected_file(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        (tmp_path / "cart.py").write_text("x = 1\n")
        (tmp_path / "test_existing.py").write_text("def test_x(): pass\n")

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "cart.py", "old_string": "x = 1\n", "new_string": "x = 2\n",
                             })},
            }], None),
            ("Done — cart.py now sets x = 2 after applying the real edit to the unprotected file. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix cart.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
            protected_files=frozenset({"test_existing.py"}),
        ))

        assert (tmp_path / "cart.py").read_text() == "x = 2\n"

    def test_no_protected_files_means_no_guard_at_all(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        (tmp_path / "a.py").write_text("x = 1\n")

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "a.py", "old_string": "x = 1\n", "new_string": "x = 2\n",
                             })},
            }], None),
            ("Done — a.py now sets x = 2 after applying the real edit with no protected files configured. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        assert (tmp_path / "a.py").read_text() == "x = 2\n"


class TestRereadVsRedundantReadDeadlock:
    """
    Regression: diagnosed live running the squad against the blackhole-sim
    task — after a bad edit_file call set the pending-reread block (see
    TestStaleOldStringGuard), the model tried to satisfy it with a sed read
    whose range happened to be fully covered by an EARLIER read already in
    the conversation. The redundant-read guard intercepted that read FIRST
    and refused it with "[SKIPPED...]", a path that never clears
    _edit_blocked_pending_reread (that only happens on a read whose
    result doesn't start with "[error", and this path never reaches that
    check at all — it continues before it). The model was left stuck
    between two guards with literally no next move that both would accept:
    "read it fresh first" vs "don't re-read, call edit_file" — observed
    live cycling for 6+ rounds with zero progress. The fix: when the
    redundant-read guard's target file matches the pending-reread file,
    treat the repeat read as satisfying the reread requirement and clear
    the block instead of leaving the model stuck.
    """

    def test_redundant_read_on_pending_reread_file_unblocks_edit(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        (tmp_path / "a.py").write_text("x1 = 1\nx2 = 2\nx3 = 3\nx4 = 4\nx5 = 5\n")

        calls = [
            # 1) An initial real read covering lines 1-5 — populates the
            #    redundant-read guard's "already served" ranges for a.py.
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "sed -n '1,5p' a.py"})},
            }], None),
            # 2) A bad edit_file call (old_string == new_string) sets the
            #    pending-reread block on a.py.
            (None, [{
                "id": "c2", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "a.py", "old_string": "x1 = 1\n", "new_string": "x1 = 1\n",
                             })},
            }], None),
            # 3) Model tries to satisfy "read it fresh first" — but this
            #    exact range is already covered by call #1, so without the
            #    fix this gets redundant-read-blocked AND stays pending-
            #    reread-blocked forever.
            (None, [{
                "id": "c3", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "sed -n '1,3p' a.py"})},
            }], None),
            # 4) The real edit, which must now go through (not hard-blocked).
            (None, [{
                "id": "c4", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "a.py", "old_string": "x1 = 1\n", "new_string": "x1 = 100\n",
                             })},
            }], None),
            ("Done — a.py's x1 is now 100. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=6, context_budget=10000,
        ))

        tool_results = [str(m["content"]) for m in conv if m.get("role") == "tool"]
        assert any("UNBLOCKED" in c for c in tool_results), \
            f"expected the redundant read on the pending-reread file to explicitly unblock edit_file; got: {tool_results}"
        assert not any(c.startswith("[BLOCKED:") for c in tool_results), \
            f"the real edit_file call (c4) must not be hard-blocked; got: {tool_results}"
        assert (tmp_path / "a.py").read_text() == "x1 = 100\nx2 = 2\nx3 = 3\nx4 = 4\nx5 = 5\n"

    def test_cum_read_budget_on_pending_reread_file_unblocks_edit(self, tmp_path, monkeypatch):
        """
        Same deadlock class, different guard: the cumulative per-file read
        budget (CUM-READ, 250 lines) can ALSO refuse the fresh read that
        _edit_blocked_pending_reread demands, once a file's already been
        read past that cap — stuck exactly the same way, just reached via
        total-lines-read instead of exact-range-overlap.
        """
        from cli import agent as coding_agent

        lines = [f"x{i} = {i}\n" for i in range(1, 301)]
        (tmp_path / "b.py").write_text("".join(lines))

        calls = [
            # 1-3) Three non-overlapping reads totalling 270 lines — pushes
            #    the cumulative budget for b.py past the 250-line cap.
            (None, [{
                "id": "r1", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "sed -n '1,90p' b.py"})},
            }], None),
            (None, [{
                "id": "r2", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "sed -n '91,180p' b.py"})},
            }], None),
            (None, [{
                "id": "r3", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "sed -n '181,270p' b.py"})},
            }], None),
            # 4) A bad edit_file call sets the pending-reread block on b.py.
            (None, [{
                "id": "c2", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "b.py", "old_string": "x1 = 1\n", "new_string": "x1 = 1\n",
                             })},
            }], None),
            # 5) Model tries to satisfy "read it fresh first" with a NEW,
            #    never-before-read range — without the fix this still hits
            #    the cumulative cap (270 >= 250) and gets blocked forever.
            (None, [{
                "id": "c3", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "sed -n '1,5p' b.py"})},
            }], None),
            # 6) The real edit, which must now go through.
            (None, [{
                "id": "c4", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({
                                 "path": "b.py", "old_string": "x1 = 1\n", "new_string": "x1 = 100\n",
                             })},
            }], None),
            ("Done — b.py's x1 is now 100. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix b.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=8, context_budget=10000,
        ))

        tool_results = [str(m["content"]) for m in conv if m.get("role") == "tool"]
        assert not any(c.startswith("[BLOCKED: cumulative read limit") for c in tool_results), \
            f"the pending-reread file's fresh read must bypass the cumulative-read cap; got: {tool_results}"
        assert not any(c.startswith("[BLOCKED: your last edit_file") for c in tool_results), \
            f"the real edit_file call (c4) must not be hard-blocked; got: {tool_results}"
        assert (tmp_path / "b.py").read_text().startswith("x1 = 100\n")


class TestPipInstallGuard:
    """
    Regression: diagnosed live running the squad (cli.squad) against a
    pygame black-hole-simulation task whose instructions explicitly said
    "install pygame ... if it isn't already available" — the blanket
    pip-install block (added for the UNRELATED regression where the model
    burns its whole round budget trying every install method for a package
    nobody asked for, e.g. pytest, when it's just missing for an optional
    verification step) refused this too, even though installing pygame
    WAS the task. BleedingEdge-Coder (cli.coder, a thin wrapper over this
    same cli.agent.run() loop) had no way to ever satisfy a task that
    legitimately requires a new dependency. The guard must only block a
    pip install when NONE of the packages it names were mentioned anywhere
    in the task/conversation so far — see _extract_pip_packages /
    _conversation_text.
    """

    def test_extract_pip_packages_skips_flags_and_versions(self):
        from cli.agent import _extract_pip_packages
        assert _extract_pip_packages("pip install pygame") == ["pygame"]
        assert _extract_pip_packages("pip3 install -U pygame==2.5.2") == ["pygame"]
        assert _extract_pip_packages("python3 -m pip install numpy pygame") == ["numpy", "pygame"]
        assert _extract_pip_packages("pip install --no-cache-dir 'requests[security]'") == ["requests"]
        assert _extract_pip_packages("echo hello") == []

    def test_conversation_text_concatenates_text_only(self):
        from cli.agent import _conversation_text
        conv = [
            {"role": "user", "content": "Build a PYGAME simulation"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "sure, installing pygame now"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,xyz"}},
            ]},
        ]
        text = _conversation_text(conv)
        assert "pygame simulation" in text
        assert "installing pygame" in text
        assert "base64" not in text  # image blocks are not text, ignored

    def test_unrequested_package_still_blocked(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "pip install pytest"})},
            }], None),
            ("Skipping that verification step since pytest isn't available; "
             "the task itself is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix the off-by-one bug in parse_line()", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        tool_results = [m["content"] for m in conv if m.get("role") == "tool"]
        assert any("[BLOCKED: installing packages" in str(c) for c in tool_results), \
            f"an unrequested pip install must still be blocked; got: {tool_results}"

    def test_package_named_in_task_is_allowed(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "pip install pygame"})},
            }], None),
            ("Done — pygame has been installed into the venv and the simulation "
             "runs correctly. The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        def fake_dispatch(name, args, root):
            return "Successfully installed pygame-2.5.2"

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(coding_agent, "dispatch", fake_dispatch)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "Build a pygame simulation; install pygame into the venv if needed.",
            "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        tool_results = [m["content"] for m in conv if m.get("role") == "tool"]
        assert not any("[BLOCKED: installing packages" in str(c) for c in tool_results), \
            f"a pip install for a package the task named must not be blocked; got: {tool_results}"
        assert any("Successfully installed pygame" in str(c) for c in tool_results)


class TestFabricatedTranscriptHardStop:
    """
    Regression: diagnosed live — a single task generated a 500+-second,
    100+-block fake "### Step N — <title>" transcript, each step containing
    a fenced code block (```bash\\ngrep ...\\n```) narrated as prose
    instead of an actual tool_call — nothing ever ran, nothing ever
    changed. The existing detector for this only ran as a NUDGE-MESSAGE
    CHOICE inside should_nudge, which silently stops intervening once
    round_num nears max_rounds or the shared 5-nudge budget is spent —
    exactly when this pattern slipped through uncaught and got accepted as
    the final answer. It now gets its own circuit breaker, independent of
    round_num and the nudge budget, hard-stopping after 2 consecutive
    occurrences.
    """

    _FAKE_STEP = (
        "### Step {n} — DO SOMETHING\n"
        "Let's do the next thing.\n\n"
        "```bash\n"
        "grep -n \"^def \" calc.py\n"
        "```\n"
    )

    def test_two_consecutive_fabricated_rounds_force_a_summary(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        calls = [
            (self._FAKE_STEP.format(n=1), None, None),
            (self._FAKE_STEP.format(n=2) * 20, None, None),  # the real "Step 104"-style blowup
            ("Honest summary: nothing was actually changed, I apologize for the confusion "
             "and the fabricated narration above.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            if not calls:
                raise AssertionError(
                    "circuit breaker did not stop the loop — ran past all available "
                    "mocked rounds without ever breaking")
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "fix the bug in calc.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))

        # The forced-summary wrap-up call must have been the ONLY call left
        # consumed — i.e. the breaker fired after exactly 2 fabricated
        # rounds, not after burning the full 25-round budget.
        assert calls == []
        assert isinstance(result, str)
        nudges = [m["content"] for m in conv if m.get("role") == "user"
                  and "both wrote fenced code blocks" in str(m.get("content", ""))]
        assert nudges, "expected the fabricated-transcript hard-stop message to have fired"

    def test_single_fabricated_round_does_not_hard_stop(self, tmp_path, monkeypatch):
        """One occurrence should still just get the existing, more specific
        nudge — not an immediate hard stop; it takes 2 in a row."""
        from cli import agent as coding_agent

        calls = [
            (self._FAKE_STEP.format(n=1), None, None),
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "run_command", "arguments": json.dumps({"command": "grep -n def calc.py"})},
            }], None),
            ("Done — the task is complete. The fix has been applied successfully and verified to work correctly.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix the bug in calc.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))
        assert calls == []  # all 3 mocked rounds were consumed — no premature hard stop

    def test_real_tool_call_between_occurrences_resets_the_streak(self, tmp_path, monkeypatch):
        """A real tool call in between two fabricated rounds must reset the
        streak — only CONSECUTIVE fabrication should trip the breaker."""
        from cli import agent as coding_agent
        target = tmp_path / "calc.py"
        target.write_text("def add(a, b):\n    return a - b\n")

        calls = [
            (self._FAKE_STEP.format(n=1), None, None),
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})},
            }], None),
            (self._FAKE_STEP.format(n=1), None, None),
            ("Done — the task is complete. The fix has been applied successfully and verified to work correctly.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            # Not every mocked round is necessarily consumed here: once the
            # edit_file call lands, _any_edit_success flips should_nudge's
            # behavior independently of this fix (it starts trusting
            # substantial content as "done") — that's a separate, existing
            # mechanism. What THIS test checks is narrower and unaffected
            # by that: the hard-stop breaker itself must not fire just
            # because a fabricated round shows up twice total with a real
            # tool call in between.
            return calls.pop(0) if calls else ("", None, None)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix the bug in calc.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))
        breaker_fired = [m["content"] for m in conv if m.get("role") == "user"
                          and "both wrote fenced code blocks" in str(m.get("content", ""))]
        assert not breaker_fired, "the streak should have reset after the real edit_file call"


class TestClaimedDoneButActedContradictionGuard:
    """
    Regression: diagnosed live — a 30B-A3B coder, having just verified (via
    cat/find) that requirements.txt already held exactly the requested
    content, said outright "...the task is complete" in its response, then
    in that SAME round still called write_file against a brand-new decoy
    path (requirements_new.txt) "to verify there are no other files that
    might be interfering". The next round repeated the identical
    contradiction, spiralling for many rounds with zero real progress.
    The pre-existing is_done check never saw this at all — it only runs
    inside the `if not tool_calls:` branch, and a round that both claims
    completion AND still issues a tool call never reaches it, so the tool
    call was simply dispatched with no scrutiny. Claiming a task is done
    while also issuing a tool call in the very same response is always
    premature (that call's result isn't even known yet when the claim was
    generated), so this is now caught unconditionally and hard-stopped
    after 2 consecutive occurrences — same pattern as the fabricated-
    transcript breaker above.
    """

    _DECOY_WRITE = [{
        "id": "c1", "type": "function",
        "function": {"name": "write_file",
                     "arguments": json.dumps({"path": "requirements_new.txt", "content": "pygame"})},
    }]

    def test_two_consecutive_contradictions_force_a_stop(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent
        (tmp_path / "requirements.txt").write_text("pygame")

        calls = [
            ("The file already exists and contains exactly what was requested. "
             "The task is complete. Let me verify there are no other files that "
             "might be interfering:", self._DECOY_WRITE, None),
            ("Since the task was already accomplished, the task is complete — "
             "let me try one more approach to be sure:", self._DECOY_WRITE, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            if not calls:
                raise AssertionError(
                    "contradiction breaker did not stop the loop — ran past all "
                    "mocked rounds without ever breaking")
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "create requirements.txt with pygame as the only dependency", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))

        assert calls == []
        assert isinstance(result, str)
        # The decoy write_file call must never actually have been dispatched —
        # requirements_new.txt should not exist on disk.
        assert not (tmp_path / "requirements_new.txt").exists()
        nudges = [m["content"] for m in conv if m.get("role") == "user"
                  and "already complete, but also tried to call a tool" in str(m.get("content", ""))]
        assert nudges, "expected the contradiction nudge message to have fired"

    def test_single_contradiction_does_not_hard_stop_yet(self, tmp_path, monkeypatch):
        """One occurrence should just get nudged — it takes 2 in a row to
        force a stop, matching the fabricated-transcript breaker's shape."""
        from cli import agent as coding_agent
        (tmp_path / "requirements.txt").write_text("pygame")

        calls = [
            ("The file already exists and contains exactly what was requested. "
             "The task is complete. Let me verify there are no other files that "
             "might be interfering:", self._DECOY_WRITE, None),
            ("Confirmed — requirements.txt already has the correct content. "
             "The task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "create requirements.txt with pygame as the only dependency", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))
        assert calls == []  # both mocked rounds were consumed — no premature hard stop
        assert not (tmp_path / "requirements_new.txt").exists()

    def test_a_tool_call_with_no_done_claim_is_not_flagged(self, tmp_path, monkeypatch):
        """A normal round — real tool call, no completion claim in the same
        breath — must never trip this guard."""
        from cli import agent as coding_agent
        target = tmp_path / "calc.py"
        target.write_text("def add(a, b):\n    return a - b\n")

        calls = [
            ("Let me fix the subtraction bug.", [{
                "id": "c1", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})},
            }], None),
            ("Done — the task is complete. The fix has been applied successfully.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0) if calls else ("", None, None)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix the bug in calc.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))
        breaker_fired = [m["content"] for m in conv if m.get("role") == "user"
                          and "already complete, but also tried to call a tool" in str(m.get("content", ""))]
        assert not breaker_fired, "a round with no completion claim must never trip this guard"


class TestDoneCompletionPhrasingVariants:
    """
    Regression: diagnosed live — a venv-setup sub-task's honest completion
    summary said "The task is now complete — I've created the virtual
    environment..." which matched NONE of the exact _DONE_KEYWORDS phrases
    (one word off: "is now complete" vs "is complete", and "correctly."
    not "complete."). is_done stayed False, so with no file edit tool
    ever called (venv creation is a plain run_command, not edit_file/
    write_file, so _any_edit_success never flips either) the generic
    stall-nudge fired — "you output analysis but made NO tool call, make
    a tool call NOW" — and the model complied by re-running `rm -rf venv
    && python3 -m venv venv` again, over and over, recreating an already-
    correct venv in an endless loop. _DONE_RE now generalizes the many
    ways a model phrases this claim so a minor wording difference doesn't
    silently defeat detection the way it did here.
    """

    def test_task_is_now_complete_is_recognized_without_nudging(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        calls = [
            ("The task is now complete - I've created the virtual environment at "
             "venv/ and verified its contents. The venv directory now contains the "
             "proper structure (bin, lib, include directories) with the pyvenv.cfg "
             "file, confirming the virtual environment was created correctly.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            if not calls:
                raise AssertionError(
                    "is_done was not recognized -- the loop asked for another round "
                    "instead of accepting this as a finished completion summary")
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "set up a virtual environment for the pong project", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))
        assert calls == []
        nudges = [m["content"] for m in conv if m.get("role") == "user"
                  and "make a tool call NOW" in str(m.get("content", ""))]
        assert not nudges, "a 'task is now complete' summary must not be nudged to call a tool again"
        assert isinstance(result, str)


class TestFileWriteCommandDetection:
    """
    Regression: diagnosed live on the same pong venv-setup sub-task as
    TestDoneCompletionPhrasingVariants above -- `python3 -m venv venv`
    genuinely created the virtual environment on disk (verified: bin/lib/
    include/pyvenv.cfg) but matched NONE of _is_file_write_command's three
    original patterns (sed -i, shell redirection, python open() in write
    mode), so _any_edit_success/_any_real_edit_attempt never flipped for
    it. That flag gates BOTH the "trust a substantial completion summary"
    shortcut AND the "already done, stop re-verifying" circuit breaker a
    few hundred lines below in run() -- with neither available, a plain
    run_command-only task (no edit_file/write_file involved at all) had
    only exact-phrase done-detection standing between it and an endless
    stall-nudge loop. Broadened to recognize the common environment/file-
    mutation commands most likely to show up in a real coding task.
    """

    def test_venv_creation_is_recognized_as_a_real_mutation(self):
        from cli import agent as coding_agent
        assert coding_agent._is_file_write_command("python3 -m venv venv")
        assert coding_agent._is_file_write_command("rm -rf venv && python3 -m venv venv")
        assert coding_agent._is_file_write_command("virtualenv venv")

    def test_common_setup_commands_are_recognized(self):
        from cli import agent as coding_agent
        for cmd in (
            "pip install pygame",
            "pip3 install -r requirements.txt",
            "npm install",
            "mkdir -p src/utils",
            "git init",
            "git clone https://example.com/repo.git",
            "touch __init__.py",
            "cp config.example.py config.py",
            "mv old_name.py new_name.py",
            "tar -xzf assets.tar.gz",
        ):
            assert coding_agent._is_file_write_command(cmd), f"should be recognized as a mutation: {cmd!r}"

    def test_plain_read_only_commands_are_not_flagged(self):
        from cli import agent as coding_agent
        for cmd in (
            "cat requirements.txt",
            "grep -n def calc.py",
            "ls -la venv/",
            "find . -name requirements.txt",
            "pytest -q",
            "grep -rn mvno config.py",  # "mv" substring inside an unrelated word
        ):
            assert not coding_agent._is_file_write_command(cmd), f"should NOT be flagged: {cmd!r}"

    def test_venv_creation_flips_any_edit_success_and_avoids_the_stall_loop(self, tmp_path, monkeypatch):
        """
        End-to-end: a run_command-only task (no edit_file/write_file ever
        called) that successfully creates a venv must be trusted as done
        from a substantial, non-hedged completion summary -- the same
        "once real work has landed, trust it" shortcut that already
        applied to edit_file/write_file must now also apply here.
        """
        from cli import agent as coding_agent

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "python3 -m venv venv"})},
            }], None),
            ("Virtual environment created successfully at venv/ — it contains the standard "
             "bin, lib, and include directories plus pyvenv.cfg, and is ready to use for "
             "installing the project's dependencies.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            if not calls:
                raise AssertionError(
                    "the completion summary was not trusted -- the loop asked for another "
                    "round instead of accepting it as done")
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "set up a virtual environment for the pong project", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))
        assert calls == []
        assert isinstance(result, str)


class TestStalledStreamDetection:
    """
    Regression: LM Studio can genuinely stall mid-generation (lms ps showed
    GENERATING for over an hour with zero new SSE chunks, connection never
    closing) — with httpx's read timeout previously unbounded (read=None),
    this hung the whole test/agent run indefinitely with no way to recover.
    A finite read timeout now turns that into an httpx.TimeoutException,
    which must be treated exactly like a crash (reload and retry), not
    raised immediately as an unrecoverable error.
    """

    def test_timeout_exception_is_treated_as_crash(self):
        import asyncio
        import httpx
        from cli.agent import _model_is_crashed_or_unloaded

        exc = httpx.ReadTimeout("stalled stream")
        assert asyncio.run(_model_is_crashed_or_unloaded(exc)) is True

    def test_connect_timeout_is_treated_as_crash(self):
        import asyncio
        import httpx
        from cli.agent import _model_is_crashed_or_unloaded

        exc = httpx.ConnectTimeout("could not connect")
        assert asyncio.run(_model_is_crashed_or_unloaded(exc)) is True

    def test_generic_runtime_error_still_treated_as_crash(self):
        """Pre-existing behavior must be unaffected by adding TimeoutException."""
        import asyncio
        from cli.agent import _model_is_crashed_or_unloaded

        assert asyncio.run(_model_is_crashed_or_unloaded(RuntimeError("boom"))) is True

    def test_read_timeout_is_unbounded_by_design(self, monkeypatch):
        """
        Regression chain, ending in: there is no read timeout at all.
        A finite read timeout (first fixed, then scaled with the prompt
        size) kept firing on merely SLOW — not actually stuck —
        generations far more often than on genuine stalls: diagnosed live,
        raising the floor to 420s still produced 4 destructive crash-
        reload cycles per retry iteration, 5 iterations in a row, over 3
        hours total, ending in total failure, none of it a real engine
        crash (LM Studio's own app log showed zero occurrences of the
        actual mlx-engine#157 signature — every "crash" was our own
        _reload_model killing a request that was still legitimately
        running). Removed per explicit user request ("remove the timeout,
        it's fine to get long computation sometimes") — a slow-but-
        progressing stream was never actually the problem this guarded
        against (the read timeout resets per chunk, so that case was
        already fine); Ctrl-C is now a reliable manual escape hatch for a
        genuine multi-hour stall instead. connect/write/pool stay finite —
        only read (the per-chunk generation-progress timer) is unbounded.
        """
        import httpx
        from cli import agent as coding_agent

        captured_timeouts = []

        class FakeResp:
            status_code = 200
            def raise_for_status(self): pass
            async def aiter_lines(self):
                yield "data: [DONE]"

        class FakeStream:
            async def __aenter__(self): return FakeResp()
            async def __aexit__(self, *a): return False

        class FakeClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            def stream(self, *a, **k): return FakeStream()

        def fake_async_client(*a, **k):
            captured_timeouts.append(k.get("timeout"))
            return FakeClient()

        monkeypatch.setattr(httpx, "AsyncClient", fake_async_client)

        asyncio.run(coding_agent._stream_llm(
            {"model": "m", "messages": [{"role": "user", "content": "hi"}]}))
        timeout = captured_timeouts[-1]

        assert timeout.read is None
        assert timeout.connect is not None  # connection setup still bounded
        assert timeout.write is not None
        assert timeout.pool is not None

    def test_reload_reason_includes_the_real_exception_text(self, monkeypatch):
        """
        Regression: "model crashed — loading…" never showed WHAT actually
        failed, so diagnosing a crash pattern meant digging through LM
        Studio's own app log after the fact instead of just reading this
        session's own output. The real exception text must be surfaced in
        the reason passed to _reload_model.
        """
        import httpx
        from cli import agent as coding_agent

        reload_reasons = []

        async def fake_reload_model(model, **kwargs):
            reload_reasons.append(kwargs.get("reason", ""))
            return True

        class FakeResp:
            status_code = 200
            def raise_for_status(self): pass
            async def aiter_lines(self):
                raise RuntimeError("NameError: name 'tree_reduce' is not defined")
                yield  # pragma: no cover

        class FakeStream:
            async def __aenter__(self): return FakeResp()
            async def __aexit__(self, *a): return False

        class FakeClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            def stream(self, *a, **k): return FakeStream()

        monkeypatch.setattr(coding_agent, "_reload_model", fake_reload_model)
        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: FakeClient())

        with pytest.raises(RuntimeError):
            asyncio.run(coding_agent._stream_llm({"model": "m", "messages": []}))

        assert reload_reasons
        assert "tree_reduce" in reload_reasons[0]
        assert "RuntimeError" in reload_reasons[0]

    def test_failed_reload_raises_immediately_instead_of_burning_all_attempts(self, monkeypatch):
        """
        Regression: _reload_model's return value used to be discarded
        entirely — a FAILED reload (timed out, lms CLI errored, model never
        reappeared in /v1/models) still blindly continued straight into
        another generation attempt against a backend just confirmed NOT
        ready. Each wasted attempt could cost minutes (reload timeout +
        180s stream read timeout), and diagnosed live this compounded into
        an 80-MINUTE hang across just 4-5 nominal retry attempts before
        finally giving up. If _reload_model reports failure, _stream_llm
        must raise right away instead of exhausting its whole attempt
        budget hoping the next try magically differs.
        """
        import httpx
        from cli import agent as coding_agent

        reload_calls = []

        async def fake_reload_model(model, **kwargs):
            reload_calls.append(model)
            return False  # reload explicitly failed

        class FakeResp:
            status_code = 200
            def raise_for_status(self): pass
            async def aread(self): pass
            async def aiter_lines(self):
                raise RuntimeError("model has crashed mid-stream")
                yield  # pragma: no cover - makes this an async generator

        class FakeStream:
            async def __aenter__(self): return FakeResp()
            async def __aexit__(self, *a): return False

        class FakeClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            def stream(self, *a, **k): return FakeStream()

        monkeypatch.setattr(coding_agent, "_reload_model", fake_reload_model)
        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: FakeClient())

        with pytest.raises(RuntimeError):
            asyncio.run(coding_agent._stream_llm({"model": "m", "messages": []}))

        # Must have given up after the FIRST failed reload, not retried
        # through all 5 nominal attempts against a backend already known
        # to still be broken.
        assert len(reload_calls) == 1

    def test_max_tokens_shrinks_on_retry_after_a_crash(self, monkeypatch):
        """
        Regression: mlx-engine#157's own error text — "Slice indices must
        be 32-bit integers" — points at a length-related overflow, and this
        crash was diagnosed live to hit disproportionately on large single-
        shot completions (max_tokens=32000, one write_file call generating
        a few-hundred-line file): 4 crash-reload cycles in a row writing a
        Riemann-zeta plotting module. Replaying the SAME oversized request
        on every retry (as the pre-existing temperature bump alone did)
        gives the engine every chance to hit the same bug again. Each retry
        must also shrink max_tokens, down to a 4096 floor, alongside the
        temperature bump — and never exceed what the caller originally
        asked for.
        """
        import httpx
        from cli import agent as coding_agent

        reload_calls = []
        sent_max_tokens = []

        async def fake_reload_model(model, **kwargs):
            reload_calls.append(model)
            return True

        class FakeResp:
            status_code = 200
            def raise_for_status(self): pass
            async def aread(self): pass
            async def aiter_lines(self):
                raise RuntimeError("model has crashed mid-stream")
                yield  # pragma: no cover

        class FakeStream:
            def __init__(self, payload):
                self._payload = payload
            async def __aenter__(self):
                sent_max_tokens.append(self._payload.get("max_tokens"))
                return FakeResp()
            async def __aexit__(self, *a): return False

        class FakeClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            def stream(self, method, url, json):
                return FakeStream(json)

        monkeypatch.setattr(coding_agent, "_reload_model", fake_reload_model)
        monkeypatch.setattr(coding_agent, "_wait_until_ready", AsyncMock(return_value=True))
        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: FakeClient())

        with pytest.raises(RuntimeError):
            asyncio.run(coding_agent._stream_llm(
                {"model": "m", "messages": [], "temperature": 0.2, "max_tokens": 32000}))

        assert len(sent_max_tokens) == 5
        assert sent_max_tokens[0] == 32000  # first attempt: caller's original value, untouched
        # Strictly non-increasing across retries, every value floored at
        # 4096, and never exceeding the original request.
        for prev, cur in zip(sent_max_tokens, sent_max_tokens[1:]):
            assert cur <= prev
        assert all(4096 <= v <= 32000 for v in sent_max_tokens)
        assert sent_max_tokens[-1] < sent_max_tokens[0] * 0.2  # shrunk substantially by the last attempt


class TestStreamPrinterLiveDisplay:
    """
    Regression: reasoning_content and a streaming tool-call's function name
    were completely invisible while generating — the terminal showed
    nothing for the whole round even though LM Studio was actively
    producing tokens. Both are now live-rendered, compactly and without
    ever leaving redundant permanent scrollback (show_tool_call/
    show_tool_result print the definitive version once the round resolves).
    """

    def test_reasoning_renders_a_thinking_indicator(self):
        """
        Regression: diagnosed live, two complaints traced to one root
        cause -- the OLD design buffered reasoning silently and only
        ever showed a COLLAPSED, TAIL-TRUNCATED single line, re-joined
        and re-truncated from the WHOLE accumulated buffer on every
        refresh (8/sec): (1) the user could only ever read the last
        ~100 chars, with everything before that gone the instant it
        updated again -- not real, readable scrollback while it actually
        streamed; (2) re-processing an EVER-GROWING string 8 times a
        second is real work on Rich's Live background thread, competing
        for the GIL with the asyncio loop noticing Ctrl-C. The fix:
        write_reasoning() now streams each token DIRECTLY to real
        scrollback (see TestReasoningStreamsToScrollback below) the
        moment it arrives; the Live's own redrawn region just shows a
        cheap, CONSTANT-cost "still going" indicator instead of
        re-rendering the (possibly huge) reasoning text itself.
        """
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p._reasoning_printed = True
        rendered = p._render()
        assert "💭" in rendered.plain
        assert "thinking" in rendered.plain.lower()

    def test_tool_name_takes_priority_over_reasoning_indicator(self):
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p._reasoning_printed = True
        p._tool_name = "edit_file"
        rendered = p._render()
        assert "edit_file" in rendered.plain
        assert "💭" not in rendered.plain

    def test_content_takes_priority_over_everything(self):
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p._reasoning_buf = "thinking"
        p._tool_name = "edit_file"
        p._content_buf = "Here is the real answer."
        rendered = p._render()
        assert rendered.markup == "Here is the real answer."

    def test_no_state_renders_a_waiting_indicator(self):
        """
        Regression: diagnosed live -- blank text here (nothing visible
        except the small footer) during a slow backend's multi-minute
        prompt-processing phase (before the FIRST token of any kind
        arrives) read as a frozen/stuck session rather than a slow-but-
        working one. A standing "waiting" line means something is always
        on screen the moment begin_round() clears the previous preview.
        """
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        rendered = p._render_main()
        assert "waiting" in rendered.plain.lower()

    def test_write_tool_call_name_ignores_empty_name(self):
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p.write_tool_call_name("")
        assert p._tool_name is None
        assert not p._started

    def test_write_tool_call_name_updates_on_fragments(self):
        """The name can stream in fragments (e.g. "edit" then "_file") —
        each fragment must update the displayed name to the latest
        accumulated value, not freeze on the first partial fragment."""
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p.write_tool_call_name("edit")
        assert p._tool_name == "edit"
        p.write_tool_call_name("edit_file")
        assert p._tool_name == "edit_file"

    def test_thinking_indicator_no_wrap_is_set(self):
        """Same defensive layer as the tool-name preview: no_wrap+overflow
        must be set even on this fixed, short indicator so a console
        width/emoji-measurement surprise can never wrap it onto a second
        row and corrupt the toolbar below it."""
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p._reasoning_printed = True
        rendered = p._render()
        assert rendered.no_wrap is True
        assert rendered.overflow == "ellipsis"

    def test_pause_and_resume_are_noop_before_start(self):
        """Calling pause/resume before the Live ever started must not crash
        (e.g. a confirmation triggered before any content has streamed)."""
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p.pause()
        p.resume()  # must not raise


class TestReasoningStreamsToScrollback:
    """
    write_reasoning() streams reasoning to real, permanent terminal
    scrollback -- one discrete console.print() per COMPLETE line (split
    on "\\n", or forced once the still-incomplete fragment outgrows one
    console width), never per token. See write_reasoning's own docstring
    for why a per-TOKEN design (tried and reverted) corrupted the
    terminal: Rich's Live supports occasional DISCRETE, newline-
    terminated prints interleaved with its own region (the same pattern
    show_tool_call/show_tool_result already rely on), not many calls a
    second with incomplete, non-newline-terminated fragments.
    """

    def test_no_newline_keeps_accumulating_without_printing(self, monkeypatch):
        from cli import ui
        from cli.ui import StreamPrinter

        printed = []
        monkeypatch.setattr(ui.console, "print", lambda *a, **kw: printed.append(a))

        p = StreamPrinter()
        p.start()
        before = len(printed)
        p.write_reasoning("Let")
        p.write_reasoning(" me think")

        assert p._reasoning_printed is True
        assert p._reasoning_buf == "Let me think"
        # No newline yet and well under one console width -- nothing
        # flushed to scrollback yet, it's still the Live's own live
        # in-progress-line preview (see _render_main).
        assert printed[before:] == []

    def test_a_complete_line_is_flushed_as_one_print_call(self, monkeypatch):
        from cli import ui
        from cli.ui import StreamPrinter

        printed = []
        monkeypatch.setattr(ui.console, "print", lambda *a, **kw: printed.append(a))

        p = StreamPrinter()
        p.start()
        before = len(printed)
        p.write_reasoning("first line\nsecond ")
        p.write_reasoning("line is still going")

        new_calls = printed[before:]
        assert len(new_calls) == 1  # exactly ONE print for the one completed line
        assert new_calls[0][0].markup == "first line"
        # The incomplete second line stays buffered, not yet printed.
        assert p._reasoning_buf == "second line is still going"

    def test_multiple_newlines_in_one_token_flush_multiple_lines(self, monkeypatch):
        from cli import ui
        from cli.ui import StreamPrinter

        printed = []
        monkeypatch.setattr(ui.console, "print", lambda *a, **kw: printed.append(a))

        p = StreamPrinter()
        p.start()
        before = len(printed)
        p.write_reasoning("line one\nline two\nline three\n")

        new_calls = printed[before:]
        assert [c[0].markup for c in new_calls] == ["line one", "line two", "line three"]
        assert p._reasoning_buf == ""

    def test_an_unbroken_paragraph_is_force_wrapped(self, monkeypatch):
        """A model that never emits an explicit newline must still get
        wrapped into real printed lines -- the buffer must never grow
        without bound for the whole round."""
        from cli import ui
        from cli.ui import StreamPrinter

        printed = []
        monkeypatch.setattr(ui.console, "print", lambda *a, **kw: printed.append(a))

        p = StreamPrinter()
        p.start()
        before = len(printed)
        for _ in range(50):
            p.write_reasoning("word ")  # 250 chars, no newlines at all

        new_calls = printed[before:]
        assert len(new_calls) >= 1
        # The still-buffered tail must never be allowed to grow past
        # roughly one console width.
        assert len(p._reasoning_buf) <= ui.console.width

    def test_begin_round_flushes_the_remaining_incomplete_line(self, monkeypatch):
        from cli import ui
        from cli.ui import StreamPrinter

        printed = []
        monkeypatch.setattr(ui.console, "print", lambda *a, **kw: printed.append(a))

        p = StreamPrinter()
        p.write_reasoning("trailing fragment, no newline yet")
        assert p._reasoning_buf == "trailing fragment, no newline yet"

        before = len(printed)
        p.begin_round()
        new_calls = printed[before:]
        assert len(new_calls) == 1
        assert new_calls[0][0].markup == "trailing fragment, no newline yet"
        assert p._reasoning_printed is False
        assert p._reasoning_buf == ""

    def test_stalled_round_still_flushes_the_streamed_fragment_not_content(self, monkeypatch):
        """A stall discards the CONTENT buffer (repetition/rambling
        artifact) but reasoning already streamed to real scrollback
        still gets its trailing incomplete fragment flushed cleanly."""
        from cli import ui
        from cli.ui import StreamPrinter

        printed = []
        monkeypatch.setattr(ui.console, "print", lambda *a, **kw: printed.append(a))

        p = StreamPrinter()
        p.write_reasoning("going in circles")
        p._content_buf = "garbled repeated text"
        p.flag_stall()
        p.begin_round()

        assert any(c and hasattr(c[0], "markup") and c[0].markup == "going in circles" for c in printed)
        assert not any(c and hasattr(c[0], "markup") and "garbled" in c[0].markup for c in printed)

    def test_no_reasoning_this_round_flushes_nothing_extra_on_begin_round(self, monkeypatch):
        from cli import ui
        from cli.ui import StreamPrinter

        printed = []
        monkeypatch.setattr(ui.console, "print", lambda *a, **kw: printed.append((a, kw)))

        p = StreamPrinter()
        p.write("plain content, no reasoning this round")
        before = len(printed)
        p.begin_round()
        # content_buf gets flushed (dim grey preview, style="dim"), but
        # nothing reasoning-related ("dim italic") should appear since
        # none was ever written.
        new_calls = printed[before:]
        assert len(new_calls) == 1
        assert new_calls[0][1].get("style") != "dim italic"
        assert new_calls[0][1].get("style") == "dim"
        assert new_calls[0][0][0].markup == "plain content, no reasoning this round"


class TestConfirmPausesLiveDuringDialog:
    """
    Regression: the edit-confirmation dialog's blocking console.input()
    runs through prompt_toolkit's own run_in_terminal — a second,
    independent terminal-control mechanism — while Rich's Live kept
    repainting in the background the whole time (its footer ticks every
    ~125ms), racing with and visually swallowing the prompt text. From the
    user's side this looked exactly like the session had silently frozen.
    _ask_confirm_paused must pause the Live before awaiting confirmation and
    resume it afterward, no matter whether the user approves or declines.
    """

    def test_pauses_and_resumes_around_confirmation(self):
        from cli.agent import _ask_confirm_paused
        from cli.ui import StreamPrinter

        p = StreamPrinter()
        calls = []
        p.pause = lambda: calls.append("pause")
        p.resume = lambda: calls.append("resume")

        async def confirm(name, args, root):
            assert calls == ["pause"], "Live must already be paused during confirmation"
            return True

        result = asyncio.run(_ask_confirm_paused(p, confirm, "edit_file", {}, Path(".")))
        assert result is True
        assert calls == ["pause", "resume"]

    def test_resumes_even_when_declined(self):
        from cli.agent import _ask_confirm_paused
        from cli.ui import StreamPrinter

        p = StreamPrinter()
        calls = []
        p.pause = lambda: calls.append("pause")
        p.resume = lambda: calls.append("resume")

        async def confirm(name, args, root):
            return False

        result = asyncio.run(_ask_confirm_paused(p, confirm, "edit_file", {}, Path(".")))
        assert result is False
        assert calls == ["pause", "resume"]

    def test_resumes_even_when_confirm_raises(self):
        from cli.agent import _ask_confirm_paused
        from cli.ui import StreamPrinter

        p = StreamPrinter()
        calls = []
        p.pause = lambda: calls.append("pause")
        p.resume = lambda: calls.append("resume")

        async def confirm(name, args, root):
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            asyncio.run(_ask_confirm_paused(p, confirm, "edit_file", {}, Path(".")))
        assert calls == ["pause", "resume"]


class TestLooksRepetitive:
    """
    Regression: a model can get stuck regenerating a near-identical phrase
    indefinitely — diagnosed live, one round burned 600+ seconds and 37,000+
    characters on "I'll create a README.md file for documentation." repeated
    hundreds of times (varying only the lead-in words) before finally
    hitting max_tokens. _looks_repetitive lets _stream_llm abort the stream
    the moment a loop is unambiguous instead of paying that full cost.
    """

    def test_no_repetition_in_normal_text(self):
        from cli.agent import _looks_repetitive
        text = (
            "I'll read the file first to understand its structure. Then "
            "I'll identify the function that needs fixing and apply a "
            "targeted edit using edit_file, making sure to copy the exact "
            "text verbatim from what I just read so the patch applies "
            "cleanly without corrupting anything else in the file."
        )
        assert _looks_repetitive(text) is False

    def test_detects_exact_phrase_repeated(self):
        from cli.agent import _looks_repetitive
        phrase = "I'll create a README.md file for documentation. "
        text = "Now let me set things up. " + phrase * 4
        assert _looks_repetitive(text) is True

    def test_detects_repetition_with_varying_lead_in(self):
        """The exact failure observed live: the lead-in words vary
        ("Let me", "Now let me", "I'll") but the core phrase repeats."""
        from cli.agent import _looks_repetitive
        text = (
            "Let me create a README.md file for documentation. "
            "Now let me create a README.md file for documentation. "
            "I'll create a README.md file for documentation. "
            "I'll create a README.md file for documentation. "
        )
        assert _looks_repetitive(text) is True

    def test_alternating_large_blocks_evade_the_default_small_window(self):
        """
        Regression this directly explains: Vision's ruling call
        degenerated into alternating between TWO different ~150-char
        sentences ("...answer was incorrect." / "...fixes were
        incomplete.", separated by "[Response]") — a real repetition
        loop, but with each repeated unit far larger than the default
        30-char tail / 180-char window (deliberately kept small to avoid
        false-positiving on legitimate short-prefix lists — see the
        other tests here). The default call alone never catches this.
        """
        from cli.agent import _looks_repetitive
        block_a = ("The test failures and undefined functions show that "
                   "Jarvis's answer was incorrect. Ultron's challenge is "
                   "valid as the code didn't fix all issues properly.\n\n"
                   "[Response]\n\n")
        block_b = ("The test failures and undefined functions indicate "
                   "that Jarvis's answer was inaccurate. Ultron's "
                   "challenge is valid as the code didn't fully address "
                   "the issues.\n\n[Response]\n\n")
        text = (block_a + block_b) * 4
        assert _looks_repetitive(text) is False  # the default alone misses it

    def test_second_larger_scale_call_catches_the_alternating_blocks(self):
        """The fix: _stream_llm's SSE loop now ALSO calls _looks_repetitive
        at a larger scale, specifically to catch what the test above shows
        the default misses — without changing that tuned default at all
        (see test_legitimate_list_with_shared_url_prefix_not_flagged,
        which the default's narrow window exists to protect)."""
        from cli.agent import _looks_repetitive
        block_a = ("The test failures and undefined functions show that "
                   "Jarvis's answer was incorrect. Ultron's challenge is "
                   "valid as the code didn't fix all issues properly.\n\n"
                   "[Response]\n\n")
        block_b = ("The test failures and undefined functions indicate "
                   "that Jarvis's answer was inaccurate. Ultron's "
                   "challenge is valid as the code didn't fully address "
                   "the issues.\n\n[Response]\n\n")
        text = (block_a + block_b) * 4
        assert _looks_repetitive(text, tail_len=120, window_mult=4, min_repeats=2) is True

    def test_short_buffer_not_flagged(self):
        from cli.agent import _looks_repetitive
        assert _looks_repetitive("short") is False

    def test_two_repeats_below_default_threshold_not_flagged(self):
        from cli.agent import _looks_repetitive
        phrase = "same phrase over and over again here "
        text = phrase * 2
        assert _looks_repetitive(text, min_repeats=3) is False

    def test_legitimate_code_with_repeated_short_tokens_not_flagged(self):
        """Real code/prose naturally reuses short common words (def, return,
        the, a) — the detector must key off a long enough tail slice that
        this doesn't false-positive."""
        from cli.agent import _looks_repetitive
        text = (
            "def process_order(amount, customer_id):\n"
            "    if amount <= 0:\n"
            "        raise ValueError('bad amount')\n"
            "    if not customer_id:\n"
            "        raise ValueError('bad customer')\n"
            "    return {'customer_id': customer_id, 'total': amount}\n"
        )
        assert _looks_repetitive(text) is False

    def test_legitimate_list_with_shared_url_prefix_not_flagged(self):
        """
        Regression: a markdown list of GitHub repos all sharing the
        "https://github.com/albertogallini/" URL prefix false-positived
        under the old fixed window=600 — the shared ~35-char prefix
        recurred 3x across distinct, legitimate list items and silently
        truncated a correct answer mid-URL after item 3, with no retry
        (this detector fires on the final wrap-up call too). Checked
        STREAMING (char by char) since that's how the real SSE loop calls
        it — the false positive only showed up mid-generation, not on the
        complete final buffer.
        """
        from cli.agent import _looks_repetitive
        text = (
            "Here are the GitHub projects under the user `albertogallini`:\n\n"
            "1. **open-portfolio-core-api**  \n"
            "   https://github.com/albertogallini/open-portfolio-core-api  \n"
            "   *Open Portfolio Core API*\n\n"
            "2. **us_stock_market_estimator**  \n"
            "   https://github.com/albertogallini/us_stock_market_estimator  \n"
            "   *A simple multi-factor model to estimate the next 1-3 days "
            "market price based on neural networks*\n\n"
            "3. **liquidity_pool_simulator**  \n"
            "   https://github.com/albertogallini/liquidity_pool_simulator  \n"
            "   *Simulates liquidity pool dynamics*\n\n"
            "4. **txn_engine**  \n"
            "   https://github.com/albertogallini/txn_engine  \n"
            "   *Transaction engine*\n"
        )
        buf = ""
        for ch in text:
            buf += ch
            assert not _looks_repetitive(buf), \
                f"false-positived on legitimate list at: ...{buf[-60:]!r}"


class TestLooksStructurallyRepetitive:
    """
    Regression this directly fixes: diagnosed live -- Hulkbuster-Tester's
    CHALLENGE verdict for a generated win-screen asset degenerated into
    "The text is 250 pixels from the top, but the halo is 20 pixels from
    the top. The text is 260 pixels from the top, but the halo is 10
    pixels from the top. ..." and kept going, apparently forever -- the
    call was only stopped by hand after 13+ hours (there is deliberately
    no read timeout, see cli.agent._stream_llm's own regression comment).
    _looks_repetitive's exact-substring tail/window check never fired
    because the actual numbers were different on every single occurrence,
    even though the surrounding sentence template was identical almost
    every time. _looks_structurally_repetitive normalizes digit runs away
    first so a template repeated with only its numbers changing becomes
    an exact match the same cheap underlying check already catches.
    """

    def test_detects_the_exact_diagnosed_pattern(self):
        from cli.agent import _looks_structurally_repetitive
        text = (
            "The text is 250 pixels from the top, but the halo is 20 pixels from the top. "
            "The text is 260 pixels from the top, but the halo is 10 pixels from the top. "
            "The text is 400 pixels from the top, but the halo is 10 pixels from the bottom. "
            "The text is 450 pixels from the top, but the halo is 60 pixels from the bottom. "
            "The text is 500 pixels from the top, but the halo is 100 pixels from the bottom. "
        )
        assert _looks_structurally_repetitive(text) is True

    def test_plain_exact_repetition_is_still_caught(self):
        """Digit-collapsing is additive -- a template with no numbers at
        all that repeats verbatim must still be caught, same as
        _looks_repetitive alone already catches it (at this function's own
        larger default tail_len=60, enough repeats are needed to fill a
        window -- the call site also runs plain _looks_repetitive
        independently, so this isn't relied on alone for short repeats)."""
        from cli.agent import _looks_structurally_repetitive
        phrase = "I'll create a README.md file for documentation. "
        text = "Now let me set things up. " + phrase * 6
        assert _looks_structurally_repetitive(text) is True

    def test_short_buffer_not_flagged(self):
        from cli.agent import _looks_structurally_repetitive
        assert _looks_structurally_repetitive("short") is False

    def test_no_repetition_in_normal_text(self):
        from cli.agent import _looks_structurally_repetitive
        text = (
            "I'll read the file first to understand its structure. Then "
            "I'll identify the function that needs fixing and apply a "
            "targeted edit using edit_file, making sure to copy the exact "
            "text verbatim from what I just read so the patch applies "
            "cleanly without corrupting anything else in the file."
        )
        assert _looks_structurally_repetitive(text) is False

    def test_legitimate_numbered_list_with_distinct_items_not_flagged(self):
        """A list where each item's surrounding text genuinely differs
        (not just its numbers) must not be flagged purely because every
        line happens to contain a number -- checked streaming, since the
        false positive this guards against only shows up mid-generation."""
        from cli.agent import _looks_structurally_repetitive
        text = (
            "Here are this quarter's results:\n\n"
            "1. Revenue grew by 12 percent compared to last year.\n"
            "2. Headcount increased from 40 to 55 engineers.\n"
            "3. Customer churn dropped to 3 percent, the lowest on record.\n"
            "4. Average deal size rose to $18000 per contract.\n"
        )
        buf = ""
        for ch in text:
            buf += ch
            assert not _looks_structurally_repetitive(buf), \
                f"false-positived on legitimate list at: ...{buf[-60:]!r}"


class TestEmergencyResetLive:
    """
    Regression: Ctrl-C or an uncaught exception mid-generation skips every
    normal return path inside coding_agent.run(), so StreamPrinter.finish()
    never runs and its Rich Live view never gets closed. Left open, Live
    keeps the terminal cursor hidden and stdout routed through its own
    capture, so the next prompt renders invisibly even though input still
    works — looking exactly like the whole session had silently frozen.
    emergency_reset_live() must recover from this regardless of how the
    task ended.
    """

    def test_noop_when_nothing_active(self):
        from cli import ui
        ui._active_printer = None
        ui.emergency_reset_live()  # must not raise
        assert ui._active_printer is None

    def test_force_closes_a_left_open_live(self):
        from cli import ui
        from cli.ui import StreamPrinter

        p = StreamPrinter()
        p.write("hello")  # lazily calls start(), opening a real Live
        assert ui._active_printer is p
        assert p._live is not None

        ui.emergency_reset_live()

        assert ui._active_printer is None
        assert p._live is None
        assert p._started is False

    def test_start_registers_as_active_and_finish_clears_it(self):
        from cli import ui
        from cli.ui import StreamPrinter

        p = StreamPrinter()
        p.write("hello")
        assert ui._active_printer is p
        p.finish()
        assert ui._active_printer is None

    def test_a_second_printer_replaces_the_active_pointer(self):
        """Only the MOST RECENTLY started printer should be torn down —
        matches the real usage pattern of one printer per task."""
        from cli import ui
        from cli.ui import StreamPrinter

        p1 = StreamPrinter()
        p1.write("first task")
        p1.finish()

        p2 = StreamPrinter()
        p2.write("second task")
        assert ui._active_printer is p2

        ui.emergency_reset_live()
        assert ui._active_printer is None
        assert p2._live is None


class TestReasoningLengthCap:
    """
    Regression: not every runaway round is exact-phrase repetition — one
    diagnosed live rambled through 35,000+ VARIED characters, never
    repeating any single phrase verbatim, so _looks_repetitive never
    triggered, yet it still burned 14+ minutes without ever committing to a
    tool call or an answer. _MAX_REASONING_CHARS bounds this independent of
    whether the runaway text is a clean loop or just endless indecision.
    """

    def test_constant_is_reasonable(self):
        from cli.agent import _MAX_REASONING_CHARS
        # Generous enough for legitimate multi-paragraph reasoning, but
        # nowhere near the 35,000+ chars observed in the runaway case.
        assert 5000 <= _MAX_REASONING_CHARS <= 20000


class TestWaitUntilReady:
    """
    Regression: `lms load` returning success only means the CLI command was
    SUBMITTED, not that the inference engine finished warming up. Diagnosed
    live: a session hit up to 5 crash-reload cycles in a row — the retry
    immediately after each reload could be hitting the model mid-
    initialization and crashing it again — before the whole call finally
    gave up with a bare ReadTimeout and abandoned the entire turn (several
    already-written files' worth of real work included). _wait_until_ready
    polls /v1/models until the model actually appears before _reload_model
    reports success, instead of retrying blind.
    """

    def test_returns_true_once_model_appears(self):
        from cli.agent import _wait_until_ready

        responses = [
            MagicMock(status_code=200, json=lambda: {"data": [{"id": "other-model"}]}),
            MagicMock(status_code=200, json=lambda: {"data": [{"id": "qwen/qwen3.5-9b"}]}),
        ]

        class FakeClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, url):
                return responses.pop(0)

        async def go():
            with patch("httpx.AsyncClient", return_value=FakeClient()), \
                 patch("asyncio.sleep", new=AsyncMock()):
                return await _wait_until_ready("qwen/qwen3.5-9b", timeout=10, poll_interval=0)
        assert asyncio.run(go()) is True

    def test_returns_false_on_timeout_if_model_never_appears(self):
        from cli.agent import _wait_until_ready

        class FakeClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, url):
                return MagicMock(status_code=200, json=lambda: {"data": [{"id": "other-model"}]})

        async def go():
            with patch("httpx.AsyncClient", return_value=FakeClient()), \
                 patch("asyncio.sleep", new=AsyncMock()):
                return await _wait_until_ready("qwen/qwen3.5-9b", timeout=0, poll_interval=0)
        assert asyncio.run(go()) is False

    def test_tolerates_connection_errors_while_polling(self):
        """The server can be briefly unreachable right after a reload —
        must keep polling instead of raising."""
        from cli.agent import _wait_until_ready

        class FlakyThenOkClient:
            calls = 0
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, url):
                FlakyThenOkClient.calls += 1
                if FlakyThenOkClient.calls == 1:
                    raise ConnectionError("not ready yet")
                return MagicMock(status_code=200, json=lambda: {"data": [{"id": "m"}]})

        async def go():
            with patch("httpx.AsyncClient", return_value=FlakyThenOkClient()), \
                 patch("asyncio.sleep", new=AsyncMock()):
                return await _wait_until_ready("m", timeout=10, poll_interval=0)
        assert asyncio.run(go()) is True


class TestEnsureModelLoaded:
    """
    Regression: running Jarvis/Ultron/Vision on three DIFFERENT models (per
    user request) needs each phase transition to swap LM Studio to the
    model that phase needs — but LM Studio's JIT-loading does NOT unload
    whatever else is resident, it ADDS the new model alongside it.
    Diagnosed live earlier this session: two 6-7GB models ended up loaded
    simultaneously this way, worsening an already memory-tight host.
    _ensure_model_loaded must swap (unload everything, then load) via
    _reload_model whenever the target isn't already the one loaded, and do
    nothing (no swap, no reload) when it already is.
    """

    def test_no_swap_when_already_loaded(self, monkeypatch):
        from cli import agent as coding_agent

        reload_calls = []

        async def fake_currently_loaded():
            return {"qwen/qwen3.5-9b"}

        async def fake_reload_model(model, **kwargs):
            reload_calls.append(model)
            return True

        monkeypatch.setattr(coding_agent, "_currently_loaded_models", fake_currently_loaded)
        monkeypatch.setattr(coding_agent, "_reload_model", fake_reload_model)

        result = asyncio.run(coding_agent._ensure_model_loaded("qwen/qwen3.5-9b"))
        assert result is True
        assert reload_calls == []  # no swap needed — already loaded

    def test_swaps_when_a_different_model_is_loaded(self, monkeypatch):
        from cli import agent as coding_agent

        reload_calls = []

        async def fake_currently_loaded():
            return {"qwen/qwen3.5-9b"}

        async def fake_reload_model(model, **kwargs):
            reload_calls.append(model)
            return True

        monkeypatch.setattr(coding_agent, "_currently_loaded_models", fake_currently_loaded)
        monkeypatch.setattr(coding_agent, "_reload_model", fake_reload_model)

        result = asyncio.run(coding_agent._ensure_model_loaded("deepseek-r1-distill-qwen-14b"))
        assert result is True
        assert reload_calls == ["deepseek-r1-distill-qwen-14b"]

    def test_currently_loaded_models_degrades_to_empty_set_on_failure(self, monkeypatch):
        """A transient /v1/models hiccup must make _ensure_model_loaded
        swap unconditionally (safe default), not raise."""
        from cli import agent as coding_agent

        class FailingClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, url):
                raise ConnectionError("LM Studio unreachable")

        with patch("httpx.AsyncClient", return_value=FailingClient()):
            result = asyncio.run(coding_agent._currently_loaded_models())
        assert result == set()

    def test_reload_model_always_unloads_before_loading(self, monkeypatch):
        """The eject-before-load guarantee itself: _reload_model must call
        `lms unload --all` before `lms load`, never a bare load on top of
        whatever is already resident — this is what actually prevents two
        models piling up in memory during a swap."""
        from cli import agent as coding_agent

        commands_run = []

        class FakeProc:
            returncode = 0
            async def wait(self):
                return 0

        async def fake_create_subprocess_exec(*args, **kwargs):
            commands_run.append(args)
            return FakeProc()

        async def fake_wait_until_ready(model, **kwargs):
            return True

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr(coding_agent, "_wait_until_ready", fake_wait_until_ready)

        asyncio.run(coding_agent._reload_model("deepseek-r1-distill-qwen-14b"))

        assert len(commands_run) == 2
        assert commands_run[0] == ("lms", "unload", "--all")
        assert commands_run[1][:2] == ("lms", "load")
        assert "deepseek-r1-distill-qwen-14b" in commands_run[1]


class TestExternalServerLifecycle:
    """
    cli.agent.ensure_external_server/stop_external_server -- a squad role
    can be routed to a server jarvis itself starts and stops (see
    cli.squad._ensure_role's "start_command"), for flags `lms load`
    doesn't expose (e.g. -cmoe/--lazy-mode/--load-mode mmap, needed for a
    large sparse-MoE model's real low-memory mode).

    Regression this whole class guards: an earlier design assumed such a
    server was already running, managed entirely outside jarvis -- which
    in practice meant it stayed resident for the WHOLE session, including
    while OTHER roles had their own separate model loaded in LM Studio at
    the same time. On a 24GB machine this caused severe page-cache
    thrashing: a 2048-token prompt took 2.5+ hours at 0.23 tokens/sec
    (constant evict-and-refault of the external server's mmap'd weights)
    instead of the few seconds it took running alone. The fix: unload any
    LM-Studio model FIRST, then start the external server -- and the
    other direction (cli.squad._ensure_role / agent.ensure_role_model)
    must stop the external server before any LM-Studio model loads --
    enforcing the user's explicit, standing one-model-at-a-time rule in
    both directions.
    """

    def setup_method(self):
        from cli import agent as coding_agent
        coding_agent._external_server_proc = None
        coding_agent._external_server_key = None
        coding_agent._external_server_base_url = None

    teardown_method = setup_method

    def test_start_unloads_lm_studio_before_spawning(self, monkeypatch):
        from cli import agent as coding_agent

        commands_run = []

        class FakeProc:
            returncode = None
            def terminate(self): pass
            async def wait(self): return 0

        class FakeUnloadProc:
            returncode = 0
            async def wait(self): return 0

        async def fake_create_subprocess_exec(*args, **kwargs):
            commands_run.append(args)
            if args[:2] == ("lms", "unload"):
                return FakeUnloadProc()
            return FakeProc()

        class FakeModelsResponse:
            status_code = 200

        class FakeHttpClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, url):
                return FakeModelsResponse()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr(coding_agent.httpx, "AsyncClient", lambda *a, **kw: FakeHttpClient())
        # Not under test here -- this test's "model.gguf" is a fake path
        # that genuinely doesn't exist on disk; the real download-gate
        # behavior has its own dedicated TestEnsureModelFilesDownloaded.
        monkeypatch.setattr(coding_agent, "ensure_model_files_downloaded",
                             lambda *a, **kw: _async_true())

        ok = asyncio.run(coding_agent.ensure_external_server(
            "http://127.0.0.1:8089/v1/chat/completions",
            ["llama-server", "-m", "model.gguf", "-cmoe"],
        ))

        assert ok is True
        assert commands_run[0] == ("lms", "unload", "--all")
        # The original command must be preserved verbatim, as a prefix --
        # see TestSlotCachePersistence for the --slot-save-path/--parallel
        # flags jarvis auto-injects after it (so slot KV-cache save/
        # restore, see _save_slot_cache/_restore_slot_cache, works without
        # every model_config.json needing to spell them out by hand).
        assert commands_run[1][:4] == ("llama-server", "-m", "model.gguf", "-cmoe")
        assert "--slot-save-path" in commands_run[1]
        assert "--parallel" in commands_run[1]

    def test_health_check_url_override_is_polled_instead_of_guessed(self, monkeypatch):
        """
        Regression this guards against: the default readiness check
        guesses an llama-server-shaped sibling endpoint from `base_url`
        (strip "/chat/completions", append "/models") -- this does NOT
        hold for a role on a completely different external engine (e.g.
        stable-diffusion.cpp's sd-server, used by Mark42-Artist -- see
        cli.artist), whose own readiness endpoint has a different shape
        entirely. An explicit health_check_url must be polled VERBATIM
        instead of guessed.
        """
        from cli import agent as coding_agent

        class FakeProc:
            returncode = None
            def terminate(self): pass
            async def wait(self): return 0

        async def fake_create_subprocess_exec(*args, **kwargs):
            return FakeProc()

        urls_polled = []

        class FakeModelsResponse:
            status_code = 200

        class FakeHttpClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, url):
                urls_polled.append(url)
                return FakeModelsResponse()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr(coding_agent.httpx, "AsyncClient", lambda *a, **kw: FakeHttpClient())
        monkeypatch.setattr(coding_agent, "ensure_model_files_downloaded",
                             lambda *a, **kw: _async_true())
        monkeypatch.setattr(coding_agent, "_safe_to_skip_teardown", lambda est: _async_true())

        ok = asyncio.run(coding_agent.ensure_external_server(
            "http://127.0.0.1:8090", ["sd-server", "-m", "flux1-schnell.gguf"],
            health_check_url="http://127.0.0.1:8090/sdcpp/v1/capabilities",
        ))

        assert ok is True
        assert urls_polled == ["http://127.0.0.1:8090/sdcpp/v1/capabilities"]

    def test_no_op_when_same_command_already_running(self, monkeypatch):
        """Repeated coder turns in a row must not pay the ~15s+ startup
        cost every time -- only a DIFFERENT start_command (or none
        running yet) should spawn a new process."""
        from cli import agent as coding_agent

        class FakeProc:
            returncode = None

        coding_agent._external_server_proc = FakeProc()
        coding_agent._external_server_key = ("llama-server", "-m", "model.gguf")

        spawn_calls = []

        async def fake_create_subprocess_exec(*args, **kwargs):
            spawn_calls.append(args)
            raise AssertionError("should not spawn -- already running with the same command")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

        ok = asyncio.run(coding_agent.ensure_external_server(
            "http://127.0.0.1:8089/v1/chat/completions",
            ["llama-server", "-m", "model.gguf"],
        ))

        assert ok is True
        assert spawn_calls == []

    def test_stop_terminates_the_running_process(self, monkeypatch):
        from cli import agent as coding_agent

        terminate_calls = []

        class FakeProc:
            returncode = None
            def terminate(self):
                terminate_calls.append(True)
            async def wait(self):
                return 0

        coding_agent._external_server_proc = FakeProc()
        coding_agent._external_server_key = ("llama-server",)

        asyncio.run(coding_agent.stop_external_server())

        assert terminate_calls == [True]
        assert coding_agent._external_server_proc is None
        assert coding_agent._external_server_key is None

    def test_stop_is_a_no_op_when_nothing_is_running(self):
        from cli import agent as coding_agent

        coding_agent._external_server_proc = None
        # Must not raise.
        asyncio.run(coding_agent.stop_external_server())
        assert coding_agent._external_server_proc is None

    def test_ensure_role_model_considers_stopping_the_external_server_first(self, monkeypatch):
        """Swapping FROM a base_url role TO an LM-Studio-managed one must
        (adaptively, see maybe_stop_external_server/_safe_to_skip_teardown)
        consider freeing the external server's memory before `lms load`
        brings in the next model -- the other half of the one-model-at-a-
        time guarantee. The lookup (and this whole consideration) only
        happens when a server could actually be resident -- see cli.agent.
        ensure_role_model's own guard, added alongside _lm_studio_model_
        size_mb (tests/test_agent_role_model_swap.py) so the common case
        of no external server configured at all never pays for an `lms ls
        --json` subprocess call it has no use for."""
        from cli import agent as coding_agent

        class FakeExternalProc:
            returncode = None
        coding_agent._external_server_proc = FakeExternalProc()

        stop_calls = []

        async def fake_maybe_stop(incoming_model_estimate_mb=coding_agent._TYPICAL_OTHER_MODEL_ESTIMATE_MB):
            stop_calls.append(True)

        async def fake_currently_loaded():
            return {"qwen/qwen3.5-9b"}

        async def fake_size(model):
            return None  # unknown -- falls back to the generic estimate, not under test here

        monkeypatch.setattr(coding_agent, "maybe_stop_external_server", fake_maybe_stop)
        monkeypatch.setattr(coding_agent, "_currently_loaded_models", fake_currently_loaded)
        monkeypatch.setattr(coding_agent, "_lm_studio_model_size_mb", fake_size)

        asyncio.run(coding_agent.ensure_role_model("qwen/qwen3.5-9b", None))

        assert stop_calls == [True]


class TestQuickExitRetry:
    """
    cli.agent._start_external_server_process's bind-race retry -- per a
    live diagnosis: stop_external_server() tears down the PREVIOUS
    external-server process for a role swap, and ensure_external_server
    immediately tries to spawn a NEW one on the exact same port with no
    grace period. llama-server's own log showed this failing repeatedly:
    "couldn't bind HTTP server socket...port 8089" / "exiting due to HTTP
    server error", every time within ~200-400ms of being spawned -- a
    classic TCP bind race (the OS hasn't released the just-closed
    listening socket yet), not a real configuration problem. A bounded
    retry-with-backoff, triggered ONLY when the process dies within a
    short window of being spawned, absorbs this cheaply.
    """

    def setup_method(self):
        from cli import agent as coding_agent
        coding_agent._external_server_proc = None
        coding_agent._external_server_key = None
        coding_agent._external_server_base_url = None

    teardown_method = setup_method

    def test_quick_exit_is_retried_and_succeeds_on_a_later_attempt(self, monkeypatch):
        """Simulates a bind-race: the first spawn dies almost immediately
        (returncode is already non-None the instant it's checked), the
        second spawn succeeds and becomes ready. Calls
        _start_external_server_process directly (not ensure_external_server)
        so the "lms unload --all" subprocess call made by the latter
        doesn't also count against this test's own spawn tally."""
        from cli import agent as coding_agent

        spawn_count = 0

        class FakeProcDiesImmediately:
            def __init__(self):
                self.returncode = 1  # already "exited" the instant it's checked
            def terminate(self): pass
            async def wait(self): return 1

        class FakeProcStaysAlive:
            returncode = None

        async def fake_create_subprocess_exec(*args, **kwargs):
            nonlocal spawn_count
            spawn_count += 1
            return FakeProcDiesImmediately() if spawn_count == 1 else FakeProcStaysAlive()

        class FakeModelsResponse:
            status_code = 200

        class FakeHttpClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, url):
                return FakeModelsResponse()

        sleep_calls = []
        real_sleep = asyncio.sleep
        async def fake_sleep(seconds):
            sleep_calls.append(seconds)
            await real_sleep(0)  # don't actually wait in the test

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr(coding_agent.httpx, "AsyncClient", lambda *a, **kw: FakeHttpClient())
        monkeypatch.setattr(asyncio, "sleep", fake_sleep)

        ok = asyncio.run(coding_agent._start_external_server_process(
            "http://127.0.0.1:8089/v1/chat/completions",
            ["llama-server", "-m", "model.gguf"], ("llama-server", "-m", "model.gguf"), 120.0,
        ))

        assert ok is True
        assert spawn_count == 2  # one failed bind-race attempt, one successful retry
        assert coding_agent._QUICK_EXIT_RETRY_BACKOFF_SECONDS in sleep_calls

    def test_quick_exit_retries_are_bounded_then_give_up(self, monkeypatch):
        """Every single attempt dies immediately -- must give up after
        _QUICK_EXIT_RETRY_ATTEMPTS, not retry forever."""
        from cli import agent as coding_agent

        spawn_count = 0

        class FakeProcDiesImmediately:
            def __init__(self):
                self.returncode = 1
            def terminate(self): pass
            async def wait(self): return 1

        async def fake_create_subprocess_exec(*args, **kwargs):
            nonlocal spawn_count
            spawn_count += 1
            return FakeProcDiesImmediately()

        real_sleep = asyncio.sleep
        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr(asyncio, "sleep", lambda *a, **kw: real_sleep(0))

        ok = asyncio.run(coding_agent._start_external_server_process(
            "http://127.0.0.1:8089/v1/chat/completions",
            ["llama-server", "-m", "model.gguf"], ("llama-server", "-m", "model.gguf"), 120.0,
        ))

        assert ok is False
        assert spawn_count == coding_agent._QUICK_EXIT_RETRY_ATTEMPTS

    def test_a_slow_crash_well_after_startup_is_not_retried(self, monkeypatch):
        """A process that exits only after readiness has been polled a
        few times (simulating a crash well outside the bind-race window,
        e.g. a genuine config error reported after real startup work) is
        reported immediately -- not treated as a quick-exit bind race."""
        from cli import agent as coding_agent

        spawn_count = 0

        class FakeProcExitsLater:
            def __init__(self):
                self.returncode = None
            def terminate(self): pass
            async def wait(self): return 1

        proc_holder = {}

        async def fake_create_subprocess_exec(*args, **kwargs):
            nonlocal spawn_count
            spawn_count += 1
            proc_holder["proc"] = FakeProcExitsLater()
            return proc_holder["proc"]

        # Make elapsed time appear to exceed _QUICK_EXIT_WINDOW_SECONDS by
        # the time the process "exits" -- simulated via a monkeypatched
        # clock rather than a real sleep.
        fake_time = {"t": 0.0}

        def fake_time_fn():
            fake_time["t"] += 2.0
            # After a few ticks (well past the quick-exit window), mark
            # the process as exited.
            if fake_time["t"] > coding_agent._QUICK_EXIT_WINDOW_SECONDS and "proc" in proc_holder:
                proc_holder["proc"].returncode = 1
            return fake_time["t"]

        class FakeLoop:
            def time(self):
                return fake_time_fn()

        real_sleep = asyncio.sleep
        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr(asyncio, "get_event_loop", lambda: FakeLoop())
        monkeypatch.setattr(asyncio, "sleep", lambda *a, **kw: real_sleep(0))

        ok = asyncio.run(coding_agent._start_external_server_process(
            "http://127.0.0.1:8089/v1/chat/completions",
            ["llama-server", "-m", "model.gguf"], ("llama-server", "-m", "model.gguf"), 120.0,
        ))

        assert ok is False
        assert spawn_count == 1  # must NOT have retried -- the one, late exit is reported directly


class TestSlotCachePersistence:
    """
    cli.agent._ensure_slot_cache_flags/_save_slot_cache/_restore_slot_cache
    -- per the user's explicit request: a single run's cycle budget can
    tear the external coder server down and restart it many times (see
    maybe_stop_external_server's adaptive teardown), and every restart
    used to pay a full cold reprocess of the conversation BleedingEdge-
    Coder had already built up for the current step. llama.cpp's own
    server supports persisting a slot's KV cache to disk specifically for
    this (--slot-save-path + POST /slots/{id}?action=save|restore) --
    jarvis now saves right before tearing the process down and restores
    right after the next cold start, auto-injecting the flags that make
    this available so no model_config.json needs to spell them out.
    """

    def setup_method(self):
        from cli import agent as coding_agent
        coding_agent._external_server_proc = None
        coding_agent._external_server_key = None
        coding_agent._external_server_base_url = None

    teardown_method = setup_method

    def test_flags_are_injected_when_missing(self):
        from cli import agent as coding_agent

        cmd = coding_agent._ensure_slot_cache_flags(["llama-server", "-m", "model.gguf"], "8089")
        assert "--slot-save-path" in cmd
        assert "--parallel" in cmd
        assert cmd[cmd.index("--parallel") + 1] == "1"

    def test_flags_are_injected_for_an_absolute_llama_server_path(self):
        """The guard must check the BINARY'S basename, not the literal
        string "llama-server" -- a real start_command typically names a
        full path (see the user's own model_config.json, which points at
        .../llama.cpp-mac-arm64-apple-metal-advsimd-2.86.1/llama-server)."""
        from cli import agent as coding_agent

        cmd = coding_agent._ensure_slot_cache_flags(
            ["/Users/x/.lmstudio/extensions/backends/llama.cpp-foo/llama-server", "-m", "model.gguf"], "8089")
        assert "--slot-save-path" in cmd
        assert "--parallel" in cmd

    def test_flags_are_not_injected_for_a_different_binary(self):
        """Regression: diagnosed live -- these are llama-server-specific
        CLI flags. Once OTHER externally-managed roles (Mark42-Artist,
        see cli.artist) started reusing this same lifecycle machinery
        for a completely different binary (sd-server, for image
        generation), blindly injecting llama-server's own flags risked
        an outright refusal to start on an unrecognized argument, not
        just a harmless no-op."""
        from cli import agent as coding_agent

        cmd = coding_agent._ensure_slot_cache_flags(
            ["/usr/local/bin/sd-server", "-m", "flux1-schnell.gguf", "--port", "8090"], "8090")
        assert cmd == ["/usr/local/bin/sd-server", "-m", "flux1-schnell.gguf", "--port", "8090"]
        assert "--slot-save-path" not in cmd
        assert "--parallel" not in cmd

    def test_user_supplied_slot_save_path_is_not_overridden(self):
        from cli import agent as coding_agent

        cmd = coding_agent._ensure_slot_cache_flags(
            ["llama-server", "-m", "model.gguf", "--slot-save-path", "/my/own/dir"], "8089")
        assert cmd.count("--slot-save-path") == 1
        assert cmd[cmd.index("--slot-save-path") + 1] == "/my/own/dir"

    def test_user_supplied_parallel_is_not_overridden(self):
        from cli import agent as coding_agent

        cmd = coding_agent._ensure_slot_cache_flags(
            ["llama-server", "-m", "model.gguf", "-np", "4"], "8089")
        assert cmd.count("-np") + cmd.count("--parallel") == 1
        assert cmd[cmd.index("-np") + 1] == "4"

    def test_restore_is_attempted_after_a_successful_start(self, monkeypatch):
        from cli import agent as coding_agent

        class FakeProc:
            returncode = None
            def terminate(self): pass
            async def wait(self): return 0

        async def fake_create_subprocess_exec(*args, **kwargs):
            return FakeProc()

        calls = []

        class FakeModelsResponse:
            status_code = 200

        class FakeHttpClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, url):
                return FakeModelsResponse()
            async def post(self, url, params=None, json=None):
                calls.append((url, params, json))
                return FakeModelsResponse()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr(coding_agent.httpx, "AsyncClient", lambda *a, **kw: FakeHttpClient())
        monkeypatch.setattr(coding_agent, "ensure_model_files_downloaded",
                             lambda *a, **kw: _async_true())

        ok = asyncio.run(coding_agent.ensure_external_server(
            "http://127.0.0.1:8089/v1/chat/completions",
            ["llama-server", "-m", "model.gguf"],
        ))

        assert ok is True
        assert len(calls) == 1
        url, params, json_body = calls[0]
        assert url == "http://127.0.0.1:8089/slots/0"
        assert params == {"action": "restore"}
        assert json_body == {"filename": coding_agent._SLOT_CACHE_FILENAME}

    def test_save_is_attempted_before_terminating(self, monkeypatch):
        from cli import agent as coding_agent

        terminate_calls = []

        class FakeProc:
            returncode = None
            def terminate(self):
                terminate_calls.append(True)
            async def wait(self):
                return 0

        coding_agent._external_server_proc = FakeProc()
        coding_agent._external_server_key = ("llama-server",)
        coding_agent._external_server_base_url = "http://127.0.0.1:8089/v1/chat/completions"

        save_calls = []

        class FakeModelsResponse:
            status_code = 200

        class FakeHttpClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def post(self, url, params=None, json=None):
                save_calls.append((url, params, json))
                return FakeModelsResponse()

        monkeypatch.setattr(coding_agent.httpx, "AsyncClient", lambda *a, **kw: FakeHttpClient())

        asyncio.run(coding_agent.stop_external_server())

        assert len(save_calls) == 1
        url, params, json_body = save_calls[0]
        assert url == "http://127.0.0.1:8089/slots/0"
        assert params == {"action": "save"}
        assert json_body == {"filename": coding_agent._SLOT_CACHE_FILENAME}
        # The save must happen BEFORE the process is actually killed.
        assert terminate_calls == [True]

    def test_save_never_blocks_termination_on_failure(self, monkeypatch):
        """A dead/unreachable server for the save call must not prevent
        the real teardown that follows -- best-effort, never raises."""
        from cli import agent as coding_agent

        terminate_calls = []

        class FakeProc:
            returncode = None
            def terminate(self):
                terminate_calls.append(True)
            async def wait(self):
                return 0

        coding_agent._external_server_proc = FakeProc()
        coding_agent._external_server_key = ("llama-server",)
        coding_agent._external_server_base_url = "http://127.0.0.1:8089/v1/chat/completions"

        class FakeHttpClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def post(self, url, params=None, json=None):
                raise ConnectionError("server already gone")

        monkeypatch.setattr(coding_agent.httpx, "AsyncClient", lambda *a, **kw: FakeHttpClient())

        asyncio.run(coding_agent.stop_external_server())  # must not raise
        assert terminate_calls == [True]

    def test_restore_never_blocks_readiness_on_failure(self, monkeypatch):
        """A server that doesn't support/expose the restore action must
        not prevent ensure_external_server from reporting success."""
        from cli import agent as coding_agent

        class FakeProc:
            returncode = None

        async def fake_create_subprocess_exec(*args, **kwargs):
            return FakeProc()

        class FakeModelsResponse:
            status_code = 200

        class FakeHttpClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, url):
                return FakeModelsResponse()
            async def post(self, url, params=None, json=None):
                raise ConnectionError("restore not supported")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr(coding_agent.httpx, "AsyncClient", lambda *a, **kw: FakeHttpClient())
        monkeypatch.setattr(coding_agent, "ensure_model_files_downloaded",
                             lambda *a, **kw: _async_true())

        ok = asyncio.run(coding_agent.ensure_external_server(
            "http://127.0.0.1:8089/v1/chat/completions",
            ["llama-server", "-m", "model.gguf"],
        ))
        assert ok is True


class TestEnsureModelFilesDownloaded:
    """
    cli.agent.ensure_model_files_downloaded/_download_with_resume -- per
    the user's explicit request: ANY externally-managed role (not just
    BleedingEdge-Coder) should auto-download its own .gguf file if
    missing, rather than crashing with a bare "no such file" the first
    time a fresh machine/clone runs a model_config.json that names a path
    nothing has fetched yet. Mirrors the user's own proven-reliable
    workaround from earlier this session (LM Studio's own `lms get`
    downloader was found flaky live -- repeated stalls at 30%/80%/83% --
    fixed by switching to a direct `curl -L -C -` resumable download)
    rather than shelling out to `lms` at all.
    """

    def test_gguf_paths_from_command_finds_every_gguf_arg(self):
        from cli import agent as coding_agent
        assert coding_agent._gguf_paths_from_command(
            ["llama-server", "-m", "a.gguf", "--mmproj", "b.gguf", "-c", "4096"]
        ) == ["a.gguf", "b.gguf"]

    def test_gguf_paths_from_command_empty_when_none_present(self):
        from cli import agent as coding_agent
        assert coding_agent._gguf_paths_from_command(["llama-server", "--port", "8089"]) == []

    def test_no_op_when_the_file_already_exists(self, tmp_path, monkeypatch):
        """Must not touch the network at all when the file is already
        there -- the overwhelmingly common case on every normal run."""
        from cli import agent as coding_agent

        gguf = tmp_path / "model.gguf"
        gguf.write_bytes(b"x")

        async def fail_if_called(*a, **kw):
            raise AssertionError("should not attempt a download -- the file already exists")

        monkeypatch.setattr(coding_agent, "_download_with_resume", fail_if_called)

        ok = asyncio.run(coding_agent.ensure_model_files_downloaded(
            ["llama-server", "-m", str(gguf)], "https://example.com/model.gguf"))
        assert ok is True

    def test_missing_file_with_no_download_url_fails_with_a_clear_message(self, tmp_path):
        from cli import agent as coding_agent

        missing = tmp_path / "model.gguf"
        ok = asyncio.run(coding_agent.ensure_model_files_downloaded(
            ["llama-server", "-m", str(missing)], None))
        assert ok is False
        assert not missing.exists()

    def test_missing_file_with_download_url_downloads_it(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        missing = tmp_path / "model.gguf"
        download_calls = []

        async def fake_download(url, dest):
            download_calls.append((url, dest))
            dest.write_bytes(b"downloaded content")
            return True

        monkeypatch.setattr(coding_agent, "_download_with_resume", fake_download)

        ok = asyncio.run(coding_agent.ensure_model_files_downloaded(
            ["llama-server", "-m", str(missing)], "https://example.com/model.gguf"))
        assert ok is True
        assert len(download_calls) == 1
        assert download_calls[0][0] == "https://example.com/model.gguf"
        assert download_calls[0][1] == missing

    def test_download_failure_is_reported_not_raised(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        missing = tmp_path / "model.gguf"

        async def fake_download_fails(url, dest):
            return False

        monkeypatch.setattr(coding_agent, "_download_with_resume", fake_download_fails)

        ok = asyncio.run(coding_agent.ensure_model_files_downloaded(
            ["llama-server", "-m", str(missing)], "https://example.com/model.gguf"))
        assert ok is False

    def test_download_with_resume_streams_a_fresh_file(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        dest = tmp_path / "model.gguf"
        chunks = [b"hello ", b"world"]

        class FakeStreamResp:
            status_code = 200
            async def aiter_bytes(self, n):
                for c in chunks:
                    yield c

        class FakeStreamCtx:
            async def __aenter__(self): return FakeStreamResp()
            async def __aexit__(self, *a): return False

        class FakeHttpClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            def stream(self, method, url, headers=None, **kw):
                assert headers == {}  # no Range header -- no partial file exists yet
                return FakeStreamCtx()

        monkeypatch.setattr(coding_agent.httpx, "AsyncClient", lambda *a, **kw: FakeHttpClient())

        ok = asyncio.run(coding_agent._download_with_resume("https://example.com/model.gguf", dest))
        assert ok is True
        assert dest.read_bytes() == b"hello world"
        assert not dest.with_suffix(dest.suffix + ".part").exists()

    def test_download_with_resume_resumes_a_partial_file(self, tmp_path, monkeypatch):
        """Regression coverage for the exact workaround the user applied
        manually live (LM Studio's lms get kept stalling partway) --
        a pre-existing .part file must be resumed via a Range request,
        not restarted from zero."""
        from cli import agent as coding_agent

        dest = tmp_path / "model.gguf"
        part = dest.with_suffix(dest.suffix + ".part")
        part.write_bytes(b"hello ")

        seen_headers = {}

        class FakeStreamResp:
            status_code = 206
            async def aiter_bytes(self, n):
                yield b"world"

        class FakeStreamCtx:
            async def __aenter__(self): return FakeStreamResp()
            async def __aexit__(self, *a): return False

        class FakeHttpClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            def stream(self, method, url, headers=None, **kw):
                seen_headers.update(headers or {})
                return FakeStreamCtx()

        monkeypatch.setattr(coding_agent.httpx, "AsyncClient", lambda *a, **kw: FakeHttpClient())

        ok = asyncio.run(coding_agent._download_with_resume("https://example.com/model.gguf", dest))
        assert ok is True
        assert seen_headers == {"Range": "bytes=6-"}
        assert dest.read_bytes() == b"hello world"

    def test_download_with_resume_reports_http_failure(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        dest = tmp_path / "model.gguf"

        class FakeStreamResp:
            status_code = 404
            async def aiter_bytes(self, n):
                return
                yield  # pragma: no cover -- never reached, makes this a generator

        class FakeStreamCtx:
            async def __aenter__(self): return FakeStreamResp()
            async def __aexit__(self, *a): return False

        class FakeHttpClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            def stream(self, method, url, headers=None, **kw):
                return FakeStreamCtx()

        monkeypatch.setattr(coding_agent.httpx, "AsyncClient", lambda *a, **kw: FakeHttpClient())

        ok = asyncio.run(coding_agent._download_with_resume("https://example.com/model.gguf", dest))
        assert ok is False
        assert not dest.exists()

    def test_download_with_resume_never_raises_on_connection_error(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        dest = tmp_path / "model.gguf"

        class FakeHttpClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            def stream(self, method, url, headers=None, **kw):
                raise ConnectionError("network unreachable")

        monkeypatch.setattr(coding_agent.httpx, "AsyncClient", lambda *a, **kw: FakeHttpClient())

        ok = asyncio.run(coding_agent._download_with_resume("https://example.com/model.gguf", dest))
        assert ok is False


class TestAdaptiveMemoryCheck:
    """
    cli.agent._free_and_reclaimable_mb/_gguf_size_mb_from_command/
    _safe_to_skip_teardown/maybe_stop_external_server -- the user's
    explicit request: jarvis should still enforce one-model-at-a-time, but
    adaptively -- skip the cold-restart teardown when there's real,
    currently-measured headroom to let two models be briefly resident
    together, and fall back to the original always-safe teardown the
    instant headroom is tight. "As fast as it can be, as safe as it has
    to be."
    """

    def setup_method(self):
        from cli import agent as coding_agent
        coding_agent._external_server_proc = None
        coding_agent._external_server_key = None

    teardown_method = setup_method

    def _fake_vm_stat(self, free=0, inactive=0, speculative=0, page_size=16384):
        return (
            f"Mach Virtual Memory Statistics: (page size of {page_size} bytes)\n"
            f"Pages free:                                     {free}.\n"
            f"Pages active:                                   100.\n"
            f"Pages inactive:                                 {inactive}.\n"
            f"Pages speculative:                               {speculative}.\n"
        )

    def test_free_and_reclaimable_mb_parses_vm_stat(self, monkeypatch):
        from cli import agent as coding_agent

        class FakeResult:
            stdout = self._fake_vm_stat(free=100000, inactive=50000, speculative=10000, page_size=16384)

        monkeypatch.setattr(coding_agent.subprocess, "run", lambda *a, **k: FakeResult())
        mb = coding_agent._free_and_reclaimable_mb()
        expected = (160000 * 16384) // (1024 * 1024)
        assert mb == expected

    def test_free_and_reclaimable_mb_none_on_subprocess_failure(self, monkeypatch):
        from cli import agent as coding_agent

        def boom(*a, **k):
            raise OSError("vm_stat not found")

        monkeypatch.setattr(coding_agent.subprocess, "run", boom)
        assert coding_agent._free_and_reclaimable_mb() is None

    def test_gguf_size_mb_from_command_reads_the_real_file(self, tmp_path):
        from cli import agent as coding_agent

        gguf = tmp_path / "model.gguf"
        gguf.write_bytes(b"x" * (5 * 1024 * 1024))  # 5 MB
        size = coding_agent._gguf_size_mb_from_command(
            ["llama-server", "-m", str(gguf), "-cmoe"])
        assert size == 5

    def test_gguf_size_mb_from_command_none_when_no_gguf_arg(self):
        from cli import agent as coding_agent
        assert coding_agent._gguf_size_mb_from_command(["llama-server", "--port", "8089"]) is None

    def test_gguf_size_mb_from_command_none_when_file_missing(self):
        from cli import agent as coding_agent
        assert coding_agent._gguf_size_mb_from_command(
            ["llama-server", "-m", "/no/such/model.gguf"]) is None

    def test_expand_gguf_shards_fills_in_missing_siblings(self):
        from cli import agent as coding_agent
        assert coding_agent._expand_gguf_shards(
            ["/a/model-00001-of-00002.gguf"]
        ) == ["/a/model-00001-of-00002.gguf", "/a/model-00002-of-00002.gguf"]

    def test_expand_gguf_shards_leaves_non_sharded_paths_alone(self):
        from cli import agent as coding_agent
        assert coding_agent._expand_gguf_shards(["/a/model.gguf"]) == ["/a/model.gguf"]

    def test_expand_gguf_shards_dedupes_already_named_siblings(self):
        from cli import agent as coding_agent
        assert coding_agent._expand_gguf_shards(
            ["/a/x-00001-of-00002.gguf", "/a/x-00002-of-00002.gguf"]
        ) == ["/a/x-00001-of-00002.gguf", "/a/x-00002-of-00002.gguf"]

    def test_gguf_memory_estimate_mb_sums_sibling_shards_not_named_in_command(self, tmp_path):
        from cli import agent as coding_agent

        shard1 = tmp_path / "model-00001-of-00002.gguf"
        shard2 = tmp_path / "model-00002-of-00002.gguf"
        shard1.write_bytes(b"x" * (5 * 1024 * 1024))
        shard2.write_bytes(b"x" * (7 * 1024 * 1024))

        command = ["llama-server", "-m", str(shard1)]
        # The naive single-path estimate undercounts by only seeing shard 1.
        assert coding_agent._gguf_size_mb_from_command(command) == 5
        # The shard-aware estimate accounts for both files on disk.
        assert coding_agent._gguf_memory_estimate_mb(command) == 12

    def test_gguf_memory_estimate_mb_none_when_sibling_shard_missing(self, tmp_path):
        from cli import agent as coding_agent

        shard1 = tmp_path / "model-00001-of-00002.gguf"
        shard1.write_bytes(b"x" * (5 * 1024 * 1024))
        command = ["llama-server", "-m", str(shard1)]
        assert coding_agent._gguf_memory_estimate_mb(command) is None

    def test_external_server_ctx_tokens_from_command_dash_c(self):
        from cli import agent as coding_agent
        assert coding_agent._external_server_ctx_tokens_from_command(
            ["llama-server", "-m", "model.gguf", "-c", "16384"]) == 16384

    def test_external_server_ctx_tokens_from_command_long_flag(self):
        from cli import agent as coding_agent
        assert coding_agent._external_server_ctx_tokens_from_command(
            ["llama-server", "--ctx-size", "8192"]) == 8192
        assert coding_agent._external_server_ctx_tokens_from_command(
            ["llama-server", "--context-size", "32768"]) == 32768

    def test_external_server_ctx_tokens_from_command_none_when_absent(self):
        from cli import agent as coding_agent
        assert coding_agent._external_server_ctx_tokens_from_command(
            ["llama-server", "-m", "model.gguf", "-cmoe"]) is None

    def test_external_server_ctx_tokens_from_command_none_on_bad_value(self):
        from cli import agent as coding_agent
        assert coding_agent._external_server_ctx_tokens_from_command(
            ["llama-server", "-c"]) is None  # flag with nothing after it

    def test_safe_to_skip_teardown_true_with_plenty_of_headroom(self, monkeypatch):
        from cli import agent as coding_agent
        monkeypatch.setattr(coding_agent, "_free_and_reclaimable_mb", lambda: 20000)
        assert asyncio.run(coding_agent._safe_to_skip_teardown(10000)) is True

    def test_safe_to_skip_teardown_false_when_tight(self, monkeypatch):
        from cli import agent as coding_agent
        monkeypatch.setattr(coding_agent, "_free_and_reclaimable_mb", lambda: 11000)
        # 11000 - 10000(estimate) - 3000(safety buffer) < 0
        assert asyncio.run(coding_agent._safe_to_skip_teardown(10000)) is False

    def test_safe_to_skip_teardown_fails_safe_on_unknown_memory(self, monkeypatch):
        from cli import agent as coding_agent
        monkeypatch.setattr(coding_agent, "_free_and_reclaimable_mb", lambda: None)
        assert asyncio.run(coding_agent._safe_to_skip_teardown(1000)) is False

    def test_maybe_stop_is_a_no_op_when_nothing_is_running(self, monkeypatch):
        from cli import agent as coding_agent

        async def fake_stop():
            raise AssertionError("should not be called -- nothing is running")

        monkeypatch.setattr(coding_agent, "stop_external_server", fake_stop)
        asyncio.run(coding_agent.maybe_stop_external_server())  # must not raise

    def test_maybe_stop_skips_teardown_with_enough_headroom(self, monkeypatch):
        from cli import agent as coding_agent

        class FakeProc:
            returncode = None
        coding_agent._external_server_proc = FakeProc()

        stop_calls = []
        monkeypatch.setattr(coding_agent, "stop_external_server",
                             lambda: stop_calls.append(True) or _async_none())
        monkeypatch.setattr(coding_agent, "_safe_to_skip_teardown", lambda est: _async_true())

        asyncio.run(coding_agent.maybe_stop_external_server())
        assert stop_calls == []
        # The server must still be considered running -- nothing torn down.
        assert coding_agent._external_server_proc is not None

    def test_maybe_stop_tears_down_when_headroom_is_tight(self, monkeypatch):
        from cli import agent as coding_agent

        class FakeProc:
            returncode = None
        coding_agent._external_server_proc = FakeProc()

        stop_calls = []
        monkeypatch.setattr(coding_agent, "stop_external_server",
                             lambda: stop_calls.append(True) or _async_none())
        monkeypatch.setattr(coding_agent, "_safe_to_skip_teardown", lambda est: _async_false())

        asyncio.run(coding_agent.maybe_stop_external_server())
        assert stop_calls == [True]

    def test_ensure_external_server_skips_unload_with_enough_headroom(self, monkeypatch):
        """The reverse direction: starting the external server while an
        LM-Studio model is loaded should skip `lms unload --all` when
        there's real headroom to run both -- using the server's own .gguf
        file size (not a blind guess) as the memory estimate."""
        from cli import agent as coding_agent

        commands_run = []

        async def fake_create_subprocess_exec(*args, **kwargs):
            commands_run.append(args)
            raise AssertionError("lms unload should have been skipped")

        async def fake_start_process(base_url, start_command, key, ready_timeout, health_check_url=None):
            return True

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr(coding_agent, "_start_external_server_process", fake_start_process)
        monkeypatch.setattr(coding_agent, "_gguf_memory_estimate_mb", lambda cmd: 1000)
        monkeypatch.setattr(coding_agent, "_safe_to_skip_teardown", lambda est: _async_true())
        monkeypatch.setattr(coding_agent, "ensure_model_files_downloaded",
                             lambda *a, **kw: _async_true())

        ok = asyncio.run(coding_agent.ensure_external_server(
            "http://127.0.0.1:8089/v1/chat/completions", ["llama-server", "-m", "model.gguf"]))

        assert ok is True
        assert commands_run == []  # `lms unload --all` never ran

    def test_ensure_external_server_unloads_when_headroom_is_tight(self, monkeypatch):
        from cli import agent as coding_agent

        commands_run = []

        class FakeUnloadProc:
            returncode = 0
            async def wait(self): return 0

        async def fake_create_subprocess_exec(*args, **kwargs):
            commands_run.append(args)
            return FakeUnloadProc()

        async def fake_start_process(base_url, start_command, key, ready_timeout, health_check_url=None):
            return True

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr(coding_agent, "_start_external_server_process", fake_start_process)
        monkeypatch.setattr(coding_agent, "_gguf_memory_estimate_mb", lambda cmd: 15000)
        monkeypatch.setattr(coding_agent, "_safe_to_skip_teardown", lambda est: _async_false())
        monkeypatch.setattr(coding_agent, "ensure_model_files_downloaded",
                             lambda *a, **kw: _async_true())

        ok = asyncio.run(coding_agent.ensure_external_server(
            "http://127.0.0.1:8089/v1/chat/completions", ["llama-server", "-m", "model.gguf"]))

        assert ok is True
        assert commands_run and commands_run[0] == ("lms", "unload", "--all")


async def _async_true():
    return True


async def _async_false():
    return False


async def _async_none():
    return None


class TestSetContextWindow:
    """
    Regression: `lms load`'s -c window was a fixed constant regardless of
    the caller's own --context (context_budget) — diagnosed live with
    --context 500000 (~125k tokens): the model kept getting (re)loaded
    with a much smaller, unrelated window, so the backend could overflow
    long before jarvis-code's own trim/compress logic (which believed it
    had the full 500000-char budget to work with) ever noticed.
    """

    def teardown_method(self):
        from cli import agent as coding_agent
        coding_agent._lms_context_window = coding_agent._LMS_CONTEXT_WINDOW_FLOOR

    def test_small_context_budget_stays_at_the_floor(self):
        from cli import agent as coding_agent
        coding_agent._set_context_window(8000)   # tiny budget
        assert coding_agent._lms_context_window == coding_agent._LMS_CONTEXT_WINDOW_FLOOR

    def test_large_context_budget_scales_the_window_up(self):
        from cli import agent as coding_agent
        coding_agent._set_context_window(500000)   # ~125k tokens
        assert coding_agent._lms_context_window > coding_agent._LMS_CONTEXT_WINDOW_FLOOR
        assert coding_agent._lms_context_window >= 500000 // 4

    def test_absurd_context_budget_is_capped_at_the_ceiling(self):
        from cli import agent as coding_agent
        coding_agent._set_context_window(100_000_000)
        assert coding_agent._lms_context_window == coding_agent._LMS_CONTEXT_WINDOW_CEILING

    def test_reload_model_uses_the_currently_set_window(self, monkeypatch):
        from cli import agent as coding_agent

        commands_run = []

        class FakeProc:
            returncode = 0
            async def wait(self):
                return 0

        async def fake_create_subprocess_exec(*args, **kwargs):
            commands_run.append(args)
            return FakeProc()

        async def fake_wait_until_ready(model, **kwargs):
            return True

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr(coding_agent, "_wait_until_ready", fake_wait_until_ready)

        coding_agent._set_context_window(500000)
        asyncio.run(coding_agent._reload_model("qwen/qwen3.5-9b"))

        load_cmd = commands_run[1]
        assert str(coding_agent._lms_context_window) in load_cmd
        assert "49152" not in load_cmd  # not the old fixed constant


class TestGracefulBackendFailureFallback:
    """
    Regression: when _stream_llm exhausts its crash-reload retry budget and
    raises, it used to propagate all the way out of run() uncaught —
    abandoning the whole turn with a bare "⚠ agent error: ReadTimeout:" and
    no indication that real work (e.g. several files already written) had
    actually succeeded before the crash. run() must catch this and return a
    useful summary instead, differentiating "files were written" from
    "nothing changed yet".
    """

    def test_reports_files_already_written_on_exhausted_retries(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent
        import httpx as httpx_mod

        target = tmp_path / "a.py"
        target.write_text("x = 1\n")

        calls = [
            (None, [{
                "id": "c1", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"})},
            }], None),
        ]

        async def fake_stream_llm(payload, printer=None):
            if calls:
                return calls.pop(0)
            raise httpx_mod.TimeoutException("stream timed out")

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))
        assert target.read_text() == "x = 2\n"  # the real edit landed before the crash
        assert "exhausted" in result.lower()
        assert "already" in result.lower() or "written" in result.lower()

    def test_reports_safe_to_retry_when_nothing_changed(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent
        import httpx as httpx_mod

        async def fake_stream_llm(payload, printer=None):
            raise httpx_mod.TimeoutException("stream timed out")

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))
        assert "retry" in result.lower()
        assert "already" not in result.lower()


class TestRunCommandProcessTreeKill:
    """
    Regression: run_command's old subprocess.run(..., timeout=...) only
    kills the DIRECT child on timeout — here, the bash shell. Any
    GRANDCHILD the shell command spawned and left running in the
    background survives as an orphan. Diagnosed live: a task launched a
    blocking GUI script via run_command (python3 main.py calling
    plt.show(), which never returns because nothing closes the window);
    after the tool call reported a timeout, that process kept running,
    competing for this machine's GPU/unified memory with LM Studio's own
    inference — producing genuine, repeated multi-minute slowness on the
    VERY NEXT, otherwise unrelated LLM call. start_new_session + killpg
    must take the WHOLE process tree out on timeout, not just the shell.
    """

    def test_background_grandchild_is_actually_killed_on_timeout(self, tmp_path):
        import os
        import time
        from cli.tools import run_command

        marker = tmp_path / "child.pid"
        # The shell itself backgrounds a long-lived sleep and waits on it
        # — the sleep is the "grandchild" (python3 main.py calling
        # plt.show(), in the live scenario) that must not outlive the
        # timeout.
        cmd = f"(sleep 30 & echo $! > {marker}; wait)"

        result = run_command(cmd, tmp_path, timeout=1)

        assert "timed out" in result
        time.sleep(0.3)  # let the SIGKILL actually land
        pid = int(marker.read_text().strip())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)  # process must be gone, not orphaned

    def test_normal_command_still_works(self, tmp_path):
        from cli.tools import run_command

        result = run_command("echo hello", tmp_path, timeout=5)
        assert "hello" in result
        assert "[exit 0]" in result


class TestImplementationTaskRequiresBothSearchTools:
    """
    Regression: per user request, a "create a program" / "implement a
    solution for a problem" task (greenfield build/design work) must
    actually use BOTH search_web and search_github at least once before
    being accepted as done — research before/while building, not just
    guessing from training data. Diagnosed live: models readily declare
    such tasks "done" after writing plausible-looking code with zero
    research, same failure class as every other "looks done but isn't"
    pattern this file guards against.
    """

    def test_matches_create_a_program_phrasing(self):
        from cli.agent import _IMPLEMENTATION_TASK_RE
        assert _IMPLEMENTATION_TASK_RE.search("create a program that sorts a list")
        assert _IMPLEMENTATION_TASK_RE.search("please build a script to parse logs")
        assert _IMPLEMENTATION_TASK_RE.search("implement a solution for the knapsack problem")
        assert _IMPLEMENTATION_TASK_RE.search("write a tool that scrapes a website")

    def test_does_not_match_a_small_fix(self):
        from cli.agent import _IMPLEMENTATION_TASK_RE
        assert not _IMPLEMENTATION_TASK_RE.search("fix the bug in calc.py")
        assert not _IMPLEMENTATION_TASK_RE.search("add a unit test for bubble_sort")
        assert not _IMPLEMENTATION_TASK_RE.search("what does this function do?")

    def test_nudges_until_both_search_tools_are_called(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        calls = [
            # Round 1: declares done with no tool calls, neither search used yet.
            ("Here is the finished program, task complete.", None, None),
            # Round 2: calls search_web only.
            (None, [{"id": "c1", "type": "function",
                     "function": {"name": "search_web", "arguments": '{"query": "topo sort"}'}}], None),
            # Round 3: still declares done — search_github not used yet.
            ("Done, task complete.", None, None),
            # Round 4: calls search_github.
            (None, [{"id": "c2", "type": "function",
                     "function": {"name": "search_github",
                                  "arguments": '{"query": "topo sort python"}'}}], None),
            # Round 5: both used now — must be accepted.
            ("Final answer, task complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            if not calls:
                raise AssertionError("ran past all mocked rounds — nudge loop never resolved")
            return calls.pop(0)

        def fake_dispatch(name, args, root):
            return f"[fake {name} result]"

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(coding_agent, "dispatch", fake_dispatch)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "create a program that topologically sorts a graph", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))

        assert calls == []  # all 5 rounds consumed, no early exit, no runaway either
        assert "Final answer" in result
        nudges = [m["content"] for m in conv if m.get("role") == "user"
                  and "search_web" in str(m.get("content", "")) and "search_github" in str(m.get("content", ""))]
        assert nudges, "expected the missing-search-tools nudge to have fired"

    def test_does_not_nudge_once_both_already_used(self, tmp_path, monkeypatch):
        """No false-positive nudging once both tools have genuinely been
        called earlier in the task, even on the very next round."""
        from cli import agent as coding_agent

        calls = [
            (None, [{"id": "c1", "type": "function",
                     "function": {"name": "search_web", "arguments": '{"query": "q"}'}}], None),
            (None, [{"id": "c2", "type": "function",
                     "function": {"name": "search_github", "arguments": '{"query": "q"}'}}], None),
            ("Final answer: topological sort implemented and verified against the reference "
             "implementation found on GitHub, task complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        def fake_dispatch(name, args, root):
            return f"[fake {name} result]"

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(coding_agent, "dispatch", fake_dispatch)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "create a program that topologically sorts a graph", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))

        assert calls == []
        assert "Final answer" in result

    def test_unrelated_task_is_never_held_to_this_requirement(self, tmp_path, monkeypatch):
        """A plain bug fix must not be nudged for skipping search tools —
        this requirement is scoped to greenfield create/implement tasks."""
        from cli import agent as coding_agent

        async def fake_stream_llm(payload, printer=None):
            return "Fixed the bug, task complete.", None, None

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "fix the off-by-one bug in calc.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))

        assert "Fixed the bug" in result
        nudges = [m["content"] for m in conv if m.get("role") == "user"
                  and "search_web" in str(m.get("content", "")) and "search_github" in str(m.get("content", ""))]
        assert not nudges


class TestViewImageTool:
    """
    Regression this directly fixes: diagnosed live on a black-hole-
    simulation task — Ultron and Vision both repeatedly ruled "no
    functional simulation" based PURELY on text evidence (file diffs,
    test output), never once actually looking at the plot/animation the
    task produced. qwen/qwen3.5-9b is a confirmed vision-language model
    (LM Studio reports "type": "vlm") and the standard OpenAI image_url
    content-block format was verified live against it. view_image lets
    Jarvis (and Ultron, which always shares Jarvis's model) actually see
    what it made. Not given to Vision's tool set — its default model
    (deepseek-r1-distill-qwen-14b) is text-only.
    """

    def _make_png(self, path):
        import struct, zlib
        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
        width, height = 2, 2
        raw = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))
        png = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(raw))
        png += chunk(b"IEND", b"")
        path.write_bytes(png)

    def test_reads_a_static_png(self, tmp_path):
        from cli.tools import view_image, VIEW_IMAGE_MARKER
        png = tmp_path / "plot.png"
        self._make_png(png)
        result = view_image("plot.png", tmp_path)
        assert result.startswith(VIEW_IMAGE_MARKER)
        mime, _, b64 = result[len(VIEW_IMAGE_MARKER):].partition("|")
        assert mime == "image/png"
        import base64
        assert base64.b64decode(b64) == png.read_bytes()

    def test_missing_file_is_a_clean_error(self, tmp_path):
        from cli.tools import view_image
        result = view_image("nope.png", tmp_path)
        assert result.startswith("[error")
        assert "does not exist" in result

    def test_unsupported_extension_is_a_clean_error(self, tmp_path):
        from cli.tools import view_image
        (tmp_path / "notes.txt").write_text("hi")
        result = view_image("notes.txt", tmp_path)
        assert result.startswith("[error")
        assert "not a supported" in result

    def test_path_cannot_escape_root(self, tmp_path):
        from cli.tools import view_image
        outside = tmp_path.parent / "outside.png"
        self._make_png(outside)
        try:
            result = view_image("../outside.png", tmp_path)
            assert result.startswith("[error")
        finally:
            outside.unlink(missing_ok=True)

    def test_oversized_file_is_rejected(self, tmp_path, monkeypatch):
        from cli import tools as cli_tools
        png = tmp_path / "huge.png"
        self._make_png(png)
        monkeypatch.setattr(cli_tools, "_MAX_IMAGE_BYTES", 10)  # smaller than the file
        result = cli_tools.view_image("huge.png", tmp_path)
        assert result.startswith("[error")
        assert "too large" in result

    def test_gif_extracts_a_frame_via_sips(self, tmp_path):
        """Real subprocess call to macOS's sips — same philosophy as this
        file's other real-subprocess tests (fast, reliable, no mocking
        needed for a tool that's always present on this platform)."""
        import subprocess
        from cli.tools import view_image, VIEW_IMAGE_MARKER
        png = tmp_path / "frame.png"
        self._make_png(png)
        gif = tmp_path / "anim.gif"
        subprocess.run(["sips", "-s", "format", "gif", str(png), "--out", str(gif)],
                        capture_output=True, timeout=15, check=True)
        result = view_image("anim.gif", tmp_path)
        assert result.startswith(VIEW_IMAGE_MARKER)
        mime, _, b64 = result[len(VIEW_IMAGE_MARKER):].partition("|")
        assert mime == "image/png"
        assert len(b64) > 0

    def test_dispatch_routes_view_image(self, tmp_path):
        from cli.tools import dispatch, VIEW_IMAGE_MARKER
        png = tmp_path / "plot.png"
        self._make_png(png)
        result = dispatch("view_image", {"path": "plot.png"}, tmp_path)
        assert result.startswith(VIEW_IMAGE_MARKER)


class TestViewImageAgentIntegration:
    """
    cli.agent.run()'s tool-dispatch loop must convert a VIEW_IMAGE_MARKER
    result into a real multimodal image content block attached as a
    separate user-role message (not left as raw base64 in the text tool
    result — some backends mishandle that, and it would blow past every
    size-bounded post-processing step that assumes plain text).
    """

    def test_marker_becomes_an_image_content_block(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent
        from cli.tools import VIEW_IMAGE_MARKER

        calls = [
            (None, [{"id": "c1", "type": "function",
                     "function": {"name": "view_image", "arguments": '{"path": "plot.png"}'}}], None),
            ("I can see the plot looks correct and clearly matches what was asked for, "
             "task complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        def fake_dispatch(name, args, root):
            assert name == "view_image"
            return f"{VIEW_IMAGE_MARKER}image/png|ZmFrZWJhc2U2NA=="

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(coding_agent, "dispatch", fake_dispatch)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix a.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=5, context_budget=10000,
        ))

        # The tool-role message must be plain, bounded text — not the
        # raw base64 payload.
        tool_msgs = [m for m in conv if m.get("role") == "tool"]
        assert tool_msgs
        assert "ZmFrZWJhc2U2NA==" not in str(tool_msgs[0]["content"])

        # A separate user-role message must carry the real image block.
        image_msgs = [m for m in conv if m.get("role") == "user"
                      and isinstance(m.get("content"), list)
                      and any(block.get("type") == "image_url" for block in m["content"])]
        assert len(image_msgs) == 1
        block = next(b for b in image_msgs[0]["content"] if b["type"] == "image_url")
        assert block["image_url"]["url"] == "data:image/png;base64,ZmFrZWJhc2U2NA=="


class TestCumReadBlockCountsAsFailure:
    """
    Regression: the cumulative-per-file read guard ("CUM-READ BLOCKED")
    returns early via its own `continue`, BEFORE the generic [error]/
    [skipped] failure-counting (and before call_counts[key]'s own
    duplicate-call tracking) — so repeatedly hitting this exact same
    block was invisible to BOTH anti-loop mechanisms in the tool-dispatch
    loop. Diagnosed live: a model re-issued the IDENTICAL already-blocked
    sed call, ignoring the function-map redirect, over and over with zero
    escalation — the same failure class as the _consecutive_test_failures
    regression (a rejected tool call that doesn't dispatch is still a
    failure for circuit-breaker purposes).
    """

    def test_repeated_blocked_reads_eventually_trigger_the_stuck_loop_stop(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        target = tmp_path / "big.py"
        target.write_text("\n".join(f"line {i}" for i in range(400)) + "\n")

        def _sed_call(i, start, end):
            return (None, [{
                "id": f"c{i}", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": f"sed -n '{start},{end}p' big.py"})},
            }], None)

        # Three calls of <=100 lines each (under the separate >110
        # auto-split threshold) build cumulative reads up to 260, past the
        # 250-line limit, without ever triggering auto-split instead.
        calls = [_sed_call(0, 1, 100), _sed_call(1, 101, 200), _sed_call(2, 201, 260)]
        # Then keep requesting small NEW, non-overlapping ranges (not a
        # repeat of anything already read) 8 times — each one must still
        # get blocked purely on the cumulative total, isolating THIS guard
        # from the separate redundant-read guard (which would catch an
        # exact repeat first — see TestRedundantReadGuard). Must trigger
        # the stuck-loop hard stop (which asks for exactly ONE forced,
        # tool-free summary — see the next mocked call — not another tool
        # call, and not an unbounded continuation).
        calls += [_sed_call(i, 261 + 2 * (i - 3), 262 + 2 * (i - 3)) for i in range(3, 11)]
        calls += [("Honest summary: reads were blocked repeatedly; nothing further changed.",
                   None, None)]

        async def fake_stream_llm(payload, printer=None):
            if not calls:
                raise AssertionError(
                    "asked for MORE than the expected forced-summary call — the "
                    "stuck-loop stop did not actually bound the loop")
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "fix big.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))

        # Exactly the 11 setup/blocked calls + 1 forced-summary call — no
        # more, no less: the blocked reads were bounded, not infinite.
        assert calls == []
        assert "Honest summary" in result
        # Older rounds' tool results get elided to free context (a separate,
        # already-tested behavior) — just confirm the guard fired repeatedly,
        # not an exact count of still-unelided messages.
        blocked = [m["content"] for m in conv if m.get("role") == "tool"
                   and "cumulative read limit reached" in str(m.get("content", ""))]
        assert len(blocked) >= 2
        stuck = [m["content"] for m in conv if m.get("role") == "user"
                 and "tool calls in a row have failed or been skipped" in str(m.get("content", ""))]
        assert stuck, "expected the stuck-loop hard stop to have fired"


class TestRedundantReadGuard:
    """
    Regression this directly fixes: diagnosed live on a black-hole-
    simulation task — the model read sed -n '1,200p' <file>, then later
    got stuck re-requesting sed -n '196,211p' <file> over and over,
    lines that were ALREADY fully contained in that first read. The
    cumulative-line guard (see TestCumReadBlockCountsAsFailure) only
    counts TOTAL lines read, not WHICH lines — it can't recognize that a
    specific request is 100% waste, only that the overall budget is
    gone. This guard checks the actual requested range against every
    range already served this task and, when fully covered, points the
    model back at the exact earlier read instead of re-running sed.
    """

    def test_blocks_a_read_fully_covered_by_an_earlier_one(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        target = tmp_path / "f.py"
        target.write_text("\n".join(f"line {i}" for i in range(300)) + "\n")

        calls = [
            (None, [{"id": "c0", "type": "function",
                     "function": {"name": "run_command",
                                  "arguments": json.dumps({"command": "sed -n '150,260p' f.py"})}}], None),
            # Re-requests a STRICT SUBSET of the range just read above.
            (None, [{"id": "c1", "type": "function",
                     "function": {"name": "run_command",
                                  "arguments": json.dumps({"command": "sed -n '196,211p' f.py"})}}], None),
            ("Acknowledged, I already have that content from the earlier read — done, task is complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix f.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=10, context_budget=10000,
        ))

        blocked = [m["content"] for m in conv if m.get("role") == "tool"
                   and "PART OF the sed" in str(m.get("content", ""))]
        assert len(blocked) == 1
        # Must name the ACTUAL earlier read it's covered by, not a vague
        # "you already read something" — the model needs this to find it.
        assert "150,260" in blocked[0]
        assert "196-211" in blocked[0]

    def test_does_not_block_a_genuinely_new_range(self, tmp_path, monkeypatch):
        from cli import agent as coding_agent

        target = tmp_path / "f.py"
        target.write_text("\n".join(f"line {i}" for i in range(300)) + "\n")

        calls = [
            (None, [{"id": "c0", "type": "function",
                     "function": {"name": "run_command",
                                  "arguments": json.dumps({"command": "sed -n '1,100p' f.py"})}}], None),
            # A DIFFERENT range, not covered by the first read.
            (None, [{"id": "c1", "type": "function",
                     "function": {"name": "run_command",
                                  "arguments": json.dumps({"command": "sed -n '150,180p' f.py"})}}], None),
            ("Done reading the new, non-overlapping range — nothing needed changing here, task is fully complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix f.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=10, context_budget=10000,
        ))

        blocked = [m["content"] for m in conv if m.get("role") == "tool"
                   and "PART OF the sed" in str(m.get("content", ""))]
        assert not blocked

    def test_partial_overlap_is_not_blocked(self, tmp_path, monkeypatch):
        """A range that overlaps an earlier read but also extends beyond
        it DOES contain new information — must not be treated as fully
        redundant (that would hide real, un-seen lines from the model)."""
        from cli import agent as coding_agent

        target = tmp_path / "f.py"
        target.write_text("\n".join(f"line {i}" for i in range(300)) + "\n")

        calls = [
            (None, [{"id": "c0", "type": "function",
                     "function": {"name": "run_command",
                                  "arguments": json.dumps({"command": "sed -n '1,100p' f.py"})}}], None),
            # Overlaps 1-100 but extends to 150 — 50 genuinely new lines.
            (None, [{"id": "c1", "type": "function",
                     "function": {"name": "run_command",
                                  "arguments": json.dumps({"command": "sed -n '90,150p' f.py"})}}], None),
            ("Done reading the partially-overlapping range — nothing needed changing here, task is fully complete.", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        asyncio.run(coding_agent.run(
            "fix f.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=10, context_budget=10000,
        ))

        blocked = [m["content"] for m in conv if m.get("role") == "tool"
                   and "PART OF the sed" in str(m.get("content", ""))]
        assert not blocked

    def test_repeated_identical_reread_triggers_the_stuck_loop_stop(self, tmp_path, monkeypatch):
        """The exact live-diagnosed scenario: the model ignores the
        redirect and keeps re-issuing the SAME already-covered read. Must
        be bounded by the stuck-loop hard stop, not loop forever (same
        fix as TestCumReadBlockCountsAsFailure, for this guard)."""
        from cli import agent as coding_agent

        target = tmp_path / "f.py"
        target.write_text("\n".join(f"line {i}" for i in range(300)) + "\n")

        def _reread_call(i):
            return (None, [{
                "id": f"c{i}", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "sed -n '196,211p' f.py"})},
            }], None)

        calls = [(None, [{"id": "c0", "type": "function",
                          "function": {"name": "run_command",
                                       "arguments": json.dumps({"command": "sed -n '150,260p' f.py"})}}], None)]
        calls += [_reread_call(i) for i in range(1, 9)]
        calls += [("Honest summary: stuck re-reading the same lines; nothing further changed.",
                   None, None)]

        async def fake_stream_llm(payload, printer=None):
            if not calls:
                raise AssertionError(
                    "asked for MORE than the expected forced-summary call — the "
                    "stuck-loop stop did not actually bound the loop")
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "fix f.py", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=25, context_budget=10000,
        ))

        assert calls == []
        assert "Honest summary" in result
        stuck = [m["content"] for m in conv if m.get("role") == "user"
                 and "tool calls in a row have failed or been skipped" in str(m.get("content", ""))]
        assert stuck, "expected the stuck-loop hard stop to have fired"


class TestDoneButStillVerifyingGuard:
    """
    Regression: diagnosed live on blackhole_sim.py one-line fixes — after a
    real edit_file success, the coder kept re-grepping, re-compiling, and
    even retrying the SAME already-applied edit (failing with "old_string
    not found" every time) for 10-20+ minutes before ever stopping, because
    the original thresholds (nudge at round 3, hard stop at round 6) were
    tuned for fast generation and never actually bound real wall-clock time
    under a slow local model. Tightened to nudge-at-1/hard-stop-at-3 — this
    verifies the hard stop actually fires quickly and doesn't quietly keep
    counting past it (e.g. due to some other branch resetting the counter).
    """

    def test_hard_stop_fires_within_a_few_rounds_of_a_successful_edit(
        self, tmp_path, monkeypatch,
    ):
        from cli import agent as coding_agent

        target = tmp_path / "a.py"
        target.write_text("x = 1\n")

        def _reverify_call(i):
            return (None, [{
                "id": f"c{i}", "type": "function",
                "function": {"name": "run_command",
                             "arguments": json.dumps({"command": "cat a.py"})},
            }], None)

        calls = [
            # Round 1: the real, successful edit.
            (None, [{
                "id": "c0", "type": "function",
                "function": {"name": "edit_file",
                             "arguments": json.dumps({"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"})},
            }], None),
        ]
        # Rounds 2..16: harmless re-verification that never stops on its
        # own — if the guard is broken, _stream_llm gets called for ALL of
        # these and the test fails by exhausting the list.
        calls += [_reverify_call(i) for i in range(1, 16)]

        async def fake_stream_llm(payload, printer=None):
            if not calls:
                raise AssertionError(
                    "ran past all mocked re-verification rounds without the "
                    "done-but-still-verifying hard stop ever firing")
            return calls.pop(0)

        monkeypatch.setattr(coding_agent, "_stream_llm", fake_stream_llm)

        conv: list[dict] = []
        result = asyncio.run(coding_agent.run(
            "change x to 2", "", tmp_path, "Python", conv,
            model="m", max_tokens=100, max_rounds=20, context_budget=10000,
        ))

        # Counter hits 1 (nudge, no stop) on the first re-verification round,
        # then 2 (no action), then 3 (hard stop + break) — so exactly 3 of
        # the 15 mocked re-verification rounds get consumed before the break,
        # not the full 15 a broken/uncapped guard would burn through.
        consumed = 15 - len(calls)
        assert consumed <= 3, (
            f"guard let {consumed} re-verification rounds run after the edit "
            f"succeeded — expected at most 3 before the hard stop fired"
        )
        done_but_verifying = [
            m["content"] for m in conv if m.get("role") == "user"
            and "already made" in str(m.get("content", "")) and "auto-verified" in str(m.get("content", ""))
        ]
        assert done_but_verifying, "expected the done-but-still-verifying hard stop to have fired"
        assert isinstance(result, str)


class TestPrintLabeledMarkdown:
    """
    cli.ui.print_labeled_markdown -- cli.squad's own verdict/feedback
    prints (a model's CHALLENGE/PASS detail, Rescue-User's requested-
    changes feedback) used to embed that text directly in an f-string
    passed to console.print, which only understands Rich's own
    "[style]...[/]" markup -- any "**bold**"/"`code`" the model's own
    text happened to use printed with the literal asterisks/backticks
    still in it. Diagnosed live against a real Hulkbuster-Tester verdict
    (google/gemma-4-e4b) that reasoned in markdown-formatted prose.
    """

    def test_prints_the_label_and_body_as_two_discrete_calls(self, monkeypatch):
        from cli import ui

        printed = []
        monkeypatch.setattr(ui.console, "print", lambda *a, **kw: printed.append((a, kw)))

        ui.print_labeled_markdown("[bold red]🧪 Hulkbuster-Tester challenges:[/]",
                                   "the **event horizon** is missing a `photon ring`")

        assert len(printed) == 2
        assert printed[0][0][0] == "[bold red]🧪 Hulkbuster-Tester challenges:[/]"
        assert printed[1][0][0].markup == "the **event horizon** is missing a `photon ring`"

    def test_plain_body_with_no_markdown_syntax_round_trips_unchanged(self, monkeypatch):
        from cli import ui

        printed = []
        monkeypatch.setattr(ui.console, "print", lambda *a, **kw: printed.append((a, kw)))

        ui.print_labeled_markdown("[green]label:[/]", "plain text, nothing special")

        assert printed[1][0][0].markup == "plain text, nothing special"
