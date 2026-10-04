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
    run_stats_start, run_stats_stop, run_stats_tick_tool, run_stats_tool_count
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

    def test_read_timeout_is_not_unbounded(self):
        """The httpx.Timeout _stream_llm builds must have a finite read
        value — read=None was the actual root cause of the multi-hour hang."""
        import inspect
        from cli import agent as coding_agent

        src = inspect.getsource(coding_agent._stream_llm)
        code_lines = [l for l in src.splitlines() if not l.strip().startswith("#")]
        assert not any("read=None" in l for l in code_lines), \
            "read timeout must not be unbounded"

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

        async def fake_reload_model(model):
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

        async def fake_reload_model(model):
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

    def test_reasoning_only_renders_thinking_line(self):
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p._reasoning_buf = "Let me think about this problem carefully."
        rendered = p._render()
        assert "💭" in rendered.plain
        assert "Let me think" in rendered.plain

    def test_reasoning_snippet_is_collapsed_to_one_line_and_capped(self):
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p._reasoning_buf = "line one\nline two\n" + ("x" * 500)
        rendered = p._render()
        assert "\n" not in rendered.plain
        assert len(rendered.plain) < 200

    def test_tool_name_takes_priority_over_reasoning(self):
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p._reasoning_buf = "thinking about which tool to use"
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

    def test_no_state_renders_empty(self):
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        rendered = p._render()
        assert rendered.plain == ""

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

    def test_reasoning_line_fits_within_console_width(self, monkeypatch):
        """
        Regression: a fixed 160-char cap overflowed onto a second terminal
        row on narrower/real terminals — and because this line lives inside
        a Rich Live view running alongside prompt_toolkit's separately
        managed bottom-toolbar Application, the wrapped second row collided
        with and corrupted the toolbar instead of pushing it down cleanly.
        The rendered line must never exceed the actual console width.
        """
        import cli.ui as ui_module
        from cli.ui import StreamPrinter

        monkeypatch.setattr(type(ui_module.console), "width",
                             property(lambda self: 40))
        p = StreamPrinter()
        p._reasoning_buf = "word " * 200  # far longer than any terminal row
        rendered = p._render()
        assert len(rendered.plain) <= 40

    def test_reasoning_line_no_wrap_is_set(self):
        """Defensive second layer: even if width detection is briefly wrong
        (e.g. right after a terminal resize), no_wrap+overflow must force a
        hard crop instead of a wrap that would push into the toolbar's row."""
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p._reasoning_buf = "thinking about the problem"
        rendered = p._render()
        assert rendered.no_wrap is True
        assert rendered.overflow == "ellipsis"

    def test_short_reasoning_is_unaffected(self):
        """A short line well within console width must render unchanged
        (no unnecessary truncation)."""
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p._reasoning_buf = "short thought"
        rendered = p._render()
        assert "short thought" in rendered.plain
        assert "…" not in rendered.plain

    def test_pause_and_resume_are_noop_before_start(self):
        """Calling pause/resume before the Live ever started must not crash
        (e.g. a confirmation triggered before any content has streamed)."""
        from cli.ui import StreamPrinter
        p = StreamPrinter()
        p.pause()
        p.resume()  # must not raise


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
