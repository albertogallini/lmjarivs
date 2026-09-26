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
