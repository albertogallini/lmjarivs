"""
Quality-gate tests for the coding agent, grounded in a real production failure.

INCIDENT: The agent was asked to "fix the three worst inefficiencies" in
functions_aggregation.py. Instead it:
  1. Renamed constants from UPPER_CASE → MixedCase without verifying they exist
     (fields.FIELD_EVAL_RETURN → fields.Field_Eval_Return — wrong, file uses UPPER_CASE)
  2. Introduced a NameError: `return portfolio_r, buckets_dicts`
     (buckets_dicts was never defined; parameter is named buckets_r)
  3. Extracted a helper function instead of fixing the O(n×metrics) groupby.apply() loop
     — refactoring, not optimisation
  4. Reorganised imports even though the task said "remove inefficiency"

These tests pin each failure mode so the agent's guards catch them.
Code snippets below are extracted verbatim from the original file.
"""
import sys, textwrap, tempfile
from pathlib import Path

sys.path.insert(0, ".")

import pytest
from cli.agent import _auto_syntax_check, _build_system


# ── real code extracts from functions_aggregation.py ─────────────────────────

# The original correct function (verbatim from backup)
ORIGINAL_ADJUST_RETURNS_DICTS = textwrap.dedent("""\
    def adjust_returns_dicts(portfolio_r: dict, buckets_r: dict):
        RETURN_KEYS = [
            "FIELD_EVAL_RETURN", "FIELD_EVAL_RETURN_LCL_CCY",
            "FIELD_EVAL_CCY_RETURN", "FIELD_EVAL_RETURN_HLDS",
        ]
        if portfolio_r:
            for key, value in portfolio_r.items():
                if key in RETURN_KEYS:
                    portfolio_r[key] = [(v - 1) * 100 if v is not None else None for v in value]
                else:
                    portfolio_r[key] = [v if v is not None else None for v in value]

        if buckets_r:
            for bucket_name, bucket_data in buckets_r.items():
                for key, value in bucket_data.items():
                    if key in RETURN_KEYS:
                        buckets_r[bucket_name][key] = [(v - 1) * 100 if v is not None else None for v in value]
                    else:
                        buckets_r[bucket_name][key] = [v if v is not None else None for v in value]

        return portfolio_r, buckets_r   # ← correct: returns the parameter name
""")

# Agent's buggy version: `buckets_dicts` is undefined (parameter is `buckets_r`)
BUGGY_ADJUST_RETURNS_DICTS = textwrap.dedent("""\
    def adjust_returns_dicts(portfolio_r: dict, buckets_r: dict):
        RETURN_KEYS = [
            "FIELD_EVAL_RETURN", "FIELD_EVAL_RETURN_LCL_CCY",
        ]
        if portfolio_r:
            for key, value in portfolio_r.items():
                if key in RETURN_KEYS:
                    portfolio_r[key] = [(v - 1) * 100 if v is not None else None for v in value]
                else:
                    portfolio_r[key] = [v if v is not None else None for v in value]

        if buckets_r:
            for bucket_name, bucket_data in buckets_r.items():
                for key, value in bucket_data.items():
                    buckets_r[bucket_name][key] = [v if v is not None else None for v in value]

        return portfolio_r, buckets_dicts   # ← BUG: buckets_dicts not defined
""")

# The real per-metric inefficiency: groupby.apply() called once per metric
# Extracted from aggregate() lines ~170-185 of functions_aggregation.py
INEFFICIENT_PER_METRIC_LOOP = textwrap.dedent("""\
    # INEFFICIENT: O(metrics × dates) — apply() traverses all groups per metric
    for metric in metrics:
        result = daily_snapshots.apply(
            lambda x: aggregate_metrics_on_single_period_snapshot(
                x.reset_index(drop=True),
                metric,
                portfolio_series_denominator,
                bucket=False,
            ),
            include_groups=True,
        )
        portfolio_series[metric] = result.tolist()
""")

# The real .loc[] inefficiency: linear scan of denominator df per snapshot date
# Extracted from compute_weights_and_ctr() and aggregate_metrics_on_single_period_snapshot()
INEFFICIENT_LOC_LOOKUP = textwrap.dedent("""\
    # INEFFICIENT: O(dates) linear scan per snapshot call → O(dates²) total
    snapshot_date = snapshot["date"].values[0]
    denom = portfolio_series_denominator.loc[
        portfolio_series_denominator["date"] == snapshot_date,
        "DENOM_TOTAL_RETURN_BASIS",
    ].values[0]
""")

# What an EFFICIENT version of the .loc[] lookup looks like
EFFICIENT_LOC_LOOKUP = textwrap.dedent("""\
    # EFFICIENT: O(1) dict lookup, built once before the loop
    # denom_map = dict(zip(df["date"], df["DENOM_TOTAL_RETURN_BASIS"]))
    snapshot_date = snapshot["date"].values[0]
    denom = denom_map[snapshot_date]
""")


# ── _auto_syntax_check: NameError detection ───────────────────────────────────

class TestAutoSyntaxCheckNameErrors:

    def _write_and_check(self, code: str, root: Path) -> str | None:
        f = root / "fragment.py"
        f.write_text(code)
        return _auto_syntax_check("fragment.py", root)

    def test_catches_undefined_buckets_dicts(self, tmp_path):
        """The exact NameError the agent introduced: buckets_dicts not defined."""
        result = self._write_and_check(BUGGY_ADJUST_RETURNS_DICTS, tmp_path)
        assert result is not None, "auto-check should catch undefined buckets_dicts"
        assert "buckets_dicts" in result.lower() or "undefined" in result.lower() \
               or "UNDEFINED" in result

    def test_accepts_original_correct_function(self, tmp_path):
        """Original code with buckets_r (the parameter name) must pass."""
        result = self._write_and_check(ORIGINAL_ADJUST_RETURNS_DICTS, tmp_path)
        # either None (non-checkable) or "syntax OK"
        assert result is None or "syntax OK" in result, \
            f"original correct code failed check: {result}"

    def test_catches_plain_undefined_variable(self, tmp_path):
        code = "def f(x):\n    return undefined_var\n"
        result = self._write_and_check(code, tmp_path)
        assert result is not None
        assert "undefined" in result.lower() or "UNDEFINED" in result.lower()

    def test_catches_syntax_error(self, tmp_path):
        code = "def broken(:\n    pass\n"
        result = self._write_and_check(code, tmp_path)
        assert result is not None
        assert "SYNTAX ERROR" in result or "syntax" in result.lower()

    def test_accepts_valid_python(self, tmp_path):
        code = textwrap.dedent("""\
            def add(a, b):
                return a + b
        """)
        result = self._write_and_check(code, tmp_path)
        assert result is None or "syntax OK" in result

    def test_catches_typo_in_return_variable(self, tmp_path):
        """Renaming a return value to a non-existent name is a common agent mistake."""
        code = textwrap.dedent("""\
            def process(items: list, results: dict):
                for item in items:
                    results[item] = item * 2
                return items, resultz   # typo: resultz not defined
        """)
        result = self._write_and_check(code, tmp_path)
        assert result is not None, "typo in return variable should be caught"


# ── scope discipline: detect forbidden changes ────────────────────────────────

class TestScopeDiscipline:
    """
    Verify that helpers can detect when the agent violated scope:
    - renamed a constant that wasn't part of the task
    - changed import order
    - added new top-level functions that weren't requested
    """

    def _import_lines(self, code: str) -> list[str]:
        return [l.strip() for l in code.splitlines()
                if l.strip().startswith(("import ", "from "))]

    def _top_level_defs(self, code: str) -> list[str]:
        return [l.strip() for l in code.splitlines()
                if l.startswith("def ") or l.startswith("class ")]

    def test_import_order_change_is_detectable(self):
        original = "import os\nimport sys\nimport json\n"
        modified = "import json\nimport os\nimport sys\n"
        assert self._import_lines(original) != self._import_lines(modified), \
            "import reorder should be detectable"

    def test_new_function_added_is_detectable(self):
        original = "def existing(): pass\n"
        # Agent added _compute_return_from_components — not requested
        modified = "def _new_helper(): pass\ndef existing(): pass\n"
        orig_defs = self._top_level_defs(original)
        new_defs  = self._top_level_defs(modified)
        added = set(new_defs) - set(orig_defs)
        assert added, "new function addition should be detectable"
        assert any("_new_helper" in d for d in added)

    def test_constant_rename_is_detectable(self):
        """
        Agent renamed fields.FIELD_EVAL_RETURN → fields.Field_Eval_Return
        The old name must still be present in original but absent in modified.
        """
        original = "x = fields.FIELD_EVAL_RETURN\n"
        modified = "x = fields.Field_Eval_Return\n"   # wrong casing change
        assert "FIELD_EVAL_RETURN" in original
        assert "FIELD_EVAL_RETURN" not in modified, \
            "rename of FIELD_EVAL_RETURN should be detectable by grep"

    def test_original_field_names_are_upper_case(self):
        """Verify the real file uses UPPER_CASE, not MixedCase."""
        src = Path("/Users/albertogallini/pythonprj/oport_public/oport/functions/functions_aggregation.py")
        if not src.exists():
            pytest.skip("oport_public not available")
        text = src.read_text()
        # The original codebase uses these UPPER_CASE names
        assert "fields.FIELD_EVAL_RETURN" in text or "FIELD_EVAL_RETURN" in text
        assert "fields.FIELD_DATE" in text or "FIELD_DATE" in text
        # The agent's MixedCase variants should NOT be present after restore
        assert "fields.Field_Eval_Return" not in text, \
            "MixedCase field name found — original was not restored correctly"
        assert "fields.Field_Date" not in text, \
            "MixedCase Field_Date found — agent's changes were not reverted"


# ── efficiency task rules ─────────────────────────────────────────────────────

class TestEfficiencyTaskRules:
    """
    Verify the system prompt encodes the right rules and that helpers
    can distinguish real optimisations from cosmetic refactoring.
    """

    def _system(self) -> str:
        return _build_system("", Path("/tmp"), "Python", context_budget=32000)

    def test_system_prompt_forbids_renaming(self):
        sys = self._system()
        assert "rename" in sys.lower(), \
            "system prompt must warn against renaming constants"

    def test_system_prompt_requires_grep_before_names(self):
        sys = self._system()
        assert "grep" in sys.lower(), \
            "system prompt must require grepping before using any name"

    def test_system_prompt_requires_import_check_after_write(self):
        sys = self._system()
        assert "py_compile" in sys or "import" in sys.lower(), \
            "system prompt must require syntax/import check after write_file"

    def test_system_prompt_distinguishes_refactor_from_optimise(self):
        sys = self._system()
        assert "refactor" in sys.lower(), \
            "system prompt must warn that extracting helpers ≠ optimisation"

    def test_system_prompt_contains_real_failure_example(self):
        sys = self._system()
        assert "buckets_dicts" in sys, \
            "system prompt must embed the real NameError example from the incident"

    def test_system_prompt_mentions_loc_pattern(self):
        sys = self._system()
        assert ".loc" in sys or "dict lookup" in sys.lower() or "denom_map" in sys, \
            "system prompt must show the .loc[] → dict pattern as the right efficiency fix"

    def test_system_prompt_mentions_groupby_apply_pattern(self):
        sys = self._system()
        assert "groupby" in sys.lower() or "apply" in sys.lower() or "per-metric" in sys.lower(), \
            "system prompt must mention the per-metric groupby.apply() as the real bottleneck"

    def test_extract_shows_real_bottleneck_is_outer_loop(self):
        """
        Confirm the per-metric loop (the real bottleneck) is recognisable:
        groupby.apply() is called ONCE PER METRIC, not once total.
        """
        assert "for metric in metrics:" in INEFFICIENT_PER_METRIC_LOOP
        assert "daily_snapshots.apply(" in INEFFICIENT_PER_METRIC_LOOP
        # The efficient fix moves the apply() call outside the metric loop
        assert "for metric in metrics:" not in EFFICIENT_LOC_LOOKUP

    def test_extract_shows_loc_scan_is_linear_per_call(self):
        """.loc[] equality filter scans the whole DataFrame each call."""
        assert 'portfolio_series_denominator["date"] ==' in INEFFICIENT_LOC_LOOKUP
        # Efficient version uses dict lookup
        assert "denom_map[snapshot_date]" in EFFICIENT_LOC_LOOKUP
        assert ".loc[" not in EFFICIENT_LOC_LOOKUP


# ── auto_syntax_check integration with write_file path ───────────────────────

class TestAutoSyntaxCheckIntegration:

    def test_check_returns_syntax_ok_for_clean_module(self, tmp_path):
        code = textwrap.dedent("""\
            def compute(a: float, b: float) -> float:
                return a + b

            def main():
                print(compute(1.0, 2.0))
        """)
        (tmp_path / "clean.py").write_text(code)
        result = _auto_syntax_check("clean.py", tmp_path)
        assert result is None or "syntax OK" in result

    def test_check_returns_none_for_non_python_file(self, tmp_path):
        (tmp_path / "data.json").write_text('{"key": "value"}')
        result = _auto_syntax_check("data.json", tmp_path)
        assert result is None

    def test_check_returns_none_for_markdown(self, tmp_path):
        (tmp_path / "README.md").write_text("# Hello\nworld\n")
        result = _auto_syntax_check("README.md", tmp_path)
        assert result is None

    def test_check_handles_absolute_path(self, tmp_path):
        f = tmp_path / "abs.py"
        f.write_text("x = 1\n")
        result = _auto_syntax_check(str(f), tmp_path)
        assert result is None or "syntax OK" in result

    def test_check_handles_missing_file_gracefully(self, tmp_path):
        # Should not raise; returns an error string or None
        try:
            result = _auto_syntax_check("nonexistent.py", tmp_path)
            # If it returns, it should be None or an error string
            assert result is None or isinstance(result, str)
        except Exception as e:
            pytest.fail(f"_auto_syntax_check raised on missing file: {e}")
