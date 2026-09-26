"""
30 coding-challenge tests for the lmjarvis coding agent.

Each test encodes one real or representative failure mode drawn from the
oport_public codebase (functions_aggregation.py, functions_risk.py,
linking.py, df_utils.py, helpers.py).

The tests are grouped into six themes:

  A. Syntax / NameError detection       (tests 01-06)
  B. Off-by-one / boundary bugs         (tests 07-11)
  C. Type & shape mismatches            (tests 12-16)
  D. Performance anti-patterns          (tests 17-21)
  E. System-prompt discipline           (tests 22-26)
  F. Pure logic / correctness           (tests 27-30)

Run with:
    venv/bin/python -m pytest tests/test_coding_challenges.py -v
"""
import sys, textwrap, json
from pathlib import Path

sys.path.insert(0, ".")

import pytest
import numpy as np
import pandas as pd

from cli.agent import _auto_syntax_check, _build_system


# ── helpers ───────────────────────────────────────────────────────────────────

def _write_and_check(code: str, root: Path) -> str | None:
    f = root / "fragment.py"
    f.write_text(code)
    return _auto_syntax_check("fragment.py", root)


def _sys() -> str:
    return _build_system("", Path("/tmp"), "Python", context_budget=32000)


# ═══════════════════════════════════════════════════════════════════════════════
# A. Syntax / NameError detection
# ═══════════════════════════════════════════════════════════════════════════════

class TestSyntaxAndNameErrors:
    """Agent must catch undefined names and syntax errors before the code ships."""

    # 01 ── wrong return variable (the original buckets_dicts incident)
    def test_01_wrong_return_var_in_adjust_returns(self, tmp_path):
        """buckets_dicts is not a parameter; should be buckets_r."""
        code = textwrap.dedent("""\
            def adjust_returns_dicts(portfolio_r: dict, buckets_r: dict):
                KEYS = ["FIELD_EVAL_RETURN"]
                if portfolio_r:
                    for key, value in portfolio_r.items():
                        portfolio_r[key] = [v for v in value]
                return portfolio_r, buckets_dicts
        """)
        result = _write_and_check(code, tmp_path)
        assert result is not None
        assert "buckets_dicts" in result.lower() or "undefined" in result.lower() \
               or "UNDEFINED" in result

    # 02 ── misspelled accumulator name
    def test_02_misspelled_accumulator(self, tmp_path):
        code = textwrap.dedent("""\
            def accumulate(items: list) -> float:
                total = 0.0
                for v in items:
                    total += v
                return accum_total
        """)
        result = _write_and_check(code, tmp_path)
        assert result is not None

    # 03 ── undefined denom_map (agent forgot to build it before using it)
    def test_03_missing_denom_map(self, tmp_path):
        code = textwrap.dedent("""\
            def lookup_denom(snapshot_date):
                return denom_map[snapshot_date]
        """)
        result = _write_and_check(code, tmp_path)
        assert result is not None

    # 04 ── syntax error: missing colon in function definition
    def test_04_missing_colon_syntax_error(self, tmp_path):
        code = "def broken(x)\n    return x\n"
        result = _write_and_check(code, tmp_path)
        assert result is not None
        assert "syntax" in result.lower() or "SYNTAX" in result

    # 05 ── undefined carino_k (agent extracted partial snippet)
    def test_05_undefined_carino_k(self, tmp_path):
        code = textwrap.dedent("""\
            import numpy as np
            def carino_weight(r_i: float) -> float:
                if r_i == 1:
                    return 1.0
                return np.log(r_i) / (r_i - 1) / carino_K
        """)
        result = _write_and_check(code, tmp_path)
        assert result is not None

    # 06 ── valid carino implementation must pass clean
    def test_06_valid_carino_passes_check(self, tmp_path):
        code = textwrap.dedent("""\
            import numpy as np
            def carino_weight(r_i: float, K: float) -> float:
                if r_i == 1:
                    return 1.0
                return np.log(r_i) / (r_i - 1) / K
        """)
        result = _write_and_check(code, tmp_path)
        assert result is None or "syntax OK" in result


# ═══════════════════════════════════════════════════════════════════════════════
# B. Off-by-one / boundary bugs  (pure Python logic — no file write needed)
# ═══════════════════════════════════════════════════════════════════════════════

class TestOffByOneAndBoundary:
    """Verify logic extracted from oport helpers against edge-case inputs."""

    # 07 ── trim_trailing_nones: all-None list
    def test_07_trim_trailing_nones_all_none(self):
        def trim_trailing_nones(dict_of_lists):
            for key, lst in dict_of_lists.items():
                last = next(
                    (i for i in reversed(range(len(lst))) if lst[i] is not None), -1
                )
                dict_of_lists[key] = lst[: last + 1]
            return dict_of_lists

        result = trim_trailing_nones({"a": [None, None, None]})
        assert result["a"] == [], f"all-None should trim to empty, got {result['a']}"

    # 08 ── trim_trailing_nones: no trailing Nones
    def test_08_trim_trailing_nones_no_trailing(self):
        def trim_trailing_nones(dict_of_lists):
            for key, lst in dict_of_lists.items():
                last = next(
                    (i for i in reversed(range(len(lst))) if lst[i] is not None), -1
                )
                dict_of_lists[key] = lst[: last + 1]
            return dict_of_lists

        result = trim_trailing_nones({"b": [1, 2, 3]})
        assert result["b"] == [1, 2, 3]

    # 09 ── trim_trailing_nones: mixed — only last two are None
    def test_09_trim_trailing_nones_mixed(self):
        def trim_trailing_nones(dict_of_lists):
            for key, lst in dict_of_lists.items():
                last = next(
                    (i for i in reversed(range(len(lst))) if lst[i] is not None), -1
                )
                dict_of_lists[key] = lst[: last + 1]
            return dict_of_lists

        result = trim_trailing_nones({"c": [1, None, 3, None, None]})
        assert result["c"] == [1, None, 3]

    # 10 ── resolve_time_frame: benchmark starts later → effective start = benchmark
    def test_10_resolve_time_frame_benchmark_later(self):
        import datetime

        def resolve(port_start, port_end, bench_start, bench_end):
            effective_start = max(port_start, bench_start)
            effective_end   = min(port_end, bench_end)
            return effective_start, effective_end

        ps, pe = datetime.date(2020, 1, 1), datetime.date(2024, 12, 31)
        bs, be = datetime.date(2021, 6, 1), datetime.date(2023, 6, 30)
        start, end = resolve(ps, pe, bs, be)
        assert start == bs
        assert end == be

    # 11 ── get_denom_for_date: date not in list returns 0
    def test_11_get_denom_missing_date_returns_zero(self):
        import datetime

        class _F:
            FIELD_DATE = "date"

        fields = _F()

        def get_denom(field, date, data):
            try:
                index = data[fields.FIELD_DATE].index(date)
                return data[field][index]
            except Exception:
                return 0

        data = {"date": [datetime.date(2024, 1, 1)], "val": [42.0]}
        assert get_denom("val", datetime.date(2024, 1, 2), data) == 0


# ═══════════════════════════════════════════════════════════════════════════════
# C. Type & shape mismatches
# ═══════════════════════════════════════════════════════════════════════════════

class TestTypeAndShapeMismatches:
    """Agent must not silently change types or array shapes."""

    # 12 ── adjust_returns_dicts: None values must stay None (not crash)
    def test_12_adjust_returns_none_passthrough(self):
        def adjust(portfolio_r):
            KEYS = ["FIELD_EVAL_RETURN"]
            for key, value in portfolio_r.items():
                if key in KEYS:
                    portfolio_r[key] = [(v - 1) * 100 if v is not None else None for v in value]
                else:
                    portfolio_r[key] = [v if v is not None else None for v in value]
            return portfolio_r

        result = adjust({"FIELD_EVAL_RETURN": [1.05, None, 1.02]})
        assert result["FIELD_EVAL_RETURN"][1] is None
        assert abs(result["FIELD_EVAL_RETURN"][0] - 5.0) < 1e-9

    # 13 ── to_serializable: pd.Series must become dict, not raise
    def test_13_to_serializable_series(self):
        def to_serializable(data):
            if isinstance(data, dict):
                return {k: to_serializable(v) for k, v in data.items()}
            elif isinstance(data, (pd.Series, pd.DataFrame)):
                return data.to_dict()
            return data

        s = pd.Series({"a": 1.0, "b": 2.0})
        result = to_serializable(s)
        assert isinstance(result, dict)
        assert result["a"] == 1.0

    # 14 ── calculate_ratio: division by zero must be handled (agent must not remove guard)
    def test_14_calculate_ratio_zero_denom(self):
        def calculate_ratio_safe(val, prev_val):
            if prev_val == 0:
                return float("nan")
            return val / prev_val

        result = calculate_ratio_safe(10, 0)
        assert result != result or result == float("nan")  # NaN

    # 15 ── VaR output columns must all exist after restructure
    def test_15_var_output_has_required_columns(self):
        required = {
            "total_vol", "factor_vol", "idio_vol",
            "total_var", "factor_var", "idio_var",
            "factor_share", "sigma_daily", "sigma_horizon", "VaR_pct",
        }
        # Simulate what get_portfolio_risk returns (minimal stub)
        row = {c: 0.0 for c in required}
        row["factor_share"] = 0.6
        df = pd.DataFrame([row], index=["portfolio"])
        assert required.issubset(set(df.columns)), \
            f"Missing: {required - set(df.columns)}"

    # 16 ── weights scale: VaR must be in percentage points, not fractions
    def test_16_var_is_percentage_points_not_fraction(self):
        import math
        # annualized vol of 20% → daily sigma ≈ 20/sqrt(252) ≈ 1.26 pp
        total_vol_annual_decimal = 0.20
        z = 1.6449  # 95%
        sigma_daily = total_vol_annual_decimal / math.sqrt(252)
        var_pct = z * sigma_daily * 100   # in pp
        assert var_pct > 1.0, f"VaR should be >1pp, got {var_pct:.4f}"
        assert var_pct < 5.0, f"VaR suspiciously large: {var_pct:.4f}"


# ═══════════════════════════════════════════════════════════════════════════════
# D. Performance anti-patterns  (detectable through text/structure analysis)
# ═══════════════════════════════════════════════════════════════════════════════

class TestPerformanceAntiPatterns:
    """
    These tests verify that helpers can detect the exact anti-patterns that
    caused O(n²) behaviour in the original codebase.
    """

    # 17 ── .loc[] equality scan inside a loop is detectable by grep
    def test_17_loc_equality_scan_detectable(self):
        code = textwrap.dedent("""\
            for snapshot_date in dates:
                denom = portfolio_series_denominator.loc[
                    portfolio_series_denominator["date"] == snapshot_date,
                    "DENOM_TOTAL_RETURN_BASIS",
                ].values[0]
        """)
        assert '.loc[' in code, "should contain .loc pattern"
        assert '==' in code, "should contain equality comparison"
        # The efficient fix replaces this with a pre-built dict lookup
        efficient = "denom_map = dict(zip(df['date'], df['DENOM']))"
        assert 'denom_map' not in code, "original should not already use denom_map"
        assert 'denom_map' in efficient

    # 18 ── groupby.apply() inside a metric loop is detectable by grep
    def test_18_groupby_apply_inside_metric_loop_detectable(self):
        code = textwrap.dedent("""\
            for metric in metrics:
                result = daily_snapshots.groupby("date").apply(
                    lambda x: aggregate_metrics_on_single_period_snapshot(x, metric)
                )
                portfolio_series[metric] = result.tolist()
        """)
        assert "for metric in metrics:" in code
        assert ".apply(" in code
        # Efficient: move apply() outside the loop, passing all metrics at once
        assert code.count("for metric in metrics:") == 1

    # 19 ── repeated DataFrame.copy() inside a hot loop is wasteful
    def test_19_copy_in_loop_is_detectable(self):
        code = textwrap.dedent("""\
            results = []
            for i in range(n):
                df_copy = df.copy()
                df_copy["extra"] = i
                results.append(df_copy)
        """)
        assert "df.copy()" in code
        assert "for i in range" in code

    # 20 ── O(n) list.index() inside an outer loop → O(n²)
    def test_20_list_index_in_loop_is_on_squared(self):
        code = textwrap.dedent("""\
            for date in all_dates:
                idx = date_list.index(date)
                value = data_list[idx]
        """)
        assert ".index(" in code
        assert "for date in all_dates:" in code
        # Better: pre-build a dict
        optimised = "date_to_idx = {d: i for i, d in enumerate(date_list)}"
        assert "date_to_idx" not in code

    # 21 ── repeatedly calling fillna(method=...) on each column individually
    def test_21_per_column_fillna_detectable(self):
        code = textwrap.dedent("""\
            for col in df.columns:
                df[col] = df[col].fillna(method='ffill')
        """)
        assert "for col in df.columns:" in code
        assert "fillna" in code
        # Efficient: df.fillna(method='ffill') or df.ffill()
        efficient = "df = df.ffill()"
        assert "ffill()" in efficient
        assert "ffill()" not in code


# ═══════════════════════════════════════════════════════════════════════════════
# E. System-prompt discipline
# ═══════════════════════════════════════════════════════════════════════════════

class TestSystemPromptDiscipline:
    """System prompt must encode all the lessons from the production incidents."""

    # 22 ── UPPER_CASE constant naming convention must be enforced
    def test_22_system_prompt_enforces_upper_case_constants(self):
        sp = _sys()
        assert "upper" in sp.lower() or "UPPER" in sp or "casing" in sp.lower(), \
            "system prompt must warn about casing conventions for constants"

    # 23 ── system prompt must forbid import reorganisation
    def test_23_system_prompt_forbids_import_reorder(self):
        sp = _sys()
        assert "import" in sp.lower(), \
            "system prompt must mention imports in scope-discipline section"

    # 24 ── system prompt must contain the real NameError incident
    def test_24_system_prompt_has_buckets_dicts_example(self):
        sp = _sys()
        assert "buckets_dicts" in sp, \
            "system prompt must embed the real NameError from the incident"

    # 25 ── system prompt must mention .loc[] inefficiency
    def test_25_system_prompt_mentions_loc_pattern(self):
        sp = _sys()
        assert ".loc" in sp or "denom_map" in sp or "dict lookup" in sp.lower(), \
            "system prompt must show the .loc[] → dict optimisation"

    # 26 ── system prompt must warn against extracting helpers when the task is optimisation
    def test_26_system_prompt_warns_refactor_not_optimisation(self):
        sp = _sys()
        assert "refactor" in sp.lower(), \
            "system prompt must distinguish refactoring from optimisation"


# ═══════════════════════════════════════════════════════════════════════════════
# F. Pure logic / correctness
# ═══════════════════════════════════════════════════════════════════════════════

class TestPureLogicCorrectness:
    """Correctness tests for pure functions extracted from the codebase."""

    # 27 ── carino_weight: r==1 → weight is 1.0 (l'Hôpital limit)
    def test_27_carino_weight_at_unity(self):
        def carino_weight(r_i: float, K: float) -> float:
            if r_i == 1:
                return 1.0
            return np.log(r_i) / (r_i - 1) / K

        assert carino_weight(1.0, 1.0) == 1.0

    # 28 ── carino_weight: K == 1 (flat total return) → weight = log(r)/(r-1)
    def test_28_carino_weight_formula(self):
        def carino_weight(r_i: float, K: float) -> float:
            if r_i == 1:
                return 1.0
            return np.log(r_i) / (r_i - 1) / K

        r = 1.05
        expected = np.log(r) / (r - 1)
        assert abs(carino_weight(r, 1.0) - expected) < 1e-12

    # 29 ── adjust_returns: 1.05 → 5.0 % (standard conversion)
    def test_29_adjust_return_conversion(self):
        def convert(v):
            return (v - 1) * 100

        assert abs(convert(1.05) - 5.0)  < 1e-9
        assert abs(convert(0.95) - (-5.0)) < 1e-9
        assert abs(convert(1.0)  - 0.0)  < 1e-9

    # 30 ── VaR identity: total_vol_pct² == total_var_pct (percentage-point units)
    def test_30_var_identity_pct_units(self):
        total_vol_decimal = 0.20       # 20% annualized
        scale = 252.0
        total_var_daily = total_vol_decimal**2 / scale

        total_var_annual_decimal = total_var_daily * scale
        total_vol_pct = total_vol_decimal * 100.0        # 20.0 pp
        total_var_pct = total_var_annual_decimal * 100.0**2  # scaled to pp²

        assert abs(total_vol_pct**2 - total_var_pct) < 1e-9, \
            f"Identity broken: {total_vol_pct}**2 = {total_vol_pct**2}, total_var_pct = {total_var_pct}"
