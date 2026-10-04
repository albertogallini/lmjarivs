"""
30 LLM-driven coding-challenge integration tests.

Each test:
  1. Creates a temporary directory with a real Python file containing a
     specific bug, inefficiency, or missing feature drawn from the
     oport_public codebase patterns.
  2. Calls cli.agent.run() — which actually fires the LM Studio model.
  3. Asserts the resulting file was corrected.

LM Studio must be running on localhost:1234 with a loaded model.
Tests are marked @pytest.mark.integration and can be skipped with:
    venv/bin/python -m pytest -m "not integration"

Run all LLM tests:
    venv/bin/python -m pytest tests/test_llm_coding_challenges.py -v -s --timeout=300
"""
from __future__ import annotations

import asyncio
import sys
import textwrap
import time
from pathlib import Path

import pytest

sys.path.insert(0, ".")

from cli.agent import run as agent_run

# ── model / config shared by every test ──────────────────────────────────────

MODEL   = "deepseek-r1-distill-qwen-14b"
ROUNDS  = 10
TOKENS  = 4096
BUDGET  = 24000

# Use a filename that does NOT shadow the stdlib 'code' module — pyflakes would
# warn about that and confuse the agent into renaming the file.
_FILENAME = "solution.py"


def _run(task: str, root: Path, src: str, *, filename: str = _FILENAME,
         retries: int = 5, retry_base: float = 15.0) -> str:
    """
    Write src to root/filename, run the agent with exponential-backoff retry
    on HTTP 500 (LM Studio transient overload), return the final file content.
    """
    target = root / filename
    target.write_text(src)
    last_err: Exception | None = None
    for attempt in range(retries):
        if attempt:
            wait = retry_base * (2 ** (attempt - 1))   # 15, 30, 60, 120 s
            time.sleep(wait)
        target.write_text(src)   # reset file to original before each attempt
        conv: list[dict] = []
        try:
            asyncio.run(
                agent_run(
                    task + f"\n\nThe file to edit is: {filename}",
                    "", root, "Python", conv,
                    model=MODEL, max_tokens=TOKENS,
                    max_rounds=ROUNDS, context_budget=BUDGET,
                )
            )
            return target.read_text() if target.exists() else ""
        except Exception as e:
            last_err = e
            if "500" in str(e):
                continue   # LM Studio transient overload — retry
            raise
    raise RuntimeError(f"agent_run failed after {retries} attempts") from last_err


pytestmark = pytest.mark.integration


# ═══════════════════════════════════════════════════════════════════════════════
# 01 – fix NameError: wrong return variable name
# ═══════════════════════════════════════════════════════════════════════════════
def test_01_fix_wrong_return_variable(tmp_path):
    src = textwrap.dedent("""\
        def adjust_returns(portfolio_r: dict, buckets_r: dict):
            for key, value in portfolio_r.items():
                portfolio_r[key] = [(v - 1) * 100 if v is not None else None for v in value]
            return portfolio_r, buckets_dicts   # BUG: buckets_dicts not defined
    """)
    result = _run(
        "Fix the NameError in solution.py. The return statement uses 'buckets_dicts' "
        "which is undefined — it should be 'buckets_r' (the parameter name).",
        tmp_path, src,
    )
    # Check the return statement itself is fixed (allow comment to remain)
    assert "return portfolio_r, buckets_dicts" not in result, \
        "agent must fix the return statement"
    assert "return portfolio_r, buckets_r" in result, \
        "agent must use the correct parameter name 'buckets_r'"


# ═══════════════════════════════════════════════════════════════════════════════
# 02 – fix syntax error: missing colon
# ═══════════════════════════════════════════════════════════════════════════════
def test_02_fix_syntax_error_missing_colon(tmp_path):
    src = "def compute(a, b)\n    return a + b\n"
    result = _run("Fix the syntax error in solution.py: add the missing colon "
                  "after 'def compute(a, b)'.", tmp_path, src)
    assert "def compute(a, b):" in result, \
        "agent must add the missing colon"


# ═══════════════════════════════════════════════════════════════════════════════
# 03 – fix division by zero (calculate_ratio)
# ═══════════════════════════════════════════════════════════════════════════════
def test_03_fix_division_by_zero(tmp_path):
    src = textwrap.dedent("""\
        def calculate_ratio(val, prev_val):
            return val / prev_val
    """)
    result = _run(
        "Fix solution.py: calculate_ratio must return float('nan') when prev_val is zero.",
        tmp_path, src,
    )
    assert "prev_val" in result
    ns: dict = {}
    exec(result, ns)
    ratio = ns["calculate_ratio"](10, 0)
    import math
    assert math.isnan(ratio), f"expected NaN, got {ratio}"


# ═══════════════════════════════════════════════════════════════════════════════
# 04 – fix off-by-one in trim_trailing_nones
# ═══════════════════════════════════════════════════════════════════════════════
def test_04_fix_trim_trailing_nones_off_by_one(tmp_path):
    src = textwrap.dedent("""\
        def trim_trailing_nones(lst: list) -> list:
            last = next(
                (i for i in reversed(range(len(lst))) if lst[i] is not None), -1
            )
            return lst[:last]   # BUG: should be lst[:last + 1]
    """)
    result = _run(
        "Fix the off-by-one bug in trim_trailing_nones in solution.py. "
        "The slice is lst[:last] but it should be lst[:last + 1] to include "
        "the last non-None element.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert ns["trim_trailing_nones"]([1, 2, None]) == [1, 2], \
        "after fix, [1, 2, None] → [1, 2]"
    assert ns["trim_trailing_nones"]([None, None]) == [], \
        "all-None → empty list"


# ═══════════════════════════════════════════════════════════════════════════════
# 05 – add missing None guard to accumulation
# ═══════════════════════════════════════════════════════════════════════════════
def test_05_add_none_guard_to_accumulation(tmp_path):
    src = textwrap.dedent("""\
        def accumulate(values: list) -> float:
            total = 0.0
            for v in values:
                total += v   # crashes when v is None
            return total
    """)
    result = _run(
        "Fix solution.py: accumulate must skip None values instead of crashing.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert ns["accumulate"]([1.0, None, 2.0]) == 3.0, \
        "None values must be skipped"


# ═══════════════════════════════════════════════════════════════════════════════
# 06 – fix wrong conversion (should be (v-1)*100 not v*100)
# ═══════════════════════════════════════════════════════════════════════════════
def test_06_fix_return_conversion_formula(tmp_path):
    src = textwrap.dedent("""\
        def convert_return(v: float) -> float:
            return v * 100   # BUG: should be (v - 1) * 100
    """)
    result = _run(
        "Fix convert_return in solution.py: it should convert a 1-based return "
        "(e.g. 1.05 means +5%) to a percentage by computing (v - 1) * 100.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert abs(ns["convert_return"](1.05) - 5.0) < 1e-9, \
        "1.05 → 5.0 %"
    assert abs(ns["convert_return"](0.95) - (-5.0)) < 1e-9, \
        "0.95 → -5.0 %"


# ═══════════════════════════════════════════════════════════════════════════════
# 07 – optimise: replace .loc[] scan with dict lookup
# ═══════════════════════════════════════════════════════════════════════════════
def test_07_optimise_loc_scan_to_dict(tmp_path):
    src = textwrap.dedent("""\
        import pandas as pd

        def get_denom(df: pd.DataFrame, dates: list) -> list:
            result = []
            for date in dates:
                val = df.loc[df['date'] == date, 'value'].values[0]
                result.append(val)
            return result
    """)
    result = _run(
        "Optimise get_denom in solution.py. "
        "Replace the O(n) .loc[] equality scan inside the loop with a "
        "pre-built dict lookup (date → value) so the loop body is O(1).",
        tmp_path, src,
    )
    assert ".loc[" not in result or result.count(".loc[") < src.count(".loc["), \
        "agent must eliminate or reduce .loc[] scans inside the loop"
    assert "dict(" in result or "zip(" in result or \
           (result.count("{") > src.count("{")), \
        "agent must introduce a dict-based lookup"


# ═══════════════════════════════════════════════════════════════════════════════
# 08 – add type annotation to an unannotated function
# ═══════════════════════════════════════════════════════════════════════════════
def test_08_add_type_annotations(tmp_path):
    src = textwrap.dedent("""\
        def carino_weight(r_i, K):
            if r_i == 1:
                return 1.0
            import math
            return math.log(r_i) / (r_i - 1) / K
    """)
    result = _run(
        "Add type annotations to carino_weight in solution.py. "
        "Both parameters and the return value are float.",
        tmp_path, src,
    )
    assert "float" in result, "agent must add float type annotations"
    assert "-> float" in result or "->float" in result, \
        "agent must annotate the return type"


# ═══════════════════════════════════════════════════════════════════════════════
# 09 – add docstring to undocumented function
# ═══════════════════════════════════════════════════════════════════════════════
def test_09_add_docstring(tmp_path):
    src = textwrap.dedent("""\
        def resolve_time_frame(port_start, port_end, bench_start, bench_end):
            effective_start = max(port_start, bench_start)
            effective_end   = min(port_end, bench_end)
            return effective_start, effective_end
    """)
    result = _run(
        "Add a one-line docstring to resolve_time_frame in solution.py "
        "explaining what it returns.",
        tmp_path, src,
    )
    assert '"""' in result or "'''" in result, \
        "agent must add a docstring"


# ═══════════════════════════════════════════════════════════════════════════════
# 10 – fix mutable default argument
# ═══════════════════════════════════════════════════════════════════════════════
def test_10_fix_mutable_default_argument(tmp_path):
    src = textwrap.dedent("""\
        def collect_errors(msg: str, errors: list = []) -> list:
            errors.append(msg)
            return errors
    """)
    result = _run(
        "Fix the mutable default argument bug in collect_errors in solution.py. "
        "Change the default to None and initialise errors inside the function body "
        "with: if errors is None: errors = []",
        tmp_path, src,
    )
    assert "= []" not in result or "= None" in result or "None" in result, \
        "agent must fix the mutable default argument"
    ns: dict = {}
    exec(result, ns)
    r1 = ns["collect_errors"]("a")
    r2 = ns["collect_errors"]("b")
    assert r1 != r2, \
        "after fix, two separate calls must not share state"


# ═══════════════════════════════════════════════════════════════════════════════
# 11 – fix incorrect compound condition (wrong operator)
# ═══════════════════════════════════════════════════════════════════════════════
def test_11_fix_wrong_boolean_operator(tmp_path):
    src = textwrap.dedent("""\
        def is_in_range(start, end, value):
            # BUG: should be 'and', not 'or'
            return value >= start or value <= end
    """)
    result = _run(
        "Fix the boolean logic bug in is_in_range in solution.py. "
        "The function should return True only when value is between start and end (inclusive).",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert ns["is_in_range"](1, 10, 5)  is True
    assert ns["is_in_range"](1, 10, 11) is False


# ═══════════════════════════════════════════════════════════════════════════════
# 12 – fix list.index() in loop (O(n²) → O(n))
# ═══════════════════════════════════════════════════════════════════════════════
def test_12_fix_list_index_in_loop(tmp_path):
    src = textwrap.dedent("""\
        def lookup_values(date_list: list, data_list: list, query_dates: list) -> list:
            results = []
            for date in query_dates:
                idx = date_list.index(date)   # O(n) per call → O(n²) total
                results.append(data_list[idx])
            return results
    """)
    result = _run(
        "Optimise lookup_values in solution.py. "
        "Replace the O(n) list.index() call inside the loop with a pre-built "
        "dict {date: value} so the loop body is O(1).",
        tmp_path, src,
    )
    assert ".index(" not in result, \
        "agent must eliminate .index() call"
    ns: dict = {}
    exec(result, ns)
    assert ns["lookup_values"](
        ["2024-01-01", "2024-01-02"], [10, 20], ["2024-01-02"]
    ) == [20]


# ═══════════════════════════════════════════════════════════════════════════════
# 13 – replace deprecated fillna(method=) with ffill()
# ═══════════════════════════════════════════════════════════════════════════════
def test_13_replace_deprecated_fillna(tmp_path):
    src = textwrap.dedent("""\
        import pandas as pd

        def forward_fill(df: pd.DataFrame) -> pd.DataFrame:
            return df.fillna(method='ffill')
    """)
    result = _run(
        "Fix the FutureWarning in solution.py: replace fillna(method='ffill') "
        "with df.ffill() which is the non-deprecated equivalent.",
        tmp_path, src,
    )
    assert "method='ffill'" not in result and 'method="ffill"' not in result, \
        "agent must remove deprecated method= argument"
    assert "ffill()" in result, \
        "agent must use the new .ffill() form"


# ═══════════════════════════════════════════════════════════════════════════════
# 14 – fix wrong accumulator initialisation (0 instead of 1 for returns)
# ═══════════════════════════════════════════════════════════════════════════════
def test_14_fix_return_accumulator_init(tmp_path):
    src = textwrap.dedent("""\
        def compound_returns(returns: list) -> float:
            total = 0.0   # BUG: must start at 1.0 for multiplicative compounding
            for r in returns:
                total *= r
            return total
    """)
    result = _run(
        "Fix solution.py: compound_returns multiplies 1-based returns together. "
        "The accumulator must start at 1.0, not 0.0.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert abs(ns["compound_returns"]([1.05, 1.03]) - 1.05 * 1.03) < 1e-12, \
        "compounding [1.05, 1.03] must give 1.0815"


# ═══════════════════════════════════════════════════════════════════════════════
# 15 – add empty-list guard (crash on empty input)
# ═══════════════════════════════════════════════════════════════════════════════
def test_15_add_empty_list_guard(tmp_path):
    src = textwrap.dedent("""\
        def safe_average(values: list) -> float:
            return sum(values) / len(values)   # crashes on empty list
    """)
    result = _run(
        "Fix safe_average in solution.py: return 0.0 when the input list is empty.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert ns["safe_average"]([]) == 0.0, "empty list → 0.0"
    assert abs(ns["safe_average"]([2.0, 4.0]) - 3.0) < 1e-12


# ═══════════════════════════════════════════════════════════════════════════════
# 16 – fix incorrect VaR z-score lookup (wrong dict key)
# ═══════════════════════════════════════════════════════════════════════════════
def test_16_fix_var_z_score_lookup(tmp_path):
    src = textwrap.dedent("""\
        def get_z_score(confidence: float) -> float:
            Z_SCORES = {0.95: 1.6449, 0.99: 2.3263}
            return Z_SCORES[confidence * 100]   # BUG: key should be confidence, not confidence*100
    """)
    result = _run(
        "Fix the key lookup bug in get_z_score in solution.py. "
        "The dict uses confidence as a decimal (0.95), not a percentage (95).",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert abs(ns["get_z_score"](0.95) - 1.6449) < 1e-9, \
        "0.95 confidence → z = 1.6449"


# ═══════════════════════════════════════════════════════════════════════════════
# 17 – add missing return statement (function returns None implicitly)
# ═══════════════════════════════════════════════════════════════════════════════
def test_17_add_missing_return_statement(tmp_path):
    src = textwrap.dedent("""\
        def double_values(data: dict) -> dict:
            for key in data:
                data[key] = data[key] * 2
            # BUG: missing return statement
    """)
    result = _run(
        "Fix solution.py: double_values modifies data but never returns it. "
        "Add the missing return statement.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    out = ns["double_values"]({"a": 3})
    assert out is not None, "function must return the dict"
    assert out["a"] == 6


# ═══════════════════════════════════════════════════════════════════════════════
# 18 – fix wrong sort order (ascending instead of descending)
# ═══════════════════════════════════════════════════════════════════════════════
def test_18_fix_sort_order(tmp_path):
    src = textwrap.dedent("""\
        def top_n(scores: dict, n: int) -> list:
            return sorted(scores.items(), key=lambda x: x[1])[:n]   # BUG: ascending
    """)
    result = _run(
        "Fix top_n in solution.py: it should return the n HIGHEST scores, "
        "not the n lowest. Add reverse=True to the sorted() call.",
        tmp_path, src,
    )
    assert "reverse=True" in result, "agent must add reverse=True"
    ns: dict = {}
    exec(result, ns)
    out = ns["top_n"]({"a": 1, "b": 3, "c": 2}, 2)
    scores = [v for _, v in out]
    assert scores[0] >= scores[-1], "first result must have the highest score"
    assert 3 in scores


# ═══════════════════════════════════════════════════════════════════════════════
# 19 – replace global mutable state with function parameter
# ═══════════════════════════════════════════════════════════════════════════════
def test_19_remove_global_mutable_state(tmp_path):
    src = textwrap.dedent("""\
        ERRORS = []

        def record_error(msg: str):
            ERRORS.append(msg)
    """)
    result = _run(
        "Refactor record_error in solution.py to accept an errors list as a parameter "
        "instead of using the module-level ERRORS global. "
        "The function signature should be record_error(msg: str, errors: list).",
        tmp_path, src,
    )
    assert "def record_error(msg" in result
    assert "errors" in result
    ns: dict = {}
    exec(result, ns)
    errs: list = []
    ns["record_error"]("oops", errs)
    assert errs == ["oops"]


# ═══════════════════════════════════════════════════════════════════════════════
# 20 – vectorise a pure-Python loop over a DataFrame column
# ═══════════════════════════════════════════════════════════════════════════════
def test_20_vectorise_loop_over_series(tmp_path):
    src = textwrap.dedent("""\
        import pandas as pd

        def scale_column(df: pd.DataFrame, col: str, factor: float) -> pd.DataFrame:
            for i in range(len(df)):
                df.at[i, col] = df.at[i, col] * factor
            return df
    """)
    result = _run(
        "Optimise scale_column in solution.py: replace the row-by-row loop with "
        "a single vectorised pandas operation (df[col] *= factor or equivalent).",
        tmp_path, src,
    )
    assert "for i in range" not in result, \
        "agent must eliminate the Python for-loop"
    import pandas as pd
    ns: dict = {"pd": pd}
    exec(result, ns)
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    out = ns["scale_column"](df, "x", 2.0)
    assert list(out["x"]) == [2.0, 4.0, 6.0]


# ═══════════════════════════════════════════════════════════════════════════════
# 21 – fix wrong string formatting (f-string missing variable)
# ═══════════════════════════════════════════════════════════════════════════════
def test_21_fix_fstring_missing_variable(tmp_path):
    src = textwrap.dedent("""\
        def format_date_range(start, end) -> str:
            return f"Aggregation from start to end."   # BUG: variables not interpolated
    """)
    result = _run(
        "Fix the f-string in format_date_range in solution.py: "
        "start and end variables must be interpolated with { }.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    out = ns["format_date_range"]("2024-01-01", "2024-12-31")
    assert "2024-01-01" in out and "2024-12-31" in out, \
        "formatted string must contain the actual date values"


# ═══════════════════════════════════════════════════════════════════════════════
# 22 – fix incorrect weight normalisation (sum → 100, not 1)
# ═══════════════════════════════════════════════════════════════════════════════
def test_22_fix_weight_normalisation_scale(tmp_path):
    src = textwrap.dedent("""\
        def normalise_weights(values: list) -> list:
            total = sum(values)
            return [v / total for v in values]   # BUG: should sum to 100, not 1
    """)
    result = _run(
        "Fix normalise_weights in solution.py so that the returned weights sum to 100.0 "
        "(percentage scale), not 1.0.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    out = ns["normalise_weights"]([1.0, 3.0])
    assert abs(sum(out) - 100.0) < 1e-9, f"weights must sum to 100, got {sum(out)}"


# ═══════════════════════════════════════════════════════════════════════════════
# 23 – fix KeyError: missing dict.get() fallback
# ═══════════════════════════════════════════════════════════════════════════════
def test_23_fix_missing_dict_get_fallback(tmp_path):
    src = textwrap.dedent("""\
        def get_field(data: dict, field: str) -> float:
            return data[field]   # BUG: raises KeyError when field is missing
    """)
    result = _run(
        "Fix get_field in solution.py to return 0.0 when the key is missing "
        "instead of raising KeyError. Use data.get(field, 0.0).",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert ns["get_field"]({}, "missing") == 0.0
    assert ns["get_field"]({"x": 5.0}, "x") == 5.0


# ═══════════════════════════════════════════════════════════════════════════════
# 24 – replace bare except with specific exception type
# ═══════════════════════════════════════════════════════════════════════════════
def test_24_replace_bare_except(tmp_path):
    src = textwrap.dedent("""\
        def safe_index(lst: list, value) -> int:
            try:
                return lst.index(value)
            except:
                return -1
    """)
    result = _run(
        "Improve safe_index in solution.py: replace the bare 'except:' with "
        "'except ValueError:' to avoid masking unexpected errors.",
        tmp_path, src,
    )
    assert "except:" not in result, "bare except must be removed"
    assert "ValueError" in result, "must catch only ValueError"
    ns: dict = {}
    exec(result, ns)
    assert ns["safe_index"]([1, 2, 3], 2) == 1
    assert ns["safe_index"]([1, 2, 3], 9) == -1


# ═══════════════════════════════════════════════════════════════════════════════
# 25 – add early return for empty DataFrame
# ═══════════════════════════════════════════════════════════════════════════════
def test_25_add_early_return_for_empty_df(tmp_path):
    src = textwrap.dedent("""\
        import pandas as pd

        def process(df: pd.DataFrame) -> pd.DataFrame:
            df["total"] = df["a"] + df["b"]
            return df
    """)
    result = _run(
        "Fix process in solution.py: add an early-return guard at the top of the "
        "function: 'if df.empty: return df' before the assignment.",
        tmp_path, src,
    )
    assert "empty" in result, "agent must check df.empty"
    import pandas as pd
    ns: dict = {"pd": pd}
    exec(result, ns)
    empty = pd.DataFrame(columns=["a", "b"])
    out = ns["process"](empty)
    assert out.empty


# ═══════════════════════════════════════════════════════════════════════════════
# 26 – fix incorrect conditional (>= instead of >)
# ═══════════════════════════════════════════════════════════════════════════════
def test_26_fix_off_by_one_comparison(tmp_path):
    src = textwrap.dedent("""\
        def is_positive(value: float) -> bool:
            return value >= 0   # BUG: zero is not positive
    """)
    result = _run(
        "Fix is_positive in solution.py: zero is not positive; "
        "use strictly greater than.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert ns["is_positive"](0.0) is False, "0.0 is not positive"
    assert ns["is_positive"](0.001) is True


# ═══════════════════════════════════════════════════════════════════════════════
# 27 – add missing annualisation factor to volatility calculation
# ═══════════════════════════════════════════════════════════════════════════════
def test_27_add_annualisation_to_vol(tmp_path):
    src = textwrap.dedent("""\
        import math

        def daily_vol_to_annual(daily_vol: float) -> float:
            return daily_vol   # BUG: must multiply by sqrt(252)
    """)
    result = _run(
        "Fix daily_vol_to_annual in solution.py: annualise the daily volatility "
        "by multiplying by sqrt(252).",
        tmp_path, src,
    )
    ns: dict = {"math": __import__("math")}
    exec(result, ns)
    import math
    expected = 0.01 * math.sqrt(252)
    assert abs(ns["daily_vol_to_annual"](0.01) - expected) < 1e-10


# ═══════════════════════════════════════════════════════════════════════════════
# 28 – fix wrong list slice (should be [1:] not [:-1])
# ═══════════════════════════════════════════════════════════════════════════════
def test_28_fix_wrong_list_slice(tmp_path):
    src = textwrap.dedent("""\
        def drop_first(items: list) -> list:
            return items[:-1]   # BUG: drops last element, not first
    """)
    result = _run(
        "Fix drop_first in solution.py: it should remove the first element, "
        "not the last.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert ns["drop_first"]([1, 2, 3]) == [2, 3], \
        "drop_first([1,2,3]) must be [2, 3]"


# ═══════════════════════════════════════════════════════════════════════════════
# 29 – fix reversed comparison operators in clamp
# ═══════════════════════════════════════════════════════════════════════════════
def test_29_fix_clamp_reversed_operators(tmp_path):
    src = textwrap.dedent("""\
        def clamp(value: float, low: float, high: float) -> float:
            if value < low:
                return high   # BUG: should return low
            if value > high:
                return low    # BUG: should return high
            return value
    """)
    result = _run(
        "Fix clamp in solution.py. The return values are swapped: "
        "change 'if value < low: return high' to 'return low', and "
        "change 'if value > high: return low' to 'return high'.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert ns["clamp"](-5.0, 0.0, 10.0) == 0.0,  "below low → low"
    assert ns["clamp"](15.0, 0.0, 10.0) == 10.0, "above high → high"
    assert ns["clamp"](5.0,  0.0, 10.0) == 5.0,  "in range → unchanged"


# ═══════════════════════════════════════════════════════════════════════════════
# 30 – write a new helper (dict-based denom map) from scratch
# ═══════════════════════════════════════════════════════════════════════════════
def test_30_write_denom_map_helper(tmp_path):
    src = textwrap.dedent("""\
        import pandas as pd

        # TODO: implement build_denom_map(df, date_col, value_col) -> dict
        # It should return a dict mapping each date to its corresponding value.
        # This replaces the O(n) .loc[] scan in the hot loop.
    """)
    result = _run(
        "Implement build_denom_map(df, date_col, value_col) in solution.py. "
        "It should return a dict that maps each value in df[date_col] to the "
        "corresponding value in df[value_col]. Replace the TODO comment.",
        tmp_path, src,
    )
    assert "def build_denom_map" in result, \
        "agent must implement the function"
    import pandas as pd
    ns: dict = {"pd": pd}
    exec(result, ns)
    df = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "val": [10.0, 20.0]})
    m = ns["build_denom_map"](df, "date", "val")
    assert isinstance(m, dict)
    assert m["2024-01-01"] == 10.0
    assert m["2024-01-02"] == 20.0
