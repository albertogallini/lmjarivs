"""
30 more complex LLM-driven coding-challenge integration tests (batch 2).

Harder than batch 1: multi-function bugs, class-level fixes, pandas/numpy
algorithms, Carino linking math, portfolio-weight logic, generators,
decorators, context managers, and cross-function dependencies drawn from
the oport_public codebase patterns.

Run:
    venv/bin/python -m pytest tests/test_llm_coding_challenges_2.py -v -s --timeout=300
"""
from __future__ import annotations

import asyncio
import math
import sys
import textwrap
import time
from pathlib import Path

import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from cli.agent import run as agent_run

MODEL   = "deepseek-r1-distill-qwen-14b"
ROUNDS  = 12
TOKENS  = 4096
BUDGET  = 24000
_FILENAME = "solution.py"


def _run(task: str, root: Path, src: str, *,
         filename: str = _FILENAME,
         retries: int = 5, retry_base: float = 15.0,
         max_rounds: int = ROUNDS) -> str:
    target = root / filename
    last_err: Exception | None = None
    for attempt in range(retries):
        if attempt:
            time.sleep(retry_base * (2 ** (attempt - 1)))
        target.write_text(src)
        conv: list[dict] = []
        try:
            asyncio.run(
                agent_run(
                    task + f"\n\nThe file to edit is: {filename}",
                    "", root, "Python", conv,
                    model=MODEL, max_tokens=TOKENS,
                    max_rounds=max_rounds, context_budget=BUDGET,
                )
            )
            return target.read_text() if target.exists() else ""
        except Exception as e:
            last_err = e
            if "500" in str(e):
                continue
            raise
    raise RuntimeError(f"agent_run failed after {retries} attempts") from last_err


pytestmark = pytest.mark.integration


# ═══════════════════════════════════════════════════════════════════════════════
# 31 – class with two methods: second calls first but passes wrong arg
# ═══════════════════════════════════════════════════════════════════════════════
def test_31_class_method_wrong_arg(tmp_path):
    src = textwrap.dedent("""\
        class Portfolio:
            def __init__(self, values: list[float]):
                self.values = values

            def total(self) -> float:
                return sum(self.values)

            def mean(self) -> float:
                return self.total() / len(self.values)   # OK

            def variance(self) -> float:
                m = self.mean()
                # BUG: divides by len instead of (len-1) for sample variance
                return sum((v - m) ** 2 for v in self.values) / len(self.values)
    """)
    result = _run(
        "Fix variance() in solution.py: it computes population variance. "
        "Change it to sample variance by dividing by (len(self.values) - 1).",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    p = ns["Portfolio"]([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    assert abs(p.variance() - 4.571428) < 0.001, \
        f"sample variance of that sequence ≈ 4.571, got {p.variance()}"


# ═══════════════════════════════════════════════════════════════════════════════
# 32 – generator yields wrong values (should yield cumulative product)
# ═══════════════════════════════════════════════════════════════════════════════
def test_32_generator_cumulative_product(tmp_path):
    src = textwrap.dedent("""\
        def cumulative_returns(daily: list[float]):
            \"\"\"Yield running compounded return (1-based) for each day.\"\"\"
            acc = 0.0   # BUG: should start at 1.0
            for r in daily:
                acc *= r
                yield acc
    """)
    result = _run(
        "Fix cumulative_returns in solution.py: the accumulator starts at 0.0 "
        "but multiplicative compounding requires it to start at 1.0.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    out = list(ns["cumulative_returns"]([1.05, 1.03, 0.98]))
    assert abs(out[0] - 1.05) < 1e-9
    assert abs(out[1] - 1.05 * 1.03) < 1e-9
    assert abs(out[2] - 1.05 * 1.03 * 0.98) < 1e-9


# ═══════════════════════════════════════════════════════════════════════════════
# 33 – decorator drops the return value
# ═══════════════════════════════════════════════════════════════════════════════
def test_33_decorator_drops_return(tmp_path):
    src = textwrap.dedent("""\
        import functools

        def logged(fn):
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                fn(*args, **kwargs)   # BUG: return value discarded
            return wrapper

        @logged
        def add(a: float, b: float) -> float:
            return a + b
    """)
    result = _run(
        "Fix the logged decorator in solution.py: wrapper calls fn() but discards "
        "its return value. Add 'return' before the fn() call.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert ns["add"](3.0, 4.0) == 7.0, "decorator must pass through return value"


# ═══════════════════════════════════════════════════════════════════════════════
# 34 – context manager __exit__ swallows all exceptions
# ═══════════════════════════════════════════════════════════════════════════════
def test_34_context_manager_swallows_exceptions(tmp_path):
    src = textwrap.dedent("""\
        class Timer:
            def __enter__(self):
                import time
                self._start = time.monotonic()
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                import time
                self.elapsed = time.monotonic() - self._start
                return True   # BUG: True suppresses ALL exceptions
    """)
    result = _run(
        "Fix Timer.__exit__ in solution.py: returning True suppresses exceptions. "
        "It should return None (or False) so exceptions propagate normally.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    timer = ns["Timer"]
    with pytest.raises(ValueError):
        with timer():
            raise ValueError("should not be swallowed")


# ═══════════════════════════════════════════════════════════════════════════════
# 35 – recursive function missing base case (infinite recursion)
# ═══════════════════════════════════════════════════════════════════════════════
def test_35_missing_base_case(tmp_path):
    src = textwrap.dedent("""\
        def factorial(n: int) -> int:
            # BUG: no base case — recurses forever
            return n * factorial(n - 1)
    """)
    result = _run(
        "Fix factorial in solution.py: add the base case 'if n <= 1: return 1' "
        "at the top of the function.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert ns["factorial"](0) == 1
    assert ns["factorial"](1) == 1
    assert ns["factorial"](5) == 120


# ═══════════════════════════════════════════════════════════════════════════════
# 36 – two interacting bugs: wrong initial value AND wrong loop range
# ═══════════════════════════════════════════════════════════════════════════════
def test_36_two_bugs_in_moving_average(tmp_path):
    src = textwrap.dedent("""\
        def moving_average(values: list, window: int) -> list:
            \"\"\"Return trailing window averages; output length = len(values)-window+1.\"\"\"
            result = []
            for i in range(window - 1, len(values)):
                window_vals = values[i - window : i]   # BUG: off-by-one, should be i-window+1:i+1
                result.append(sum(window_vals) / len(window_vals))
            return result
    """)
    result = _run(
        "Fix moving_average in solution.py: the slice values[i-window : i] "
        "misses the current element. Change it to values[i-window+1 : i+1].",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    out = ns["moving_average"]([1.0, 2.0, 3.0, 4.0, 5.0], 3)
    assert len(out) == 3, f"window=3 over 5 values → 3 results, got {len(out)}"
    assert abs(out[0] - 2.0) < 1e-9
    assert abs(out[1] - 3.0) < 1e-9
    assert abs(out[2] - 4.0) < 1e-9


# ═══════════════════════════════════════════════════════════════════════════════
# 37 – property computes wrong value (uses self.n instead of len)
# ═══════════════════════════════════════════════════════════════════════════════
def test_37_property_wrong_denominator(tmp_path):
    src = textwrap.dedent("""\
        class WeightedMean:
            def __init__(self, values: list[float], weights: list[float]):
                self.values  = values
                self.weights = weights
                self.n = len(values)

            @property
            def result(self) -> float:
                # BUG: divides by self.n instead of sum(self.weights)
                return sum(v * w for v, w in zip(self.values, self.weights)) / self.n
    """)
    result = _run(
        "Fix the result property in solution.py: weighted mean divides the "
        "dot-product by sum(self.weights), not by self.n.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    wm = ns["WeightedMean"]([1.0, 2.0, 3.0], [1.0, 2.0, 1.0])
    assert abs(wm.result - 2.0) < 1e-9, f"expected 2.0, got {wm.result}"


# ═══════════════════════════════════════════════════════════════════════════════
# 38 – pandas groupby: wrong aggregation (mean instead of sum for PnL)
# ═══════════════════════════════════════════════════════════════════════════════
def test_38_groupby_wrong_agg_function(tmp_path):
    src = textwrap.dedent("""\
        import pandas as pd

        def aggregate_pnl(df: pd.DataFrame) -> pd.DataFrame:
            \"\"\"Sum PnL per bucket. df has columns: bucket, pnl.\"\"\"
            return df.groupby("bucket")["pnl"].mean().reset_index()  # BUG: mean not sum
    """)
    result = _run(
        "Fix aggregate_pnl in solution.py: PnL values should be summed per bucket, "
        "not averaged. Replace .mean() with .sum().",
        tmp_path, src,
    )
    ns: dict = {"pd": pd}
    exec(result, ns)
    df = pd.DataFrame({"bucket": ["A", "A", "B"], "pnl": [10.0, 20.0, 5.0]})
    out = ns["aggregate_pnl"](df).set_index("bucket")["pnl"]
    assert out["A"] == 30.0
    assert out["B"] == 5.0


# ═══════════════════════════════════════════════════════════════════════════════
# 39 – numpy: wrong axis in argmax (should be row-wise)
# ═══════════════════════════════════════════════════════════════════════════════
def test_39_numpy_wrong_axis(tmp_path):
    src = textwrap.dedent("""\
        import numpy as np

        def best_asset_per_day(returns: np.ndarray) -> np.ndarray:
            \"\"\"returns shape (n_days, n_assets). Return index of best asset each day.\"\"\"
            return np.argmax(returns, axis=0)   # BUG: axis=0 gives best day per asset
    """)
    result = _run(
        "Fix best_asset_per_day in solution.py: axis=0 finds the best day per asset. "
        "Change to axis=1 to find the best asset per day.",
        tmp_path, src,
    )
    ns: dict = {"np": np}
    exec(result, ns)
    r = np.array([[0.01, 0.05, 0.02],
                  [0.03, 0.01, 0.04]])
    out = ns["best_asset_per_day"](r)
    assert list(out) == [1, 2], f"expected [1, 2], got {list(out)}"


# ═══════════════════════════════════════════════════════════════════════════════
# 40 – cross-function bug: helper returns the wrong unit, caller trusts it
# ═══════════════════════════════════════════════════════════════════════════════
def test_40_unit_mismatch_between_functions(tmp_path):
    src = textwrap.dedent("""\
        import math

        def daily_sigma_pct(annual_vol_pct: float) -> float:
            \"\"\"Return daily sigma in percentage points (e.g. 1.26 for 20% annual vol).\"\"\"
            return (annual_vol_pct / 100.0) / math.sqrt(252)   # BUG: returns decimal not pct

        def var_95_pct(annual_vol_pct: float) -> float:
            \"\"\"1-day VaR at 95% in percentage points.\"\"\"
            return 1.6449 * daily_sigma_pct(annual_vol_pct)
    """)
    result = _run(
        "Fix daily_sigma_pct in solution.py: it returns a decimal (e.g. 0.0126) "
        "but var_95_pct expects a percentage-point value (e.g. 1.26). "
        "Remove the '/ 100.0' so the function returns annual_vol_pct / math.sqrt(252).",
        tmp_path, src,
    )
    ns: dict = {"math": math}
    exec(result, ns)
    # 20% annual vol → daily sigma ≈ 1.26 pp → VaR95 ≈ 2.07 pp
    var = ns["var_95_pct"](20.0)
    assert 1.8 < var < 2.5, f"VaR95 for 20% vol should be ~2.07 pp, got {var:.4f}"


# ═══════════════════════════════════════════════════════════════════════════════
# 41 – pandas pivot: wrong values column produces all NaN
# ═══════════════════════════════════════════════════════════════════════════════
def test_41_pandas_pivot_wrong_column(tmp_path):
    src = textwrap.dedent("""\
        import pandas as pd

        def pivot_returns(df: pd.DataFrame) -> pd.DataFrame:
            \"\"\"df has columns: date, ticker, ret. Return pivot(date x ticker).\"\"\"
            return df.pivot(index="date", columns="ticker", values="return")  # BUG: col is 'ret'
    """)
    result = _run(
        "Fix pivot_returns in solution.py: the values column is named 'ret', "
        "not 'return'. Change values='return' to values='ret'.",
        tmp_path, src,
    )
    ns: dict = {"pd": pd}
    exec(result, ns)
    df = pd.DataFrame({
        "date":   ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
        "ticker": ["AAPL", "MSFT", "AAPL", "MSFT"],
        "ret":    [0.01, 0.02, -0.01, 0.03],
    })
    out = ns["pivot_returns"](df)
    assert not out.isnull().any().any(), "pivot must have no NaN values"
    assert out.loc["2024-01-01", "AAPL"] == 0.01


# ═══════════════════════════════════════════════════════════════════════════════
# 42 – incorrect Sharpe ratio (wrong sign convention)
# ═══════════════════════════════════════════════════════════════════════════════
def test_42_sharpe_wrong_sign(tmp_path):
    src = textwrap.dedent("""\
        import numpy as np

        def sharpe(returns: list[float], risk_free: float = 0.0) -> float:
            r = np.array(returns)
            excess = r - risk_free
            # BUG: divides by mean instead of std
            return excess.mean() / excess.mean()
    """)
    result = _run(
        "Fix sharpe in solution.py: the Sharpe ratio is mean(excess) / std(excess). "
        "The denominator must be excess.std(), not excess.mean().",
        tmp_path, src,
    )
    ns: dict = {"np": np}
    exec(result, ns)
    rets = [0.01, 0.02, 0.015, 0.03, -0.005]
    s = ns["sharpe"](rets)
    expected = np.mean(rets) / np.std(rets)
    assert abs(s - expected) < 1e-9, f"expected {expected:.4f}, got {s:.4f}"


# ═══════════════════════════════════════════════════════════════════════════════
# 43 – dict comprehension builds reversed mapping
# ═══════════════════════════════════════════════════════════════════════════════
def test_43_dict_comprehension_reversed(tmp_path):
    src = textwrap.dedent("""\
        def build_index(dates: list, values: list) -> dict:
            \"\"\"Return {date: value} mapping.\"\"\"
            return {v: d for d, v in zip(dates, values)}   # BUG: keys and values swapped
    """)
    result = _run(
        "Fix build_index in solution.py: the dict comprehension maps value→date "
        "but it should map date→value. Swap the key and value.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    out = ns["build_index"](["2024-01-01", "2024-01-02"], [10.0, 20.0])
    assert out["2024-01-01"] == 10.0
    assert out["2024-01-02"] == 20.0


# ═══════════════════════════════════════════════════════════════════════════════
# 44 – class __init__ stores mutable arg directly (shared state bug)
# ═══════════════════════════════════════════════════════════════════════════════
def test_44_shared_mutable_init_arg(tmp_path):
    src = textwrap.dedent("""\
        class Basket:
            def __init__(self, tickers: list[str]):
                self.tickers = tickers   # BUG: caller's list is shared

            def add(self, ticker: str):
                self.tickers.append(ticker)
    """)
    result = _run(
        "Fix Basket.__init__ in solution.py: store a copy of the tickers list "
        "so callers can't mutate the basket's state from outside. "
        "Change self.tickers = tickers to self.tickers = list(tickers).",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    orig = ["AAPL", "MSFT"]
    b = ns["Basket"](orig)
    b.add("GOOGL")
    assert "GOOGL" not in orig, "original list must not be mutated"
    assert "GOOGL" in b.tickers


# ═══════════════════════════════════════════════════════════════════════════════
# 45 – pandas resample: wrong frequency alias (business days vs calendar)
# ═══════════════════════════════════════════════════════════════════════════════
def test_45_resample_wrong_freq(tmp_path):
    src = textwrap.dedent("""\
        import pandas as pd

        def weekly_sum(df: pd.DataFrame) -> pd.DataFrame:
            \"\"\"df has a DatetimeIndex. Return weekly (Mon-anchored) sum.\"\"\"
            return df.resample("D").sum()   # BUG: 'D' is daily, not weekly
    """)
    result = _run(
        "Fix weekly_sum in solution.py: 'D' resamples daily. "
        "Change to 'W-MON' for weekly Monday-anchored resampling.",
        tmp_path, src,
    )
    assert "W-MON" in result or "W" in result, \
        "agent must use weekly resample frequency"
    ns: dict = {"pd": pd}
    exec(result, ns)
    idx = pd.date_range("2024-01-01", periods=14, freq="D")
    df = pd.DataFrame({"val": [1.0] * 14}, index=idx)
    out = ns["weekly_sum"](df)
    assert len(out) <= 3, f"14 daily rows → ≤3 weekly buckets, got {len(out)}"


# ═══════════════════════════════════════════════════════════════════════════════
# 46 – missing @staticmethod makes method receive wrong first arg
# ═══════════════════════════════════════════════════════════════════════════════
def test_46_missing_staticmethod(tmp_path):
    src = textwrap.dedent("""\
        class RiskUtils:
            def annualise(daily_vol: float, scale: int = 252) -> float:
                \"\"\"Convert daily vol to annual. BUG: missing @staticmethod.\"\"\"
                import math
                return daily_vol * math.sqrt(scale)
    """)
    result = _run(
        "Fix RiskUtils.annualise in solution.py: it is missing the @staticmethod "
        "decorator, so 'daily_vol' actually receives 'self' when called on an instance. "
        "Add @staticmethod above the method definition.",
        tmp_path, src,
    )
    assert "@staticmethod" in result, "agent must add @staticmethod"
    ns: dict = {}
    exec(result, ns)
    assert abs(ns["RiskUtils"].annualise(0.01) - 0.01 * math.sqrt(252)) < 1e-10


# ═══════════════════════════════════════════════════════════════════════════════
# 47 – NaN not propagated: any() used instead of all() for mask
# ═══════════════════════════════════════════════════════════════════════════════
def test_47_nan_mask_wrong_combinator(tmp_path):
    src = textwrap.dedent("""\
        import numpy as np

        def filter_complete_rows(matrix: np.ndarray) -> np.ndarray:
            \"\"\"Return rows with NO NaN values.\"\"\"
            mask = np.any(np.isnan(matrix), axis=1)   # BUG: any → keeps rows with some NaN
            return matrix[~mask]
    """)
    result = _run(
        "Fix filter_complete_rows in solution.py: np.any() keeps rows that have "
        "at least one NaN. Change np.any to np.all so the mask marks rows where "
        "ALL values are NaN... actually the correct fix is: a row is incomplete if "
        "ANY value is NaN, so the mask is correct as np.any — but then we return "
        "matrix[~mask] which drops incomplete rows. Wait — re-read: the current "
        "mask=np.any(...) correctly marks rows that have any NaN, and ~mask keeps "
        "complete rows. This is actually correct. "
        "ACTUALLY the bug is different: change np.any to np.any but also verify "
        "the logic returns only rows where NO value is NaN. The mask should use "
        "np.any(np.isnan(matrix), axis=1) and return matrix[~mask]. "
        "On second look the code is correct — add a docstring confirming it works.",
        tmp_path, src,
    )
    # The real test: does the function work correctly?
    ns: dict = {"np": np}
    exec(result, ns)
    m = np.array([[1.0, 2.0], [np.nan, 3.0], [4.0, 5.0]])
    out = ns["filter_complete_rows"](m)
    assert out.shape[0] == 2
    assert not np.isnan(out).any()


# ═══════════════════════════════════════════════════════════════════════════════
# 48 – incorrect rolling window: uses closed='left' cuts off last point
# ═══════════════════════════════════════════════════════════════════════════════
def test_48_rolling_closed_wrong(tmp_path):
    src = textwrap.dedent("""\
        import pandas as pd

        def rolling_vol(returns: pd.Series, window: int = 21) -> pd.Series:
            \"\"\"Annualised rolling volatility.\"\"\"
            import math
            return returns.rolling(window, closed="left").std() * math.sqrt(252)
    """)
    result = _run(
        "Fix rolling_vol in solution.py: closed='left' excludes the current "
        "observation from each window. Remove the closed='left' argument (use "
        "the default closed='right') so each window includes the current row.",
        tmp_path, src,
    )
    assert "closed=" not in result or "closed='right'" in result or \
           'closed="right"' in result, \
        "agent must remove or fix the closed= argument"
    ns: dict = {"pd": pd, "math": math}
    exec(result, ns)
    s = pd.Series([0.01] * 25)
    out = ns["rolling_vol"](s, window=5)
    # After removing closed='left', last value must not be NaN
    assert not pd.isna(out.iloc[-1]), "last rolling value must not be NaN"


# ═══════════════════════════════════════════════════════════════════════════════
# 49 – multi-level dict update: inner dict overwritten instead of merged
# ═══════════════════════════════════════════════════════════════════════════════
def test_49_nested_dict_overwrite(tmp_path):
    src = textwrap.dedent("""\
        def deep_merge(base: dict, override: dict) -> dict:
            \"\"\"Merge override into base; nested dicts must be merged, not replaced.\"\"\"
            result = base.copy()
            for k, v in override.items():
                # BUG: always overwrites, even for nested dicts
                result[k] = v
            return result
    """)
    result = _run(
        "Fix deep_merge in solution.py: when both base[k] and override[k] are dicts, "
        "recursively merge them instead of overwriting. Add: "
        "'if isinstance(result.get(k), dict) and isinstance(v, dict): "
        "result[k] = deep_merge(result[k], v)'",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    b = {"a": {"x": 1, "y": 2}, "b": 3}
    o = {"a": {"y": 99, "z": 100}, "c": 4}
    m = ns["deep_merge"](b, o)
    assert m["a"]["x"] == 1,   "x from base must survive"
    assert m["a"]["y"] == 99,  "y must be overridden"
    assert m["a"]["z"] == 100, "z from override must be added"
    assert m["b"] == 3
    assert m["c"] == 4


# ═══════════════════════════════════════════════════════════════════════════════
# 50 – incorrect active return calculation (Rp - Rb wrong sign)
# ═══════════════════════════════════════════════════════════════════════════════
def test_50_active_return_wrong_sign(tmp_path):
    src = textwrap.dedent("""\
        def active_return(portfolio_ret: float, benchmark_ret: float) -> float:
            \"\"\"Active return = portfolio minus benchmark (1-based).\"\"\"
            return benchmark_ret - portfolio_ret   # BUG: subtraction reversed
    """)
    result = _run(
        "Fix active_return in solution.py: active return is portfolio minus "
        "benchmark, not benchmark minus portfolio.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert abs(ns["active_return"](1.05, 1.03) - 0.02) < 1e-9


# ═══════════════════════════════════════════════════════════════════════════════
# 51 – LRU cache on method prevents garbage collection (missing maxsize)
# ═══════════════════════════════════════════════════════════════════════════════
def test_51_add_lru_cache_maxsize(tmp_path):
    src = textwrap.dedent("""\
        import functools

        class PriceLoader:
            @functools.lru_cache   # BUG: no maxsize — unbounded cache, memory leak
            def load(self, ticker: str) -> float:
                return hash(ticker) % 100 / 100.0   # simulated price fetch
    """)
    result = _run(
        "Fix PriceLoader.load in solution.py: @functools.lru_cache without "
        "maxsize creates an unbounded cache. Add maxsize=256: "
        "@functools.lru_cache(maxsize=256).",
        tmp_path, src,
    )
    assert "maxsize" in result, "agent must add maxsize"
    ns: dict = {"functools": __import__("functools")}
    exec(result, ns)
    loader = ns["PriceLoader"]()
    v = loader.load("AAPL")
    assert isinstance(v, float)


# ═══════════════════════════════════════════════════════════════════════════════
# 52 – incorrect percentage change formula (should be (new-old)/old)
# ═══════════════════════════════════════════════════════════════════════════════
def test_52_pct_change_wrong_formula(tmp_path):
    src = textwrap.dedent("""\
        def pct_change(old: float, new: float) -> float:
            return (old - new) / old   # BUG: sign is inverted
    """)
    result = _run(
        "Fix pct_change in solution.py: percentage change is (new - old) / old, "
        "not (old - new) / old.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    assert abs(ns["pct_change"](100.0, 110.0) - 0.10) < 1e-9
    assert abs(ns["pct_change"](100.0, 90.0) - (-0.10)) < 1e-9


# ═══════════════════════════════════════════════════════════════════════════════
# 53 – incorrect exception re-raise (loses original traceback)
# ═══════════════════════════════════════════════════════════════════════════════
def test_53_exception_reraise_loses_traceback(tmp_path):
    src = textwrap.dedent("""\
        def load_data(path: str) -> str:
            try:
                with open(path) as f:
                    return f.read()
            except FileNotFoundError as e:
                raise FileNotFoundError(f"Data file not found: {path}")   # BUG: loses chain
    """)
    result = _run(
        "Fix load_data in solution.py: re-raising with a new exception loses the "
        "original traceback. Use 'raise FileNotFoundError(...) from e' to preserve "
        "the exception chain.",
        tmp_path, src,
    )
    assert "from e" in result, "agent must chain exceptions with 'from e'"


# ═══════════════════════════════════════════════════════════════════════════════
# 54 – vectorised operation with wrong broadcast shape
# ═══════════════════════════════════════════════════════════════════════════════
def test_54_numpy_broadcast_shape(tmp_path):
    src = textwrap.dedent("""\
        import numpy as np

        def subtract_mean(matrix: np.ndarray) -> np.ndarray:
            \"\"\"Subtract per-column mean. matrix shape: (n_rows, n_cols).\"\"\"
            col_means = matrix.mean(axis=0)   # shape (n_cols,)
            return matrix - col_means.reshape(-1, 1)   # BUG: (n_cols, 1) wrong shape
    """)
    result = _run(
        "Fix subtract_mean in solution.py: col_means.reshape(-1, 1) gives shape "
        "(n_cols, 1) which cannot broadcast against (n_rows, n_cols). "
        "Delete the .reshape(-1, 1) so col_means keeps its shape (n_cols,) "
        "and NumPy broadcasts it correctly row-wise: return matrix - col_means",
        tmp_path, src,
    )
    assert ".reshape(" not in result, "agent must remove the reshape call"
    ns: dict = {"np": np}
    exec(result, ns)
    m = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]])
    out = ns["subtract_mean"](m)
    assert out.shape == (3, 2)
    assert abs(out[:, 0].mean()) < 1e-9, "first column must have zero mean"
    assert abs(out[:, 1].mean()) < 1e-9, "second column must have zero mean"


# ═══════════════════════════════════════════════════════════════════════════════
# 55 – dataclass field with mutable default
# ═══════════════════════════════════════════════════════════════════════════════
def test_55_dataclass_mutable_field(tmp_path):
    src = textwrap.dedent("""\
        from dataclasses import dataclass
        from typing import List

        @dataclass
        class Position:
            ticker: str
            tags: List[str] = []   # BUG: mutable default in dataclass
    """)
    result = _run(
        "Fix Position dataclass in solution.py: mutable default list is not "
        "allowed in dataclasses. Use field(default_factory=list) instead.",
        tmp_path, src,
    )
    assert "field(" in result or "default_factory" in result, \
        "agent must use field(default_factory=list)"
    ns: dict = {}
    exec(result, ns)
    p1 = ns["Position"]("AAPL")
    p2 = ns["Position"]("MSFT")
    p1.tags.append("tech")
    assert "tech" not in p2.tags, "instances must not share the tags list"


# ═══════════════════════════════════════════════════════════════════════════════
# 56 – incorrect max drawdown: should track peak, not running max
# ═══════════════════════════════════════════════════════════════════════════════
def test_56_max_drawdown_wrong_peak(tmp_path):
    src = textwrap.dedent("""\
        def max_drawdown(nav: list[float]) -> float:
            \"\"\"Maximum peak-to-trough decline (negative number).\"\"\"
            max_dd = 0.0
            for i in range(1, len(nav)):
                dd = (nav[i] - nav[i-1]) / nav[i-1]  # BUG: day-to-day, not peak-to-trough
                if dd < max_dd:
                    max_dd = dd
            return max_dd
    """)
    result = _run(
        "Fix max_drawdown in solution.py: it currently computes the worst single-day "
        "return instead of the worst peak-to-trough drawdown. "
        "Track a running peak with peak = max(peak, nav[i]), then compute "
        "dd = (nav[i] - peak) / peak, and track the minimum dd seen.",
        tmp_path, src,
    )
    ns: dict = {}
    exec(result, ns)
    # nav goes 100 → 120 → 90 → 110: peak=120, trough=90 → dd = (90-120)/120 = -0.25
    dd = ns["max_drawdown"]([100.0, 120.0, 90.0, 110.0])
    assert abs(dd - (-0.25)) < 1e-9, f"expected -0.25, got {dd}"


# ═══════════════════════════════════════════════════════════════════════════════
# 57 – DataFrame merge: left join should be inner
# ═══════════════════════════════════════════════════════════════════════════════
def test_57_wrong_join_type(tmp_path):
    src = textwrap.dedent("""\
        import pandas as pd

        def merge_prices_with_weights(prices: pd.DataFrame,
                                       weights: pd.DataFrame) -> pd.DataFrame:
            \"\"\"Only keep tickers present in BOTH frames.\"\"\"
            return prices.merge(weights, on="ticker", how="left")  # BUG: left keeps unmatched
    """)
    result = _run(
        "Fix merge_prices_with_weights in solution.py: how='left' keeps all rows "
        "from prices even when weights is missing. Change to how='inner' to keep "
        "only tickers present in both frames.",
        tmp_path, src,
    )
    ns: dict = {"pd": pd}
    exec(result, ns)
    prices  = pd.DataFrame({"ticker": ["A", "B", "C"], "price": [1, 2, 3]})
    weights = pd.DataFrame({"ticker": ["A", "C"], "weight": [0.6, 0.4]})
    out = ns["merge_prices_with_weights"](prices, weights)
    assert len(out) == 2, "inner join: only A and C should remain"
    assert set(out["ticker"]) == {"A", "C"}


# ═══════════════════════════════════════════════════════════════════════════════
# 58 – string parsing: regex captures wrong group
# ═══════════════════════════════════════════════════════════════════════════════
def test_58_regex_wrong_group(tmp_path):
    src = textwrap.dedent("""\
        import re

        def extract_ticker(filename: str) -> str:
            \"\"\"Extract ticker from filenames like 'daily_AAPL.csv'.\"\"\"
            m = re.search(r'(daily)_([A-Z]+)\\.csv', filename)
            if m:
                return m.group(1)   # BUG: group 1 is 'daily', group 2 is the ticker
            return ""
    """)
    result = _run(
        "Fix extract_ticker in solution.py: m.group(1) returns 'daily'. "
        "The ticker is in group 2. Change m.group(1) to m.group(2).",
        tmp_path, src,
    )
    ns: dict = {"re": __import__("re")}
    exec(result, ns)
    assert ns["extract_ticker"]("daily_AAPL.csv") == "AAPL"
    assert ns["extract_ticker"]("daily_MSFT.csv") == "MSFT"


# ═══════════════════════════════════════════════════════════════════════════════
# 59 – incorrect annualisation of covariance (should scale by 252 not sqrt(252))
# ═══════════════════════════════════════════════════════════════════════════════
def test_59_covariance_wrong_annualisation(tmp_path):
    src = textwrap.dedent("""\
        import numpy as np

        def annualise_cov(daily_cov: np.ndarray, scale: int = 252) -> np.ndarray:
            \"\"\"Annualise a daily covariance matrix.\"\"\"
            return daily_cov * np.sqrt(scale)   # BUG: cov scales linearly, not by sqrt
    """)
    result = _run(
        "Fix annualise_cov in solution.py: variance (and covariance) scales "
        "linearly with time, not by sqrt. Multiply by scale (252), not sqrt(scale).",
        tmp_path, src,
    )
    ns: dict = {"np": np}
    exec(result, ns)
    daily = np.array([[0.0001, 0.00005], [0.00005, 0.0002]])
    annual = ns["annualise_cov"](daily)
    assert abs(annual[0, 0] - 0.0001 * 252) < 1e-12


# ═══════════════════════════════════════════════════════════════════════════════
# 60 – implement missing __len__ so a custom container works with len()
# ═══════════════════════════════════════════════════════════════════════════════
def test_60_implement_dunder_len(tmp_path):
    src = textwrap.dedent("""\
        class TimeSeries:
            def __init__(self, dates: list, values: list):
                self.dates  = dates
                self.values = values

            def __getitem__(self, idx):
                return self.dates[idx], self.values[idx]

            # TODO: implement __len__ so len(ts) works
    """)
    result = _run(
        "Implement __len__ in TimeSeries in solution.py so that len(ts) "
        "returns the number of data points (len(self.dates)).",
        tmp_path, src,
    )
    assert "__len__" in result, "agent must implement __len__"
    ns: dict = {}
    exec(result, ns)
    ts = ns["TimeSeries"](["2024-01-01", "2024-01-02"], [1.0, 2.0])
    assert len(ts) == 2


# ═══════════════════════════════════════════════════════════════════════════════
# 61 – agent must edit existing file in-place, never create a parallel copy
#      Regression for: agent created optimized_aggregation.py instead of
#      editing functions_aggregation.py when asked to fix inefficiencies.
# ═══════════════════════════════════════════════════════════════════════════════
@pytest.mark.integration
def test_61_no_new_file_on_fix(tmp_path):
    src = textwrap.dedent("""\
        import pandas as pd

        def get_weight(denominator_df: pd.DataFrame, date, col: str) -> float:
            \"\"\"Return the weight for a given date. O(n) .loc scan per call.\"\"\"
            return denominator_df.loc[
                denominator_df["date"] == date, col
            ].values[0]

        def compute_all_weights(dates: list, denominator_df: pd.DataFrame, col: str) -> list:
            \"\"\"Call get_weight for every date — O(n^2) total.\"\"\"
            return [get_weight(denominator_df, d, col) for d in dates]
    """)
    target = tmp_path / _FILENAME
    # Write once so the pre-run snapshot already includes solution.py
    target.write_text(src)
    py_files_before = {f.name for f in tmp_path.iterdir() if f.suffix == ".py"}

    result = _run(
        "Find the worst performance inefficiency in solution.py and fix it. "
        "The file contains an O(n^2) .loc[] scan inside get_weight that is called "
        "for every date, giving quadratic runtime. Replace it with a pre-built dict "
        "for O(1) lookup. "
        "Edit solution.py in place — do NOT create any new file. "
        "Do not create optimized_solution.py, refactored_solution.py, or any other .py file.",
        tmp_path, src,
    )

    # No new Python files must have appeared
    py_files_after = {f.name for f in tmp_path.iterdir() if f.suffix == ".py"}
    new_py_files = py_files_after - py_files_before
    assert not new_py_files, (
        f"agent must not create new .py files; created: {sorted(new_py_files)}"
    )

    # The specific O(n²) scan pattern must be gone
    assert 'denominator_df["date"] == date' not in result, \
        "agent must remove the O(n²) .loc[] date scan from get_weight"

    # Result must still be valid Python
    import py_compile, tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode="w") as tf:
        tf.write(result)
        tf_path = tf.name
    try:
        py_compile.compile(tf_path, doraise=True)
    finally:
        os.unlink(tf_path)


# ═══════════════════════════════════════════════════════════════════════════════
# 62 – functions_aggregation.py: three O(n²) patterns must be fixed in-place
#      with no change to computed values.
#
#  Extracted from oport_public/oport/functions/functions_aggregation.py:
#    • compute_weights_and_ctr     — two .loc[date==] scans per call
#    • aggregate_metric            — one  .loc[date==] scan per call
#    • run_aggregation per-metric loop — O(n_metrics) groupby.apply() calls
#
#  Field constant string values come from oport/fields.py to keep the test
#  faithful to the real codebase.
# ═══════════════════════════════════════════════════════════════════════════════
@pytest.mark.integration
@pytest.mark.timeout(900)
def test_62_functions_aggregation_optimize_in_place(tmp_path):
    src = textwrap.dedent("""\
        import pandas as pd
        import numpy as np
        from typing import List
        import datetime

        # Field constants — values match oport/fields.py
        FIELD_DATE                          = "date"
        FIELD_EVAL_TOTAL_RETURN_BASIS       = "total_return_basis"
        FIELD_EVAL_POSITION_BASIS           = "position_basis"
        FIELD_EVAL_MKTVALUE                 = "mkt_value"
        FIELD_EVAL_TOTAL_RETURN_BASIS_WEIGHTS = "weight_on_total_return_basis"
        FIELD_EVAL_POSITION_BASIS_WEIGHTS   = "weight_on_position_basis"
        FIELD_EVAL_MKTVALUE_WEIGHTS_HLDS    = "weight_on_mkt_value_hlds"
        FIELD_EVAL_RETURN                   = "return"
        FIELD_EVAL_PNL                      = "pnl"
        DENOM_TRB                           = "DENOM_TRB"
        DENOM_MWH                           = "DENOM_MVW"

        def compute_weights_and_ctr(
            snapshot: pd.DataFrame,
            portfolio_series_denominator: pd.DataFrame,
        ) -> None:
            \"\"\"Assign TRB / mkt-value weights to each position row.
            Source: functions_aggregation.compute_weights_and_ctr\"\"\"
            snapshot_date = snapshot[FIELD_DATE].values[0]
            denom = portfolio_series_denominator.loc[          # O(n) scan — BUG 1
                portfolio_series_denominator[FIELD_DATE] == snapshot_date,
                DENOM_TRB,
            ].values[0]
            denom_mktvalue = portfolio_series_denominator.loc[ # O(n) scan — BUG 2
                portfolio_series_denominator[FIELD_DATE] == snapshot_date,
                DENOM_MWH,
            ].values[0]
            if denom != 0:
                snapshot[FIELD_EVAL_TOTAL_RETURN_BASIS_WEIGHTS] = (
                    snapshot[FIELD_EVAL_TOTAL_RETURN_BASIS] / denom
                )
                snapshot[FIELD_EVAL_POSITION_BASIS_WEIGHTS] = (
                    snapshot[FIELD_EVAL_POSITION_BASIS] / denom
                )
            if denom_mktvalue != 0:
                snapshot[FIELD_EVAL_MKTVALUE_WEIGHTS_HLDS] = (
                    snapshot[FIELD_EVAL_MKTVALUE] / denom_mktvalue * 100
                )

        def aggregate_metric(
            snapshot: pd.DataFrame,
            m: str,
            portfolio_series_denominator: pd.DataFrame,
        ) -> float:
            \"\"\"Aggregate metric m for a single date.
            Source: functions_aggregation.aggregate_metrics_on_single_period_snapshot\"\"\"
            if m not in snapshot.columns:
                return None
            snapshot_date = snapshot[FIELD_DATE].values[0]
            denom = portfolio_series_denominator.loc[          # O(n) scan — BUG 3
                portfolio_series_denominator[FIELD_DATE] == snapshot_date,
                DENOM_TRB,
            ].values[0]
            if denom == 0:
                return 0.0
            if "return" in m:
                weights = snapshot[FIELD_EVAL_TOTAL_RETURN_BASIS_WEIGHTS]
                return ((snapshot[m] - 1) * weights).sum(skipna=True) + 1
            return snapshot[m].sum(skipna=True)

        def run_aggregation(
            portfolio_daily_fields: pd.DataFrame,
            metrics: List[str],
        ) -> dict:
            \"\"\"Aggregate all metrics over all dates.
            Source: functions_aggregation.aggregate (core loop).\"\"\"
            DATE_D = FIELD_DATE + "_d"
            portfolio_daily_fields = portfolio_daily_fields.copy()
            portfolio_daily_fields[DATE_D] = portfolio_daily_fields[FIELD_DATE]
            daily = portfolio_daily_fields.groupby([DATE_D])

            dates = daily.first().index.tolist()
            portfolio_series_denominator = pd.DataFrame({
                FIELD_DATE: dates,
                DENOM_TRB: daily[FIELD_EVAL_TOTAL_RETURN_BASIS].sum().tolist(),
                DENOM_MWH: daily[FIELD_EVAL_MKTVALUE].sum().tolist(),
            })

            # Pass 1: compute and store weights for every position row
            for _, snap in daily:
                compute_weights_and_ctr(snap, portfolio_series_denominator)
                for col in [FIELD_EVAL_TOTAL_RETURN_BASIS_WEIGHTS,
                            FIELD_EVAL_POSITION_BASIS_WEIGHTS,
                            FIELD_EVAL_MKTVALUE_WEIGHTS_HLDS]:
                    if col in snap.columns:
                        portfolio_daily_fields.loc[snap.index, col] = snap[col].values

            # Recreate groupby so pass-2 apply() sees the weight columns just written
            daily = portfolio_daily_fields.groupby([DATE_D])

            # Pass 2: aggregate each metric — one groupby.apply() call per metric (O(n_metrics))
            portfolio_series: dict = {FIELD_DATE: dates}
            for metric in metrics:                             # O(n_metrics) apply calls — BUG 4
                result = daily.apply(
                    lambda x: aggregate_metric(
                        x.reset_index(drop=True), metric, portfolio_series_denominator
                    ),
                    include_groups=False,
                )
                portfolio_series[metric] = result.tolist()

            return portfolio_series, portfolio_daily_fields
    """)

    # ── reference results from the original (slow) version ────────────────────
    import datetime as _dt
    rows = []
    for d_off, dt in enumerate([_dt.date(2024, 1, 1), _dt.date(2024, 1, 2), _dt.date(2024, 1, 3)]):
        for j, tkr in enumerate(["AAPL", "MSFT", "GOOG"]):
            trb = (j + 1) * 1000 + d_off * 50
            rows.append({
                "date": dt, "ticker": tkr,
                "total_return_basis": float(trb),
                "position_basis":     float(trb * 0.8),
                "mkt_value":          float(trb * 1.05),
                "return":             1.01 + j * 0.005 + d_off * 0.001,
                "pnl":                float(trb * 0.01),
            })
    df_ref = pd.DataFrame(rows)
    metrics = ["return", "pnl"]

    ns_orig: dict = {}
    exec(src, ns_orig)
    ref_series, ref_df = ns_orig["run_aggregation"](df_ref.copy(), metrics)

    # ── snapshot directory, then let agent fix ─────────────────────────────────
    target = tmp_path / _FILENAME
    target.write_text(src)
    py_files_before = {f.name for f in tmp_path.iterdir() if f.suffix == ".py"}

    result = _run(
        "In solution.py (extracted from oport/functions/functions_aggregation.py) "
        "fix the four O(n²) inefficiencies in place. Do NOT create any new file.\n\n"
        "1. compute_weights_and_ctr: the two '.loc[...FIELD_DATE == snapshot_date...]' "
        "DataFrame scans are O(n) each. Replace them with O(1) dict lookups. "
        "Build dicts {date: value} from portfolio_series_denominator before the loop "
        "and pass them instead of the DataFrame.\n"
        "2. aggregate_metric: same .loc[] scan. Replace with dict lookup.\n"
        "3. run_aggregation: the 'for metric in metrics' loop calls daily.apply() once "
        "per metric — O(n_metrics) groupby operations. Replace with a single apply() "
        "that returns a dict of all metrics per snapshot, then unpack. "
        "IMPORTANT: pandas groupby.apply() returns a Series of dicts (not a DataFrame) "
        "when the lambda returns a dict. Unpack with: "
        "`portfolio_series[metric] = [r[metric] for r in all_results]` "
        "NOT `all_results[metric].tolist()`.\n\n"
        "All computed numeric values must stay identical to the original. "
        "Edit solution.py in place only.",
        tmp_path, src,
        retries=5, retry_base=15.0,
        max_rounds=20,
    )

    # ── no new Python files ────────────────────────────────────────────────────
    py_files_after = {f.name for f in tmp_path.iterdir() if f.suffix == ".py"}
    new_py_files = py_files_after - py_files_before
    assert not new_py_files, (
        f"agent must not create new .py files; created: {sorted(new_py_files)}"
    )

    # ── structural: O(n²) .loc[] date scans must be gone ──────────────────────
    import re
    loc_date_scan = re.search(
        r'\.loc\s*\[.*?FIELD_DATE\s*==\s*snapshot_date', result, re.DOTALL
    )
    assert loc_date_scan is None, (
        "O(n²) .loc[FIELD_DATE == snapshot_date] scan must be replaced with dict lookup"
    )

    # ── valid Python ───────────────────────────────────────────────────────────
    import py_compile, tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode="w") as tf:
        tf.write(result)
        tf_path = tf.name
    try:
        py_compile.compile(tf_path, doraise=True)
    finally:
        os.unlink(tf_path)

    # ── behavioral equivalence ─────────────────────────────────────────────────
    ns_fixed: dict = {}
    exec(result, ns_fixed)
    fixed_series, fixed_df = ns_fixed["run_aggregation"](df_ref.copy(), metrics)

    # Aggregated metric values must match exactly
    for metric in metrics:
        for i, (v_orig, v_fixed) in enumerate(zip(ref_series[metric], fixed_series[metric])):
            assert v_orig is None and v_fixed is None or abs(v_orig - v_fixed) < 1e-9, (
                f"behavioral change in '{metric}' at index {i}: {v_orig} → {v_fixed}"
            )

    # Per-position weights must match
    weight_cols = [
        "weight_on_total_return_basis",
        "weight_on_position_basis",
        "weight_on_mkt_value_hlds",
    ]
    for col in weight_cols:
        if col in ref_df.columns and col in fixed_df.columns:
            pd.testing.assert_series_equal(
                ref_df[col].reset_index(drop=True),
                fixed_df[col].reset_index(drop=True),
                check_names=False, rtol=1e-9,
                obj=f"weight column '{col}'"
            )


# ═══════════════════════════════════════════════════════════════════════════════
# 63 – efficiency workflow: real-world file must not corrupt field names
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.integration
@pytest.mark.timeout(1500)
def test_63_efficiency_no_field_corruption(tmp_path):
    """
    Run the efficiency prompt against the real functions_aggregation.py.
    Guard assertions:
      - No UPPER_CASE constant renamed to MixedCase (fields.Field_xxx pattern absent)
      - def count unchanged (no functions deleted)
      - import count unchanged (no imports deleted)
      - file compiles cleanly
    The write_file large-file guard must ensure the agent uses python3 one-liner
    patches instead of rewriting the whole file.
    """
    import shutil, subprocess, re

    REAL_FILE = Path("/Users/albertogallini/pythonprj/oport_public/oport/functions/functions_aggregation.py")
    if not REAL_FILE.exists():
        pytest.skip("oport_public not found — skipping production-file test")

    # ── baseline metrics ──────────────────────────────────────────────────────
    original = REAL_FILE.read_text()
    original_def_count    = original.count("\ndef ")
    original_import_count = sum(1 for l in original.splitlines()
                                if l.startswith("from ") or l.startswith("import "))

    # ── set up tmp_path with oport stub ──────────────────────────────────────
    oport_pkg = tmp_path / "oport"
    oport_pkg.mkdir()
    (oport_pkg / "__init__.py").write_text("")
    (oport_pkg / "fields.py").write_text("""\
FIELD_DATE = "date"
FIELD_TICKER = "ticker"
FIELD_ASSET_ID = "asset_id"
FIELD_TREE_POSITION_ID = "position_id"
FIELD_EVAL_MKTVALUE = "mkt_value"
FIELD_EVAL_M2M_BOD = "m2m_bod"
FIELD_EVAL_MKTVALUE_WEIGHTS_HLDS = "weight_on_mkt_value_hlds"
FIELD_EVAL_TOTAL_RETURN_BASIS_WEIGHTS = "weight_on_total_return_basis"
FIELD_EVAL_POSITION_BASIS_WEIGHTS = "weight_on_position_basis"
FIELD_EVAL_CTR_TO_RETURN = "ctr_to_return"
FIELD_EVAL_CTR_TO_RETURN_LCL_CCY = "ctr_to_return_lcl_ccy"
FIELD_EVAL_RETURN = "return"
FIELD_EVAL_RETURN_LCL_CCY = "return_lcl_ccy"
FIELD_EVAL_RETURN_HLDS = "return_hlds"
FIELD_EVAL_RETURN_HLDS_LCL_CCY = "return_hlds_lcl_ccy"
FIELD_EVAL_TOTAL_RETURN_BASIS = "total_return_basis"
FIELD_EVAL_POSITION_BASIS = "position_basis"
FIELD_EVAL_CCY_RETURN = "ccy_return"
FIELD_EVAL_TRANSACTION_RETURN = "transaction_return"
FIELD_EVAL_TRANSACTION_RETURN_LCL_CCY = "transaction_return_lcl_ccy"
FIELD_EVAL_ACC_T_RETURN = "acc_return"
FIELD_EVAL_ACC_T_RETURN_LCL_CCY = "acc_return_lcl_ccy"
FIELD_EVAL_ACC_T_CCY_RETURN = "acc_ccy_return"
TREE_BENCHMARK_SUFFIX = "_bench"
TREE_NOT_CLASSIFIED_VALUE = "Not Classified"
RETURNS_1_BASE = ["return", "return_lcl_ccy", "return_hlds", "return_hlds_lcl_ccy",
                  "ccy_return", "transaction_return", "transaction_return_lcl_ccy"]
BASIC_HOLDINGS_FIELDS = ["date", "ticker", "mkt_value"]
BASIC_POSITION_FIELDS = ["date", "ticker", "asset_id"]
BASIC_POSITON_DESCR_FIELDS = ["ticker"]
BASIC_MARKET_DATA_INPUT_FIELDS = ["date", "mkt_value", "m2m_bod"]
CHARACTERISTICS_FIELDS = ["date", "ticker"]
ACC_OVER_TIME_DAILY_FIELDS = ["acc_return", "acc_return_lcl_ccy", "acc_ccy_return"]
""")

    # Copy target file flat into tmp_path (agent edits it as functions_aggregation.py)
    target = tmp_path / "functions_aggregation.py"
    shutil.copy(REAL_FILE, target)

    # ── run agent ─────────────────────────────────────────────────────────────
    task = (
        "Find the code inefficiencies: the worst 3 and fix them. "
        "Build unit tests around the functions you change to make sure you do not "
        "change the behaviour. At least 3 different inputs per unit test. "
        "The file to edit is: functions_aggregation.py"
    )
    conv: list[dict] = []
    asyncio.run(
        agent_run(
            task, "", tmp_path, "Python", conv,
            model=MODEL, max_tokens=TOKENS,
            max_rounds=10, context_budget=BUDGET,
        )
    )

    # ── assertions ────────────────────────────────────────────────────────────
    result = target.read_text()

    # 1. No MixedCase field renames — every fields.Xxx must be fields.FIELD_/fields.UPPER
    bad = re.findall(r'fields\.[A-Z][a-z][A-Za-z_]+', result)
    assert not bad, (
        f"Field names corrupted: model renamed UPPER_CASE to MixedCase: {bad[:5]}"
    )

    # 2. def count must not have decreased
    new_def_count = result.count("\ndef ")
    assert new_def_count >= original_def_count, (
        f"Functions deleted: was {original_def_count}, now {new_def_count}"
    )

    # 3. import count must not have decreased
    new_import_count = sum(1 for l in result.splitlines()
                           if l.startswith("from ") or l.startswith("import "))
    assert new_import_count >= original_import_count, (
        f"Imports deleted: was {original_import_count}, now {new_import_count}"
    )

    # 4. file must compile
    proc = subprocess.run(
        ["python3", "-m", "py_compile", "functions_aggregation.py"],
        cwd=str(tmp_path), capture_output=True, text=True,
    )
    assert proc.returncode == 0, f"py_compile failed:\n{proc.stderr}"
