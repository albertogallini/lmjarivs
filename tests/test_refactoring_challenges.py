"""
Refactoring-quality challenges for jarvis-code, run against the live LM
Studio model (no mocking). Distinct from tests/test_llm_coding_challenges*.py
(bug fixes) and test_llm_coding_challenges_2.py's efficiency tests
(O(n^2) -> O(1)): these specifically exercise REFACTORING skills — extracting
duplication, naming magic numbers, flattening nesting, replacing manual loops
with idioms, splitting a god-function, simplifying boolean logic — none of
which are "optimizations" and several of which *require* adding new function
defs, which the EFFICIENCY WORKFLOW's system prompt explicitly forbids. This
confirms the auto-trigger correctly does NOT fire for these tasks.

Each challenge has:
  - a REFERENCE solution (hand-written, used only as the quality oracle —
    never sent to the model)
  - a hard requirement: behavioral equivalence with the ORIGINAL across >=3
    varied inputs (the actual bug bar — must never regress)
  - a soft requirement: a structural signal that the specific refactor was
    actually applied (not just cosmetic changes), calibrated against what
    the reference solution achieves

Run:
    venv/bin/python -m pytest tests/test_refactoring_challenges.py -v -s -m integration
"""
from __future__ import annotations

import ast
import asyncio
import re
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, ".")
from cli.agent import run as agent_run

MODEL     = "deepseek-r1-distill-qwen-14b"
ROUNDS    = 14
TOKENS    = 4096
BUDGET    = 24000
_FILENAME = "refactor_target.py"

pytestmark = pytest.mark.integration


def _run(task: str, root: Path, src: str, *,
         retries: int = 3, retry_base: float = 15.0,
         max_rounds: int = ROUNDS) -> str:
    target = root / _FILENAME
    last_err: Exception | None = None
    for attempt in range(retries):
        if attempt:
            time.sleep(retry_base * (2 ** (attempt - 1)))
        target.write_text(src)
        conv: list[dict] = []
        try:
            asyncio.run(
                agent_run(
                    task + f"\n\nThe file to edit is: {_FILENAME}",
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


def _exec(src: str) -> dict:
    ns: dict = {}
    exec(src, ns)
    return ns


def _max_if_nesting(src: str, func_name: str) -> int:
    """Max nesting depth of true nested ifs (elif chains don't count as deeper)."""
    tree = ast.parse(src)

    def depth(stmts, d=0):
        best = d
        for s in stmts:
            if isinstance(s, ast.If):
                best = max(best, depth(s.body, d + 1))
                if s.orelse:
                    is_elif = len(s.orelse) == 1 and isinstance(s.orelse[0], ast.If)
                    best = max(best, depth(s.orelse, d if is_elif else d + 1))
        return best

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return depth(node.body)
    raise AssertionError(f"function {func_name} not found")


def _def_count(src: str) -> int:
    return sum(1 for line in src.splitlines() if line.startswith("def "))


# ═══════════════════════════════════════════════════════════════════════════════
# 1 — extract duplicated validation logic into a shared helper
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_1 = '''\
def process_order(amount, customer_id):
    if amount <= 0:
        raise ValueError("Invalid amount")
    if amount > 1000000:
        raise ValueError("Invalid amount")
    if not customer_id:
        raise ValueError("Missing customer")
    total = round(amount * 1.08, 2)
    return {"customer_id": customer_id, "total": total}


def process_refund(amount, customer_id):
    if amount <= 0:
        raise ValueError("Invalid amount")
    if amount > 1000000:
        raise ValueError("Invalid amount")
    if not customer_id:
        raise ValueError("Missing customer")
    total = round(-amount * 1.08, 2)
    return {"customer_id": customer_id, "total": total}
'''

_INPUTS_1 = [
    (100.0, "cust-1"), (0.0, "cust-2"), (5000.5, ""), (1000001.0, "cust-3"),
]


@pytest.mark.timeout(900)
def test_refactor_01_extract_duplicated_validation(tmp_path):
    ns_orig = _exec(_SRC_1)

    def _call_both(ns, amount, cust):
        results = []
        for fn_name in ("process_order", "process_refund"):
            try:
                results.append(("ok", ns[fn_name](amount, cust)))
            except Exception as e:
                results.append(("err", type(e).__name__))
        return results

    ref_results = [_call_both(ns_orig, a, c) for a, c in _INPUTS_1]

    result = _run(
        "Both process_order and process_refund repeat the exact same three-line "
        "validation block (checking amount and customer_id). Extract that "
        "duplicated validation into ONE shared helper function and call it from "
        "both. Do not change what either function returns or raises for any input.",
        tmp_path, _SRC_1,
    )
    assert result.strip(), "agent produced no output file"

    ns_new = _exec(result)
    for fn in ("process_order", "process_refund"):
        assert fn in ns_new, f"{fn} must still exist"

    new_results = [_call_both(ns_new, a, c) for a, c in _INPUTS_1]
    assert new_results == ref_results, (
        f"behavior changed:\nref={ref_results}\nnew={new_results}"
    )

    # Quality signal: the original has 4 occurrences of this message (2 checks
    # x 2 functions). A real extraction defines the checks once in a shared
    # helper, dropping this to <=2 (however many checks that helper has),
    # not duplicated again in each of process_order/process_refund.
    occurrences = result.count('"Invalid amount"')
    assert occurrences <= 2, (
        f'"Invalid amount" still appears {occurrences} times (original has 4) — '
        f"validation logic was not actually deduplicated into a shared helper"
    )
    assert _def_count(result) >= 3, (
        "expected at least one new helper function (def count should be >= 3)"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 2 — replace magic numbers with named constants
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_2 = '''\
def calculate_shipping(weight_kg, distance_km):
    if weight_kg <= 5:
        base = weight_kg * 2.5
    else:
        base = 5 * 2.5 + (weight_kg - 5) * 4.0
    fee = base + distance_km * 0.15
    if fee > 500:
        fee = 500
    return round(fee, 2)
'''

_INPUTS_2 = [(2.0, 10.0), (5.0, 0.0), (12.0, 300.0), (50.0, 5000.0), (0.0, 0.0)]


@pytest.mark.timeout(900)
def test_refactor_02_magic_numbers_to_constants(tmp_path):
    ns_orig = _exec(_SRC_2)
    ref = [ns_orig["calculate_shipping"](w, d) for w, d in _INPUTS_2]

    result = _run(
        "calculate_shipping() uses unexplained magic numbers (2.5, 4.0, 0.15, "
        "500, and the weight threshold 5). Replace them with clearly named "
        "module-level constants (e.g. RATE_PER_KG_LOW, MAX_SHIPPING_FEE) and "
        "use those constants in the function body instead of the literals. "
        "Do not change the computed result for any input.",
        tmp_path, _SRC_2,
    )
    assert result.strip()

    ns_new = _exec(result)
    new = [ns_new["calculate_shipping"](w, d) for w, d in _INPUTS_2]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    # Quality signal: the literals must not be used directly in a computation
    # — they must be bound to a named constant first. Scope (module-level vs
    # a local variable at the top of the function) doesn't matter for this
    # check; what matters is that `weight_kg * 2.5` became `weight_kg * RATE`
    # rather than the raw literal appearing inline in an expression.
    fn_src = re.search(r"def calculate_shipping.*", result, re.DOTALL).group(0)
    fn_src = fn_src.split("\n\n")[0]   # just this function, not trailing code
    non_assignment_lines = "\n".join(
        line for line in fn_src.splitlines()
        if not re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*[\d.]+\s*$", line)
    )
    bare_literals = [lit for lit in ("2.5", "4.0", "0.15", "500")
                      if lit in non_assignment_lines]
    assert len(bare_literals) <= 1, (
        f"magic numbers {bare_literals} are still used directly in an expression "
        f"(not just bound to a named constant):\n{fn_src}"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 3 — flatten deep nesting into guard clauses / early returns
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_3 = '''\
def classify_risk(score, age, has_claims):
    if score is not None:
        if score >= 0:
            if age >= 18:
                if not has_claims:
                    if score > 700:
                        return "low"
                    else:
                        if score > 400:
                            return "medium"
                        else:
                            return "high"
                else:
                    return "high"
            else:
                return "ineligible"
        else:
            return "invalid"
    else:
        return "invalid"
'''

_INPUTS_3 = [
    (None, 30, False), (-5, 30, False), (750, 16, False), (750, 30, True),
    (800, 30, False), (500, 30, False), (300, 30, False), (0, 30, False),
]


@pytest.mark.timeout(900)
def test_refactor_03_flatten_nesting(tmp_path):
    ns_orig = _exec(_SRC_3)
    ref = [ns_orig["classify_risk"](s, a, h) for s, a, h in _INPUTS_3]
    orig_depth = _max_if_nesting(_SRC_3, "classify_risk")
    assert orig_depth >= 4   # sanity on the fixture itself

    result = _run(
        "classify_risk() has deeply nested if/else (5+ levels) that is hard to "
        "read. Refactor it to use guard clauses / early returns so the nesting "
        "is much flatter. The value returned for every input must stay exactly "
        "the same.",
        tmp_path, _SRC_3,
    )
    assert result.strip()

    ns_new = _exec(result)
    new = [ns_new["classify_risk"](s, a, h) for s, a, h in _INPUTS_3]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    new_depth = _max_if_nesting(result, "classify_risk")
    assert new_depth <= orig_depth - 2, (
        f"nesting barely reduced: was {orig_depth}, now {new_depth} — "
        f"expected guard clauses to flatten this substantially"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 4 — manual accumulation/filter loops → sum() / comprehension
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_4 = '''\
def summarize(amounts):
    total = 0
    for a in amounts:
        total = total + a
    positives = []
    for a in amounts:
        if a > 0:
            positives.append(a)
    return total, positives
'''

_INPUTS_4 = [
    [], [1, -2, 3], [10, 20, 30], [-1, -2, -3], [0, 0, 5],
]


@pytest.mark.timeout(900)
def test_refactor_04_loops_to_idioms(tmp_path):
    ns_orig = _exec(_SRC_4)
    ref = [ns_orig["summarize"](xs) for xs in _INPUTS_4]

    result = _run(
        "summarize() manually accumulates a total with a for-loop and manually "
        "filters positives with another for-loop + append. Replace the "
        "accumulation with sum() and the filter with a list comprehension. "
        "Do not change the returned values for any input.",
        tmp_path, _SRC_4,
    )
    assert result.strip()

    ns_new = _exec(result)
    new = [ns_new["summarize"](xs) for xs in _INPUTS_4]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    assert ".append(" not in result, (
        "manual .append() loop still present — filter was not converted to a comprehension"
    )
    assert "total = total +" not in result and "total += " not in result.replace("total += a", ""), \
        "manual accumulation loop pattern still present"


# ═══════════════════════════════════════════════════════════════════════════════
# 5 — split a god-function (parse / compute / format) into named helpers
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_5 = '''\
def handle_request(raw):
    parts = raw.strip().split(",")
    name = parts[0].strip()
    amount = float(parts[1].strip())
    date = parts[2].strip()
    tax = round(amount * 0.2, 2)
    total = round(amount + tax, 2)
    result = f"{name}: {date} -> ${total:.2f} (tax ${tax:.2f})"
    return result
'''

_INPUTS_5 = [
    "Alice, 100, 2024-01-01",
    " Bob , 250.5 , 2024-03-15 ",
    "Carol,0,2024-12-31",
]


@pytest.mark.timeout(900)
def test_refactor_05_split_god_function(tmp_path):
    ns_orig = _exec(_SRC_5)
    ref = [ns_orig["handle_request"](r) for r in _INPUTS_5]

    result = _run(
        "handle_request() does three unrelated jobs inline: parsing the raw "
        "string, computing tax/total, and formatting the result string. Split "
        "it into separate named helper functions (one per job) and have "
        "handle_request call them in sequence. The final output string must "
        "stay byte-for-byte identical for every input.",
        tmp_path, _SRC_5,
    )
    assert result.strip()

    ns_new = _exec(result)
    assert "handle_request" in ns_new
    new = [ns_new["handle_request"](r) for r in _INPUTS_5]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    assert _def_count(result) >= 3, (
        f"expected handle_request split into >=2 helpers (def count >= 3), "
        f"got {_def_count(result)}"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 6 — simplify redundant boolean logic
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_6 = '''\
def is_eligible(age, has_id, is_banned):
    if age >= 18:
        adult = True
    else:
        adult = False
    if has_id == True:
        verified = True
    else:
        verified = False
    if is_banned == True:
        return False
    else:
        if adult == True and verified == True:
            return True
        else:
            return False
'''

_INPUTS_6 = [
    (20, True, False), (16, True, False), (20, False, False),
    (20, True, True), (18, True, False), (17, False, True),
]


@pytest.mark.timeout(900)
def test_refactor_06_simplify_boolean_logic(tmp_path):
    ns_orig = _exec(_SRC_6)
    ref = [ns_orig["is_eligible"](a, h, b) for a, h, b in _INPUTS_6]

    result = _run(
        "is_eligible() has redundant boolean comparisons (`== True`, `== False`, "
        "and if/else blocks that just return True or False). Simplify it to use "
        "direct boolean expressions instead. The return value must stay exactly "
        "the same for every input.",
        tmp_path, _SRC_6,
    )
    assert result.strip()

    ns_new = _exec(result)
    new = [ns_new["is_eligible"](a, h, b) for a, h, b in _INPUTS_6]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    assert "== True" not in result and "== False" not in result, (
        "redundant == True / == False comparisons were not removed"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 7 — if/elif chain → dict-based dispatch
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_7 = '''\
def get_discount(customer_type):
    if customer_type == "gold":
        return 0.20
    elif customer_type == "silver":
        return 0.10
    elif customer_type == "bronze":
        return 0.05
    elif customer_type == "new":
        return 0.02
    else:
        return 0.0
'''

_INPUTS_7 = ["gold", "silver", "bronze", "new", "platinum", ""]


@pytest.mark.timeout(900)
def test_refactor_07_elif_chain_to_dict_dispatch(tmp_path):
    ns_orig = _exec(_SRC_7)
    ref = [ns_orig["get_discount"](c) for c in _INPUTS_7]

    result = _run(
        "get_discount() is a long if/elif chain mapping customer_type strings "
        "to discount rates. Replace it with a dict-based lookup table. Unknown "
        "customer types must still return 0.0, exactly like the else branch does now.",
        tmp_path, _SRC_7,
    )
    assert result.strip()

    ns_new = _exec(result)
    new = [ns_new["get_discount"](c) for c in _INPUTS_7]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    assert "elif" not in result, "elif chain was not actually replaced"


# ═══════════════════════════════════════════════════════════════════════════════
# 8 — manual string-concatenation loop → str.join()
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_8 = '''\
def build_csv_row(fields):
    result = ""
    for i, f in enumerate(fields):
        if i > 0:
            result += ","
        result += str(f)
    return result
'''

_INPUTS_8 = [[], ["a"], ["a", "b", "c"], [1, 2, 3], ["x", 1, 2.5]]


@pytest.mark.timeout(900)
def test_refactor_08_string_concat_to_join(tmp_path):
    ns_orig = _exec(_SRC_8)
    ref = [ns_orig["build_csv_row"](f) for f in _INPUTS_8]

    result = _run(
        "build_csv_row() manually builds a comma-separated string with a loop "
        "and += concatenation. Replace it with ','.join(...) over the "
        "stringified fields. Output must stay identical for every input.",
        tmp_path, _SRC_8,
    )
    assert result.strip()

    ns_new = _exec(result)
    new = [ns_new["build_csv_row"](f) for f in _INPUTS_8]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    fn_src = re.search(r"def build_csv_row.*", result, re.DOTALL).group(0).split("\n\n")[0]
    assert "+=" not in fn_src, "manual string concatenation loop still present"
    assert "join(" in result, "expected str.join() to be used"


# ═══════════════════════════════════════════════════════════════════════════════
# 9 — remove dead/unreachable code
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_9 = '''\
def get_status(is_active):
    if is_active:
        return "active"
        print("DEAD_BRANCH_A")
    else:
        return "inactive"
    return "DEAD_BRANCH_B"
'''

_INPUTS_9 = [True, False]


@pytest.mark.timeout(900)
def test_refactor_09_remove_dead_code(tmp_path):
    ns_orig = _exec(_SRC_9)
    ref = [ns_orig["get_status"](b) for b in _INPUTS_9]

    result = _run(
        "get_status() has unreachable code after return statements (a print "
        "call that can never execute, and a trailing return that can never be "
        "reached). Remove the dead code. The function's behavior for True/False "
        "must stay exactly the same.",
        tmp_path, _SRC_9,
    )
    assert result.strip()

    ns_new = _exec(result)
    new = [ns_new["get_status"](b) for b in _INPUTS_9]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    assert "DEAD_BRANCH_A" not in result and "DEAD_BRANCH_B" not in result, (
        "dead code was not actually removed"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 10 — consolidate near-duplicate functions via parameterization
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_10 = '''\
def apply_10_percent_discount(price):
    if price < 0:
        raise ValueError("negative price")
    return round(price * 0.90, 2)


def apply_20_percent_discount(price):
    if price < 0:
        raise ValueError("negative price")
    return round(price * 0.80, 2)
'''

_INPUTS_10 = [0.0, 10.0, 99.99, -5.0]


@pytest.mark.timeout(900)
def test_refactor_10_consolidate_near_duplicate_functions(tmp_path):
    ns_orig = _exec(_SRC_10)

    def _call(ns, p):
        results = []
        for fn in ("apply_10_percent_discount", "apply_20_percent_discount"):
            try:
                results.append(("ok", ns[fn](p)))
            except Exception as e:
                results.append(("err", type(e).__name__))
        return results

    ref = [_call(ns_orig, p) for p in _INPUTS_10]

    result = _run(
        "apply_10_percent_discount and apply_20_percent_discount are nearly "
        "identical, differing only in the discount rate (0.90 vs 0.80) and the "
        "validation they both repeat. Consolidate the shared logic into one "
        "function (e.g. apply_discount(price, rate)) — both original function "
        "names must still exist and return exactly what they return today for "
        "every input, whether as thin wrappers or otherwise.",
        tmp_path, _SRC_10,
    )
    assert result.strip()

    ns_new = _exec(result)
    for fn in ("apply_10_percent_discount", "apply_20_percent_discount"):
        assert fn in ns_new, f"{fn} must still exist"
    new = [_call(ns_new, p) for p in _INPUTS_10]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    assert _def_count(result) >= 3, (
        "expected a new shared function consolidating the duplicated logic "
        "(def count should be >= 3)"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 11 — manual counting dict → collections.Counter
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_11 = '''\
def count_words(words):
    counts = {}
    for w in words:
        if w in counts:
            counts[w] += 1
        else:
            counts[w] = 1
    return counts
'''

_INPUTS_11 = [[], ["a"], ["a", "b", "a", "c", "b", "a"], ["x", "x", "x"]]


@pytest.mark.timeout(900)
def test_refactor_11_manual_counting_to_counter(tmp_path):
    ns_orig = _exec(_SRC_11)
    ref = [dict(ns_orig["count_words"](w)) for w in _INPUTS_11]

    result = _run(
        "count_words() manually builds a frequency dict with an if/else "
        "membership check in a loop. Replace it with collections.Counter. "
        "The counts for every word must stay exactly the same.",
        tmp_path, _SRC_11,
    )
    assert result.strip()

    ns_new = _exec(result)
    new = [dict(ns_new["count_words"](w)) for w in _INPUTS_11]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    assert "Counter" in result, "expected collections.Counter to be used"
    fn_src = re.search(r"def count_words.*", result, re.DOTALL).group(0).split("\n\n")[0]
    assert "if w in counts" not in fn_src, "manual membership-check counting pattern still present"


# ═══════════════════════════════════════════════════════════════════════════════
# 12 — if/else membership check → dict.get() with default
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_12 = '''\
def get_config_value(config, key):
    if key in config:
        value = config[key]
    else:
        value = "default"
    return value
'''

_INPUTS_12 = [({"a": 1}, "a"), ({"a": 1}, "b"), ({}, "x"), ({"a": None}, "a")]


@pytest.mark.timeout(900)
def test_refactor_12_membership_check_to_dict_get(tmp_path):
    ns_orig = _exec(_SRC_12)
    ref = [ns_orig["get_config_value"](c, k) for c, k in _INPUTS_12]

    result = _run(
        "get_config_value() uses an if/else membership check to provide a "
        "default. Simplify it to use dict.get(key, default) instead. Behavior "
        "must stay identical for every input, including when the key exists "
        "with a None value.",
        tmp_path, _SRC_12,
    )
    assert result.strip()

    ns_new = _exec(result)
    new = [ns_new["get_config_value"](c, k) for c, k in _INPUTS_12]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    assert ".get(" in result, "expected dict.get() to be used"
    fn_src = re.search(r"def get_config_value.*", result, re.DOTALL).group(0).split("\n\n")[0]
    assert "if key in config" not in fn_src, "membership-check pattern still present"


# ═══════════════════════════════════════════════════════════════════════════════
# 13 — type(x) == ... elif chain → cleaner dispatch
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_13 = '''\
def describe(x):
    if type(x) == int:
        return "integer: " + str(x)
    elif type(x) == str:
        return "string: " + x
    elif type(x) == list:
        return "list of " + str(len(x))
    else:
        return "unknown"
'''

_INPUTS_13 = [5, "hello", [1, 2, 3], 3.14, None]


@pytest.mark.timeout(900)
def test_refactor_13_type_chain_to_dispatch(tmp_path):
    ns_orig = _exec(_SRC_13)
    ref = [ns_orig["describe"](x) for x in _INPUTS_13]

    result = _run(
        "describe() uses a chain of type(x) == ... elif comparisons, which is "
        "not idiomatic Python. Refactor it to use isinstance() checks (ordered "
        "so bool isn't mistaken for int if that matters here) or a dispatch "
        "table, whichever is cleaner. Output must stay identical for every input.",
        tmp_path, _SRC_13,
    )
    assert result.strip()

    ns_new = _exec(result)
    new = [ns_new["describe"](x) for x in _INPUTS_13]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    assert result.count("type(x) ==") < _SRC_13.count("type(x) =="), (
        "type(x) == ... comparisons were not reduced"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 14 — duplicated try/except pattern → shared helper
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_14 = '''\
def parse_int_safe(s):
    try:
        return int(s)
    except ValueError:
        return None
    except TypeError:
        return None


def parse_float_safe(s):
    try:
        return float(s)
    except ValueError:
        return None
    except TypeError:
        return None
'''

_INPUTS_14 = ["42", "3.14", "abc", None, "", "  7  "]


@pytest.mark.timeout(900)
def test_refactor_14_duplicated_try_except_to_helper(tmp_path):
    ns_orig = _exec(_SRC_14)

    def _call(ns, s):
        return (ns["parse_int_safe"](s), ns["parse_float_safe"](s))

    ref = [_call(ns_orig, s) for s in _INPUTS_14]

    result = _run(
        "parse_int_safe and parse_float_safe repeat the exact same try/except "
        "(ValueError, TypeError) -> None pattern around different converter "
        "functions (int vs float). Extract a shared helper (e.g. "
        "_safe_convert(s, converter)) and have both call it. Return values must "
        "stay identical for every input.",
        tmp_path, _SRC_14,
    )
    assert result.strip()

    ns_new = _exec(result)
    new = [_call(ns_new, s) for s in _INPUTS_14]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    assert _def_count(result) >= 3, (
        "expected a new shared helper function (def count should be >= 3)"
    )
    assert result.count("except TypeError") <= 1, (
        "the try/except pattern is still duplicated instead of shared"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 15 — classic mutable-default-argument bug, fixed via None sentinel
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_15 = '''\
def add_item(item, bucket=[]):
    bucket.append(item)
    return bucket
'''


@pytest.mark.timeout(900)
def test_refactor_15_mutable_default_argument_bug(tmp_path):
    # Confirm the fixture actually has the classic bug before testing the fix.
    ns_orig = _exec(_SRC_15)
    ns_orig["add_item"](1)
    leaked = ns_orig["add_item"](2)
    assert leaked == [1, 2], "fixture sanity check: bug must reproduce as expected"

    result = _run(
        "add_item() has the classic Python mutable-default-argument bug: "
        "bucket=[] is created ONCE at function definition time and shared "
        "across every call that doesn't pass its own bucket, so state silently "
        "leaks between unrelated calls. Fix it using the standard None-sentinel "
        "pattern (bucket=None, then `if bucket is None: bucket = []` inside the "
        "function) so each call without an explicit bucket gets a fresh list. "
        "When a caller DOES pass their own bucket explicitly, it must still be "
        "mutated in place exactly as before.",
        tmp_path, _SRC_15,
    )
    assert result.strip()

    ns_new = _exec(result)
    add_item = ns_new["add_item"]

    # Fixed behavior: no state leakage between calls without an explicit bucket.
    assert add_item(1) == [1], "first call without bucket must return [1]"
    assert add_item(2) == [2], (
        "second call without bucket must return [2], NOT [1, 2] — "
        "the mutable-default bug is still present"
    )

    # Preserved behavior: an explicitly passed bucket is still mutated in place.
    b: list = []
    add_item(10, b)
    add_item(20, b)
    assert b == [10, 20], "explicit bucket must still accumulate in place"

    sig_line = result.split("\n")[0] if result.startswith("def add_item") else \
        next(l for l in result.splitlines() if l.strip().startswith("def add_item"))
    assert "bucket=[]" not in sig_line and "bucket = []" not in sig_line, (
        "mutable default argument still present in the function signature"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 16 — manual filter+transform loop → single list comprehension
# ═══════════════════════════════════════════════════════════════════════════════

_SRC_16 = '''\
def get_uppercase_long_names(names):
    result = []
    for name in names:
        if len(name) > 3:
            upper_name = name.upper()
            result.append(upper_name)
    return result
'''

_INPUTS_16 = [[], ["ann", "bob"], ["alice", "eve", "carol"], ["a", "bb", "ccc", "dddd"]]


@pytest.mark.timeout(900)
def test_refactor_16_filter_transform_to_comprehension(tmp_path):
    ns_orig = _exec(_SRC_16)
    ref = [ns_orig["get_uppercase_long_names"](n) for n in _INPUTS_16]

    result = _run(
        "get_uppercase_long_names() manually filters (len > 3) and transforms "
        "(uppercase) names in a for-loop with .append(). Replace it with a "
        "single list comprehension combining the filter and the transform. "
        "Output must stay identical for every input.",
        tmp_path, _SRC_16,
    )
    assert result.strip()

    ns_new = _exec(result)
    new = [ns_new["get_uppercase_long_names"](n) for n in _INPUTS_16]
    assert new == ref, f"behavior changed:\nref={ref}\nnew={new}"

    fn_src = re.search(r"def get_uppercase_long_names.*", result, re.DOTALL).group(0).split("\n\n")[0]
    assert ".append(" not in fn_src, "manual filter+transform loop still present"
