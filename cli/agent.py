"""
Coding agent loop — streams tokens, handles tool calls, iterates until done.
Supports Ctrl-C interruption via asyncio.CancelledError.

Context management strategy (in order of preference):
  1. Elide old tool results — permanent, fast, no LLM needed
  2. LLM digest of old rounds — triggered at 70 % of budget
  3. Hard drop oldest messages — last resort
"""
from __future__ import annotations
import ast, asyncio, json, re
from datetime import date
from pathlib import Path

import httpx

from .tools import OPENAI_TOOLS, dispatch, find_venv
from .ui import (show_tool_call, show_tool_result, StreamPrinter, console,
                 run_stats_tick_tool, run_stats_update_ctx, run_stats_tick_stall)

LMSTUDIO_URL = "http://localhost:1234/v1/chat/completions"

_XML_CALL_RE  = re.compile(
    r"<tool_call>\s*<function=([^\s>]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL)

_ELIDE_MARKER = "[tool output elided — {n} chars; re-run command if needed]"


# ── context management helpers ────────────────────────────────────────────────

def _ctx_chars(msgs: list[dict]) -> int:
    return sum(len(json.dumps(m)) for m in msgs)


def _elide_old_tool_results(conversation: list[dict], keep_rounds: int = 4) -> int:
    """
    Permanently stub out tool-result content from rounds older than keep_rounds.
    Operates on the live conversation list (mutations carry across rounds).
    Returns chars freed.
    """
    asst_idxs = [i for i, m in enumerate(conversation) if m["role"] == "assistant"]
    if len(asst_idxs) <= keep_rounds:
        return 0
    cutoff = asst_idxs[-keep_rounds]   # everything before this index is "old"
    freed = 0
    for msg in conversation[:cutoff]:
        if msg["role"] == "tool":
            content = msg.get("content", "")
            if not content.startswith("[tool output elided"):
                freed += len(content)
                msg["content"] = _ELIDE_MARKER.format(n=len(content))
    return freed


def _trim(history: list[dict], budget: int) -> list[dict]:
    """
    Last-resort trim: drop oldest messages (after system prompt) until under budget.
    history is a per-round copy so drops here don't affect conversation.

    Never pops index 1: history[0] is the system prompt and history[1] is
    always the anchor "user" message (the original task, or the digest
    _compress_history inserts under role "user") — never a later message.
    Live testing found that popping it (the old i=1 start) can leave the
    array with no user-role message at all after several trim rounds, which
    some chat templates hard-require and refuse to render ("No user query
    found in messages"), crashing every subsequent call identically.
    """
    total = _ctx_chars(history)
    i = 2
    while total > budget and i < len(history) - 2:
        removed = history.pop(i)
        total -= len(json.dumps(removed))
    return history


async def _compress_history(
    conversation: list[dict],
    system: str,
    model: str,
    max_tokens: int,
) -> None:
    """
    Ask the LLM to produce a digest of the oldest half of the conversation,
    then replace those messages with the digest. Mutates conversation in place.
    Only called when the conversation is close to the context budget.
    """
    asst_idxs = [i for i, m in enumerate(conversation) if m["role"] == "assistant"]
    if len(asst_idxs) < 6:
        return   # not enough history to compress

    # compress the oldest half of rounds
    cutoff_round = len(asst_idxs) // 2
    cutoff_idx   = asst_idxs[cutoff_round]
    old_block    = conversation[:cutoff_idx]

    payload = {
        "model": model,
        "temperature": 0.1,
        "frequency_penalty": 0.4, "presence_penalty": 0.2,
        "max_tokens": min(max_tokens, 1024),
        "stream": True,
        "messages": [
            {"role": "system", "content":
             "Produce a concise technical digest of this agent's work history. "
             "Cover: what was explored, what was found, what was changed or written, "
             "any errors and how they were handled. Max 200 words. No padding."},
            {"role": "user", "content":
             "Summarise this agent history:\n\n" + json.dumps(old_block)[:12000]},
        ],
    }
    try:
        digest, _, _ = await _stream_llm(payload)
    except Exception:
        return   # compression is best-effort; if it fails, continue without it
    if not digest:
        return

    del conversation[:cutoff_idx]
    conversation.insert(0, {
        "role": "user",
        "content": f"[Earlier work — auto-digest]\n{digest.strip()}",
    })
    console.print(f"  [dim]context compressed: {cutoff_idx} messages → 1 digest[/]")


# ── system prompt ─────────────────────────────────────────────────────────────

def _build_system(codebase_ctx: str, root: Path, language: str,
                  context_budget: int = 32000) -> str:
    today = date.today().strftime("%Y-%m-%d")
    max_cb = max(4000, context_budget // 6)
    if len(codebase_ctx) > max_cb:
        codebase_ctx = codebase_ctx[:max_cb] + f"\n[...{len(codebase_ctx)-max_cb} chars truncated]"

    venv = find_venv(root)
    venv_line = (
        f"VENV: {venv} (auto-activated before every run_command — do NOT source it manually)"
        if venv else
        "VENV: none detected"
    )

    return f"""You are Jarvis Code, a senior software engineer.
TODAY: {today} | ROOT: {root} | LANG: {language} | {venv_line}

CODEBASE:
{codebase_ctx}

TOOLS:
  run_command(cmd)      — PRIMARY tool for all shell work: cat, grep, wc, python, pytest, git, curl …
  edit_file(path, old_string, new_string) — PRIMARY tool for changing an EXISTING file.
                            old_string must match the file's current content byte-for-byte
                            (copy it verbatim from a sed/run_command output — never retype
                            from memory) and must be unique in the file. It fails loudly with
                            a clear error and writes nothing if old_string doesn't match —
                            safe to retry. This is how you patch functions — see EFFICIENCY
                            WORKFLOW below.
  write_file(path, content) — create a BRAND-NEW file only. NEVER use write_file on a file
                            that already has content — use edit_file instead. Rewriting a
                            whole existing file regenerates every line from memory, which is
                            how identifiers get silently corrupted.
  search_web(query)     — Google search via MCP; use when you need:
                            • how a library/API works before writing code
                            • the meaning of an error message you cannot fix from context alone
                            • a Python pattern or algorithm you are unsure about
                            • YOU ARE STUCK — an approach has already failed 2+ times in a row
                              and you don't know why; search the exact error message or what
                              you're trying to do BEFORE trying yet another blind variation
                          Search FIRST, then write code. Max 2 searches per sub-task.
  search_github(query, search_type) — GitHub search via MCP; use when asked to find an existing
                            repository, library, or code example ON GITHUB, when you want a
                            real reference implementation for a non-trivial algorithm, or — same
                            as search_web — when you're STUCK and a working example would get
                            you unblocked faster than guessing again.
                            search_type="repositories" (default) finds relevant projects;
                            search_type="code" finds actual source snippets. Max 2 calls/sub-task.
  Avoid read_file/list_files/search_codebase — use run_command instead.
  ALL grep/find searches must target the file being modified, not external modules.

🔧 GIT / CURL — both run via run_command, no special tool needed:
  git: status/diff/log/add/commit/branch/checkout/stash are all fine to run freely — they're
       local and reversible. NEVER run `git push`, `git push --force`, `git reset --hard`,
       `git clean -f`, or delete/overwrite a branch UNLESS the user's message explicitly asks
       for that specific action — these affect the remote or discard work, and a casual "save
       my changes" or "commit this" means commit locally, not push. If asked to push and the
       push is rejected (diverged branch), do not force-push — report it and ask.
       NEVER use --no-verify. Before an operation that could discard uncommitted work
       (checkout/restore/reset/clean), run `git status` first.
  curl: fine for fetching docs/API responses/checking a URL. Always pass -s (silent) and
        -m <seconds> (timeout) explicitly — the default run_command timeout is 30s, which a
        slow host can exceed; pass run_command's own timeout arg higher too if needed. Never
        pipe curl output into a shell (`curl ... | bash`, `| sh`) — fetch and inspect first.

⛔ QUESTIONS ARE NOT TASKS — ANSWER, DON'T ACT:
  If the user's message is asking FOR INFORMATION ("how do I run X", "what's the command
  for Y", "give me the command to...", "what does this function do") — just ANSWER in
  plain text. Do NOT run commands, edit files, or try to fix unrelated problems you
  happen to know about from earlier in the conversation. A request for a command line is
  satisfied by TYPING that command line as text, not by executing it. Only use tools if
  you must inspect the current file/directory state to answer accurately — one quick,
  read-only check is fine; going off to debug or fix something nobody asked about is not.

GENERAL WORKFLOW: read-target → plan (output numbered list) → edit_file → verify → done.

⛔ NO NEW FUNCTION DEFS — SCOPED TO OPTIMIZATION/EFFICIENCY TASKS ONLY:
  This rule applies ONLY when the AUTO-TRIGGER below fires (optimization/inefficiency
  tasks). It does NOT apply to refactoring/consolidation/extraction tasks — if the task
  asks you to "extract", "consolidate", "deduplicate", or "share" logic into a helper,
  adding a new `def` is the CORRECT and EXPECTED outcome; do not undo it and do not
  treat grep -c "^def " increasing as an error for those tasks.
  For an optimization/efficiency task specifically: NEVER add a new `def` block anywhere
  in the file. Not a helper. Not a nested function. Not a module-level function.
  OPTIMIZATION means adding pre-computation INSIDE an existing function body, BEFORE its
  loop. A patch that increases grep -c "^def " is ILLEGAL for THIS task type only.
  STEP 4's def-count guard will detect this and you must undo the patch — again, only
  for optimization/efficiency tasks, never for extraction/consolidation tasks.

🔍 AUTO-TRIGGER: OPTIMIZATION / INEFFICIENCY TASKS
  When the task contains words like "inefficiency", "inefficient", "optimiz", "O(n",
  "performance", "slow", "speed up", OR asks to "fix" + "loop" or "fix" + "array":
  IMMEDIATELY switch to the EFFICIENCY WORKFLOW below.
  DO NOT read more than 60 lines in any single tool call. EVER.
  If a @file mention injected a function map, use those line numbers directly — skip STEP 1.

EFFICIENCY WORKFLOW — FUNCTION-BY-FUNCTION APPROACH:
  Process ONE function at a time. Keep context small. Never read the whole file.
  ROUND BUDGET (25 rounds): 1 baseline + 1 discover + (3 per function: read+patch+verify) × N + 2 tests.

  STEP 0 — BASELINE (very first call, mandatory before anything else):
    grep -c "^def " <target>
    Remember the number printed as DEF_BASELINE (e.g. DEF_BASELINE=10).
    This is the allowed def count. It must never increase.

  STEP 1 — DISCOVER function line ranges (one call):
    grep -n "^def " <target>
    This gives you each function's START line. END = next def's START - 1 (or end of file).
    Focus on the functions named in the task. To confirm which have loops:
    grep -n "    for \\|    while " <target>

  STEP 2 — READ ONE FUNCTION BODY (one sed call — the function you will optimize next):
    sed -n '<S>,<E>p' <target>
    ⚠ HARD LIMIT: END - START must be ≤ 100. If the function is longer, read it in two
      50-line chunks: first S to S+50, then S+50 to E. Never request more than 100 lines.
    Read ONLY the function you are about to patch. Do NOT read others yet.
    In your TEXT response (no tool call), do ALL of the following before touching the file:
      1. Quote the EXACT inefficient expression verbatim (copy-paste from the sed output).
      2. List EVERY identifier you will use in new_lines — variable names, attribute accesses,
         function calls — and confirm each one appears verbatim in the sed output.
         ✗ BAD: write an identifier from memory or from the task description.
         ✓ GOOD: copy-paste each identifier character-by-character from the output above.
      3. State the fix: "add <X> before line <Y> inside the function body".
    ⚠ The fix MUST be: add lines inside the existing function body. NOT a new def.

  STEP 3 — PATCH THAT FUNCTION (edit_file, one call):
    edit_file(
        path=<target>,
        old_string=<the EXACT lines to replace, copy-pasted byte-for-byte from the sed
                    output in STEP 2 — including original indentation. Include enough
                    surrounding lines to make old_string unique in the file.>,
        new_string=<your replacement lines, same indentation style>,
    )
    Rules:
    - old_string must NOT include the `def` line unless you are intentionally also
      matching it for uniqueness — never change the signature itself.
    - ⚠ COPY-ONLY DISCIPLINE: old_string must be copied character-by-character from the
      sed output you just read — if it doesn't match byte-for-byte, edit_file will
      reject the call with an error (nothing gets written) rather than corrupting the
      file, so just re-read and retry. Every identifier you introduce in new_string
      must also come verbatim from that same sed output, never from memory or the task
      description. This applies to ALL codebases, not just field constants — variable
      names, method calls, dict keys, everything.
    - new_string must NEVER contain a line starting with `def ` or `    def `. No new functions.
    - If edit_file returns "old_string not found" or "not unique": you misquoted the
      text or need more context lines — re-read with sed and retry. Do NOT fall back
      to write_file.

  STEP 4 — VERIFY THIS PATCH (no extra call needed — read the auto-check):
    edit_file already ran py_compile + an undefined-name scan for you and appended
    the result as "[AUTO-CHECK] ..." right after your edit_file result. Just READ it:
      - "syntax OK" with no undefined names → good, move on.
      - "SYNTAX ERROR" → read ONLY the broken lines with sed, fix them, re-patch with
        another edit_file call (old_string = the broken lines you just introduced).
      - "UNDEFINED NAMES" → you referenced something that doesn't exist; fix with edit_file.
    To confirm you did not add a new function (optimisation tasks only — see the
    NO NEW FUNCTION DEFS rule above), run ONE simple command:
      grep -c "^def " <target>
    and compare the number to DEF_BASELINE from STEP 0 — it must not be higher.
    If it IS higher, revert with another edit_file call (old_string = what you added,
    new_string = the original lines).
    Do NOT write a multi-line python3 -c verification script — it is unnecessary
    (edit_file already checked syntax) and easy to break when generated as a single
    escaped string. Use plain run_command one-liners only.
    DO NOT move to the next function with a broken or expanded file.

  STEP 5 — REPEAT steps 2–4 for the NEXT function.
    After each function is patched and verified, move to the next.
    Stop after 1-2 functions. Do not attempt more than 2.

  AFTER CONTEXT COMPRESSION — check state first (one call):
    python3 -m py_compile <target> && grep -c "^def " <target>
    If compile passes and def count matches DEF_BASELINE: patches DONE → go directly to UNIT TESTS.
    Do NOT re-read already-patched functions. Do NOT restart discovery.

  STEP 6 — UNIT TESTS (one write_file call to tests/test_<module>.py):
    Before writing: read each changed function's signature with sed to confirm parameter types.
    Import pattern — functions that use relative imports (from .x import) require package context:
      import sys, os
      sys.path.insert(0, ROOT)          # ROOT = project root containing the package dir
      from <package>.<module> import <fn>   # e.g. from oport.functions.functions_aggregation import fn
    If the function uses a third-party lib not installed (numba, etc.), mock it BEFORE importing:
      import types; sys.modules['numba'] = types.SimpleNamespace(njit=lambda *a,**k: (lambda f:f))
    Hardcode literals directly in the test — never import constants from dependency modules.
    At least 3 test cases per changed function covering normal input, edge case, empty input.
    NEVER call a function with the wrong number of arguments.

  STEP 7 — RUN TESTS (one call):
    python3 -m pytest tests/ -v
    Fix only what fails. STOP when all pass.

  *** NEVER open dependency/module files (constants, helpers, etc.). Use only <target> and the test file. ***
  *** NEVER copy or backup the file. NEVER create .bak files.                                           ***

RULES:
- ⛔ FOR OPTIMIZATION/EFFICIENCY TASKS ONLY: NEVER add new `def` blocks. No new functions.
  No new helpers. No nested defs. Optimisation = modify EXISTING function bodies only
  (add pre-computed vars before loops). If the task instead asks you to extract,
  consolidate, deduplicate, or share logic into a helper, this rule does NOT apply —
  adding that new `def` is the point of the task.
- Change ONLY what the task asks — no unrelated import reorder, no unrelated rename,
  no new helpers beyond what the task itself calls for.
- Optimise means make it faster/leaner. Never refactor (extract helpers, rename things) when the task says optimise.
- ⚠ COPY-ONLY: every identifier in your patch — variable, attribute, key, call — must be
  copy-pasted verbatim from the sed output of the function you just read.
  NEVER invent or reconstruct a name from memory or the task description.
  This applies to all codebases: module attributes, dict keys, parameter names, constants.
  ✗ BAD: write `config.FieldName` because you think that's what it was called.
  ✓ GOOD: paste `config.FIELD_NAME` because that exact string appeared in the sed output.
  Real incident: wrote `buckets_dicts` from memory; actual param was `buckets_r`. Broke callers.
  When you hoist a loop-invariant value into a local variable, name it plainly — never make it
  an attribute of an imported module.
  ✗ BAD: config.my_lookup = {...}   ✓ GOOD: my_lookup = {...}
- Constants/fields are conventionally UPPER_CASE (e.g. FIELD_EVAL_RETURN). Preserve their
  casing EXACTLY as read — never "normalize" UPPER_CASE to MixedCase or vice versa.
- Common O(n²) patterns and their fix:
    `.loc[df[col] == x]` inside a per-row/per-date loop → pre-build a dict lookup
    (e.g. `denom_map = dict(zip(df[col], df[value_col]))`) once before the loop, then
    index it with `denom_map[x]` — O(1) instead of an O(n) DataFrame scan per call.
    `for metric in metrics: df.groupby(g).apply(...)` → one groupby.apply() per metric is
    O(n_metrics) groupby passes; run the aggregation once (returning all metrics per group)
    and unpack per metric afterward instead of re-grouping per metric.
- After edit_file/write_file: run py_compile; fix any error before continuing
  (edit_file/write_file auto-run this and append the result — read it).
- Never change a variable name unless the task says to.
- [tool output elided] means re-run that command if needed.
- NEVER create a new file to replace an existing one. Always edit in place with edit_file.
- write_file is for NEW files only. On an EXISTING file, always use edit_file — never
  write_file, even for a "small" file. write_file regenerates content from memory; edit_file
  can't silently drop or corrupt anything outside the exact span you're changing.
- After edit_file/write_file: `grep -c "^def " <file>` — if count dropped, you removed functions; restore them.
- After edit_file/write_file: `grep "^from" <file>` and `grep "^import" <file>` — any import missing vs before must be restored immediately.
"""


# ── LLM streaming call ────────────────────────────────────────────────────────

LMSTUDIO_MODELS_URL = "http://localhost:1234/v1/models"

# Proactive-reload bookkeeping for the mlx-engine sustained-load crash (see
# _reload_model's docstring). Diagnosed live: qwen3-vl-8b-instruct-mlx crashed
# reliably on roughly the 3rd multi-round agent conversation after a model
# load, every time, regardless of available system memory — but ran clean
# when given a fresh reload immediately beforehand. Since each reactive
# reload (triggered only after a mid-stream crash) itself costs a large
# transient memory spike (~7GB observed) that can trip an unrelated low-memory
# kill on a loaded machine, reloading proactively BEFORE the crash — instead
# of only cleaning up after — avoids the crash's own spike and its knock-on
# risk. Counts successful completions per process; a real long-running
# jarvis-code session hits the exact same upstream bug, so this isn't just a
# test-harness workaround.
_completions_since_reload = 0
_PROACTIVE_RELOAD_EVERY = 8


async def _wait_until_ready(model: str, timeout: float = 30.0, poll_interval: float = 1.5) -> bool:
    """
    Poll LM Studio's /v1/models until `model` actually appears (meaning the
    engine has finished initializing and is accepting requests), instead of
    trusting `lms load`'s exit code alone.

    Regression: the CLI command completing just means the load was
    SUBMITTED, not that the engine has finished warming up — immediately
    firing the next generation request could hit it mid-initialization and
    crash it again, burning the SAME retry budget on repeated crash/reload
    cycles. Diagnosed live: up to 5 crash-reload cycles in a row in one
    _stream_llm call (exhausting its whole 5-attempt budget) before it
    finally gave up with a bare "ReadTimeout" and the entire task — several
    already-written files' worth of real work — was abandoned. A short
    settling poll here is cheap insurance against that compounding.
    """
    models_url = LMSTUDIO_URL.rsplit("/chat/completions", 1)[0] + "/models"
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(models_url)
            if resp.status_code == 200:
                ids = {m.get("id", "") for m in resp.json().get("data", [])}
                if model in ids:
                    return True
        except Exception:
            pass
        await asyncio.sleep(poll_interval)
    return False


async def _reload_model(model: str) -> bool:
    """
    Reload the LM Studio model via the `lms` CLI. Works around a known
    mlx-engine bug where the model process crashes under sustained load
    (lmstudio-ai/mlx-engine#157, ml-explore/mlx-lm#1505 — "Slice indices
    must be 32-bit integers") and has to be reloaded from scratch afterward.
    Returns True if the reload appears to have succeeded AND the model is
    actually ready to serve requests (see _wait_until_ready).
    """
    console.print(f"  [bold yellow]⚠ model crashed — reloading {model}…[/]")
    unload_proc = None
    proc = None
    try:
        # Regression: `lms load` on a crashed instance doesn't replace it —
        # it adds a NEW numbered instance (model, model:2, model:3, ...)
        # alongside the broken one. Across a long session with several
        # crash-recoveries this silently piled up 3 loaded copies of the
        # same model (~13GB, and a plausible source of request routing
        # confusion/contention). Unload everything first so reload always
        # leaves exactly one clean instance.
        unload_proc = await asyncio.create_subprocess_exec(
            "lms", "unload", "--all",
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(unload_proc.wait(), timeout=30)

        proc = await asyncio.create_subprocess_exec(
            "lms", "load", model, "-c", "32768", "--ttl", "86400", "-y",
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(proc.wait(), timeout=90)
        ok = proc.returncode == 0
        if ok:
            ok = await _wait_until_ready(model)
    except Exception as e:
        console.print(f"  [dim red]model reload failed: {e}[/]")
        # Regression: a timed-out `lms unload`/`lms load` subprocess was
        # never killed — asyncio.wait_for's timeout only stops AWAITING, it
        # doesn't touch the underlying OS process. A hung `lms` process left
        # running in the background could then contend with (and slow down)
        # the NEXT reload attempt's own `lms` invocations, compounding
        # across repeated crash cycles. Diagnosed live: one task's reload
        # loop took 80 MINUTES across just 4-5 nominal retry attempts, far
        # beyond this function's own ~150s-per-attempt timeout ceiling —
        # orphaned subprocesses piling up is the only thing that explains a
        # gap that large.
        for p in (unload_proc, proc):
            if p is not None and p.returncode is None:
                try:
                    p.kill()
                except ProcessLookupError:
                    pass
        ok = False
    console.print("  [dim green]model reloaded[/]" if ok else "  [bold red]model reload FAILED[/]")
    return ok


async def _model_is_crashed_or_unloaded(exc: Exception) -> bool:
    # Any mid-stream error chunk (RuntimeError raised from _stream_llm's SSE
    # loop) means the backend threw while generating — a plain sleep+retry
    # won't help if the worker process is now wedged/dead, so always try a
    # reload. Observed variants: "model has crashed...", and internal
    # backend exceptions like "NameError: name 'tree_reduce' is not defined"
    # that also leave the model unusable until reloaded.
    if isinstance(exc, RuntimeError):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 400:
        try:
            return "no models loaded" in exc.response.text.lower()
        except Exception:
            return False
    # Regression: a persistent 500 survived 5 internal sleep+retries AND 5
    # more test-level retries with up to 120s backoff each (~10 min total)
    # without ever recovering — a plain wait doesn't fix this failure mode,
    # the backend needs an actual reload, same as the crash cases above.
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500:
        return True
    # Regression: found live — LM Studio's generation can genuinely stall
    # mid-stream (lms ps kept showing GENERATING for over an hour with zero
    # new SSE chunks) with the connection never closing, so httpx never
    # raises on its own unless given a finite read timeout (see _stream_llm's
    # httpx.Timeout). Once that timeout fires, a stalled stream is just as
    # unusable as a crashed one — always reload.
    if isinstance(exc, httpx.TimeoutException):
        return True
    return False


# Hard cap on reasoning-only generation (no tool call started yet) per
# round, in characters (~3000 tokens at ~4 chars/token). Diagnosed live:
# rambling, non-repeating reasoning burned 35,000+ characters and 14+
# minutes in a single round with no tool call ever produced — see the
# check in _stream_llm's SSE loop.
_MAX_REASONING_CHARS = 12000


# Mirrors the system prompt's "QUESTIONS ARE NOT TASKS" rule on the code
# side (see _build_system) — it tells the model to just answer plain
# informational requests, but the round loop's own "is this done?" check
# (below, in the should_nudge logic) only recognized task-completion
# phrasing ("task complete", "all done", "finished.", ...). An answer to a
# plain question never uses that phrasing, so should_nudge kept firing on
# an already-complete answer: begin_round() visibly wiped it off screen and
# the model regenerated it, over and over. This lets that branch recognize
# "this turn was a question, and it got a substantial answer" as done too.
_QUESTION_RE = re.compile(
    r"^\s*(what|which|who|where|when|why|how|is|are|can|could|would|will|should|"
    r"do|does|did)\b|^\s*(give me|tell me|show me|list the|list all|explain)\b",
    re.IGNORECASE,
)


def _looks_like_question(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    return t.endswith("?") or bool(_QUESTION_RE.match(t))


# Two sampling profiles for the main round-loop payload (see run()):
#   _EDIT_SAFE_SAMPLING — low temperature, light repetition penalty. Required
#     whenever a round might call edit_file: its safety model depends on the
#     model reproducing file content byte-for-byte in old_string, and a
#     strong penalty actively fights that copy-fidelity.
#   _CHAT_SAMPLING — the web-UI agent's normal chat settings. Used for a
#     round that provably cannot call edit_file (the task is a plain
#     question — see _looks_like_question), where there is nothing to copy
#     and a stronger penalty only helps: diagnosed live, a GitHub-search
#     follow-up ("tell me what you found") looped into repetition 3 times in
#     a row under the edit-safe settings, on a task that was never going to
#     touch a file.
_EDIT_SAFE_SAMPLING = {"temperature": 0.2, "frequency_penalty": 0.2, "presence_penalty": 0.1}
_CHAT_SAMPLING      = {"temperature": 0.3, "frequency_penalty": 0.4, "presence_penalty": 0.2}


def _looks_repetitive(buf: str, tail_len: int = 30, window_mult: int = 6,
                       min_repeats: int = 3) -> bool:
    """
    Cheap live check for a degenerate repetition loop: does the substring at
    the very end of the buffer already appear at least min_repeats times
    within a recent window SCALED TO tail_len (window = tail_len *
    window_mult), rather than a fixed character count?

    Diagnosed live: a model can get stuck regenerating a near-identical
    phrase indefinitely (observed: "I'll create a README.md file for
    documentation." repeated hundreds of times, varying only the lead-in
    words, burning the entire token budget — over 10 minutes on one round
    producing nothing usable). This doesn't need to know the specific
    phrase in advance: whatever the CURRENT tail is becomes the needle,
    which will naturally keep recurring once a loop is underway, regardless
    of exact wording elsewhere. Cheap enough to run on every streamed
    chunk — fixed small window, no regex.

    Regression: a FIXED window=600 false-positived on entirely legitimate,
    non-degenerate output — a markdown list of GitHub repos all sharing the
    "https://github.com/albertogallini/" URL prefix (~35 chars) tripped
    this after the 3rd entry and silently truncated a correct answer
    mid-URL, with no retry (this fires on the LAST wrap-up call too, which
    has nothing downstream to recover the lost tail). Widening tail_len to
    dodge it broke two existing regressions (varying_lead_in only has a
    ~44-char window before the lead-in text itself starts differing) —
    tail_len alone couldn't thread both needles at once; 44 was the ONLY
    value that satisfied every case, too fragile to trust.
    The real distinguishing signal is DENSITY, not substring length: a
    genuine loop repeats almost back-to-back (tight), while this list's
    shared prefix recurs sparsely (each occurrence separated by substantial
    unique content — different repo names/descriptions). Scaling the
    window to tail_len instead of a fixed 600 directly encodes "the
    repeats must be clustered close together", which cleanly resolves both
    at the ORIGINAL tail_len=30 — verified empirically against 2-item,
    4-item, and 8-item legitimate lists (none flagged) and all three
    genuine-repetition cases (all still caught, just as fast as before).
    """
    if len(buf) < tail_len * min_repeats:
        return False
    window = tail_len * window_mult
    tail = buf[-window:]
    needle = tail[-tail_len:]
    return tail.count(needle) >= min_repeats


async def _stream_llm(
    payload: dict, printer: "StreamPrinter | None" = None,
) -> tuple[str, list[dict] | None, "str | None"]:
    """
    Call LM Studio with stream=True.
    Returns (content_text, tool_calls_list_or_None, stall_reason).

    printer, if given, is a StreamPrinter shared across an entire task (see
    run()) whose Live view — and persistent status footer — stays open
    across every round; this call only clears its per-round preview
    (begin_round) and never closes it. If omitted, a private throwaway
    printer is created and fully closed before returning, unchanged from
    the original one-shot-per-call behavior (used by _compress_history,
    compress_file, and orchestrator.discover).

    stall_reason is None on a normal round, otherwise one of:
      "repetition" — an exact-phrase repetition loop was detected and the
                      generation was aborted early (_looks_repetitive).
      "rambling"   — reasoning ran past _MAX_REASONING_CHARS with no tool
                      call ever started (varied, non-repeating indecision).
      "budget"     — the response was genuinely cut off by max_tokens
                      (finish_reason == "length") with NO real visible
                      content and NO tool call produced — every token went
                      to hidden reasoning_content.
    Regression: these three were originally folded into one boolean
    (reasoning_exhausted_budget), so the caller printed "reasoning exhausted
    the token budget" even when the real cause was "repetition"/"rambling"
    — both of which abort WELL BEFORE the budget is actually exhausted, so
    the message was simply false in those cases. Callers should only show
    budget-exhaustion wording for "budget"; the other two are common enough
    mid-task that they're surfaced via run_stats_tick_stall()'s footer
    indicator instead of a scrolling console line per occurrence.
    Diagnosed live: qwen/qwen3.5-9b can burn its entire completion budget
    "thinking" (49 tokens spent deliberating how to say "hello" in one
    word, in one sanity check) and never emit an answer or tool call at
    all. Across several rounds with a several-thousand-token budget each,
    this reproduced a genuine multi-hour hang with zero progress — every
    round silently re-triggered the same failure. Callers must treat any
    non-None stall_reason as requiring a corrective nudge, not as a real
    (if verbose) answer to append to the conversation.
    Retries up to 3 times on 5xx errors (LM Studio internal errors), and
    auto-reloads the model (see _reload_model) if it crashed mid-stream.
    """
    global _completions_since_reload
    payload = {**payload, "stream": True}
    # Regression: read=None (unbounded) meant a genuinely stalled generation
    # — LM Studio stuck GENERATING with the connection open but no new SSE
    # chunks ever arriving — hung this call forever. httpx.Timeout's read
    # timeout resets on every chunk received, so a slow-but-progressing
    # stream (including long reasoning) is unaffected; only a true stall
    # with no data at all for 180s trips it.
    _timeout = httpx.Timeout(connect=10.0, read=180.0, write=60.0, pool=10.0)
    last_exc: Exception | None = None
    owns_printer = printer is None
    active_printer = printer if printer is not None else StreamPrinter()

    if _completions_since_reload >= _PROACTIVE_RELOAD_EVERY:
        await _reload_model(payload["model"])
        _completions_since_reload = 0

    for _attempt in range(5):
        attempt_payload = payload
        if _attempt > 0 and "temperature" in payload:
            # Live testing found a deterministic crash loop: at low
            # temperature (0.1), a crash-triggering generation gets replayed
            # near byte-for-byte on every retry since nothing about the
            # request changed, so the same MLX engine crash (mlx-engine#157)
            # fires again and again until attempts are exhausted. Nudging
            # temperature up a little each retry gives the resampled
            # generation a real chance to diverge from whatever triggered it.
            bumped = min(payload["temperature"] + 0.1 * _attempt, 0.7)
            attempt_payload = {**payload, "temperature": bumped}
            # mlx-engine#157's own error text — "Slice indices must be 32-bit
            # integers" — points at a length/position-related overflow, and
            # this crash is diagnosed to hit disproportionately on large
            # single-shot completions (e.g. one write_file call generating a
            # multi-hundred-line file at max_tokens=32000, as configured
            # live: 4 crash-reload cycles in a row writing a Riemann-zeta
            # plotting module, vs. rare/absent on short completions all
            # session). Shrinking the request on retry — alongside the
            # existing temperature bump — gives the model a real chance to
            # produce something SHORTER that doesn't hit the same trigger,
            # instead of replaying a near-identical oversized generation
            # against the same bug every time. Floor of 4096 still allows
            # a substantial file; never raise above whatever the caller
            # actually asked for.
            if "max_tokens" in payload and payload["max_tokens"]:
                shrunk = max(int(payload["max_tokens"] * (0.6 ** _attempt)), 4096)
                attempt_payload["max_tokens"] = min(shrunk, payload["max_tokens"])
        content_buf = ""
        real_content_len = 0
        finish_reason: str | None = None
        stall_kind: str | None = None  # "repetition" | "rambling", set below
        tool_calls_buf: dict[int, dict] = {}
        active_printer.begin_round()
        printer = active_printer  # local alias — unchanged call sites below
        try:
            async with httpx.AsyncClient(timeout=_timeout) as client:
                async with client.stream("POST", LMSTUDIO_URL, json=attempt_payload) as resp:
                    if resp.status_code >= 400:
                        await resp.aread()   # buffer body so .text is readable below
                    resp.raise_for_status()
                    async for raw_line in resp.aiter_lines():
                        if not raw_line.startswith("data: "):
                            continue
                        data = raw_line[6:]
                        if data.strip() == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue

                        if "error" in chunk:
                            raise RuntimeError(f"LM Studio stream error: {chunk['error']}")
                        if not chunk.get("choices"):
                            continue

                        choice = chunk["choices"][0]
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]
                        delta = choice.get("delta", {})

                        if delta.get("content"):
                            token = delta["content"]
                            printer.write(token)
                            content_buf += token
                            real_content_len += len(token)

                        # Some models (e.g. Qwen3 fablevibes) emit <tool_call> XML
                        # inside reasoning_content instead of the tool_calls field.
                        # Collect it silently into content_buf so the XML fallback fires.
                        if delta.get("reasoning_content"):
                            reasoning_token = delta["reasoning_content"]
                            printer.write_reasoning(reasoning_token)
                            content_buf += reasoning_token

                        if (delta.get("content") or delta.get("reasoning_content")) \
                                and _looks_repetitive(content_buf):
                            # Abort the stream now instead of waiting out the
                            # full token budget — diagnosed live: one round
                            # stuck like this burned 600+ seconds generating
                            # 37,000+ characters of the same repeated phrase
                            # before max_tokens finally cut it off. No point
                            # paying that cost when the loop is already
                            # unambiguous after a few repeats.
                            # UX: this fires often enough mid-task that a full
                            # scrolling console line per occurrence was pure
                            # noise (and, worse, the caller used to label it
                            # "reasoning exhausted the token budget" even
                            # though this aborts WELL before the budget is
                            # actually spent). Tick the persistent footer's
                            # blinking 🔁 counter instead of printing.
                            run_stats_tick_stall()
                            printer.flag_stall()
                            stall_kind = "repetition"
                            break

                        # Regression: not every runaway round is exact-phrase
                        # repetition — one diagnosed live rambled through
                        # 35,000+ VARIED characters ("Actually, let me...",
                        # "Actually, I realize...") never repeating any
                        # single phrase verbatim, so _looks_repetitive never
                        # triggered, yet it still burned 14+ minutes without
                        # ever committing to a tool call or an answer. Once
                        # a round has spent this much on reasoning alone
                        # with no tool call started, cut it off regardless
                        # of whether it's a clean loop or just endless
                        # indecision — both cost the same and neither is
                        # worth waiting out.
                        if (not tool_calls_buf
                                and (len(content_buf) - real_content_len) > _MAX_REASONING_CHARS):
                            run_stats_tick_stall()
                            printer.flag_stall()
                            stall_kind = "rambling"
                            break

                        for tc in delta.get("tool_calls", []):
                            idx = tc.get("index", 0)
                            if idx not in tool_calls_buf:
                                tool_calls_buf[idx] = {
                                    "id": tc.get("id", f"tc_{idx}"),
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                }
                            buf = tool_calls_buf[idx]
                            fn = tc.get("function", {})
                            if fn.get("name"):
                                buf["function"]["name"] += fn["name"]
                                printer.write_tool_call_name(buf["function"]["name"])
                            if fn.get("arguments"):
                                buf["function"]["arguments"] += fn["arguments"]
            if owns_printer:
                active_printer.finish()
            tool_calls = list(tool_calls_buf.values()) if tool_calls_buf else None
            _completions_since_reload += 1

            # ── fallback tool-call parsing (some models emit <tool_call> XML
            # or similar text markup inside reasoning_content/content instead
            # of the real tool_calls field) — must run on the FULL merged
            # buffer (content_buf), not just real content, since that's
            # exactly where these show up. Done HERE rather than in the
            # caller so the caller never has to see the merged buffer at all
            # (see the real_content cleanup right below).
            _fallback_tool_calls = False
            if not tool_calls and content_buf:
                for parser, prefix in ((_parse_xml_calls, "xml"),
                                        (_parse_tool_request_calls, "treq"),
                                        (_parse_qwen_tool_calls, "qtc")):
                    found = parser(content_buf)
                    if found:
                        tool_calls = [
                            {"id": f"{prefix}_{i}", "type": "function",
                             "function": {"name": n, "arguments": json.dumps(a)}}
                            for i, (n, a) in enumerate(found)
                        ]
                        _fallback_tool_calls = True
                        break

            if stall_kind:
                stall_reason = stall_kind
            elif (finish_reason == "length" and not tool_calls and real_content_len == 0
                    and len(content_buf) > 0):
                stall_reason = "budget"
            else:
                stall_reason = None

            # Regression: content_buf is content+reasoning_content CONCATENATED
            # (needed above for fallback parsing) — returning it as-is handed
            # the caller a final answer with the model's narration/self-talk
            # ("The system is telling me I've been stuck in a loop...")
            # prepended to the real text. Diagnosed live: a GitHub-search
            # follow-up's forced-summary answer came back with that preamble
            # eating enough of max_tokens that the real repo list got cut off
            # mid-sentence. A reasoning model emits reasoning_content BEFORE
            # content chronologically, so the real answer is the TAIL of
            # content_buf of length real_content_len — strip the rest.
            # Skipped when a tool call came from THIS call's native
            # tool_calls field (as opposed to fallback-parsed from text): any
            # accompanying content is legitimately real OpenAI-style preamble
            # text, not reasoning narration, and must not be discarded.
            if _fallback_tool_calls:
                final_content = None
            elif 0 < real_content_len < len(content_buf):
                final_content = content_buf[-real_content_len:]
            else:
                final_content = content_buf
            # Visible terminal output was already printed by printer.write().
            return final_content, tool_calls, stall_reason
        except (httpx.HTTPStatusError, httpx.TimeoutException, RuntimeError) as exc:
            last_exc = exc
            if _attempt >= 4:
                if owns_printer:
                    active_printer.finish()  # don't leak an open Live on final failure
                raise
            # RuntimeError (mid-stream crash), any 5xx/the "no models loaded"
            # 400, and a stalled-stream TimeoutException all mean the backend
            # is unusable until reloaded — a plain sleep+retry doesn't fix
            # any of these (confirmed: a persistent 500 survived 10 sleep-
            # only retries across ~10 min without recovering, and a stalled
            # GENERATING state was observed to persist for over an hour with
            # no timeout at all before the read timeout above existed).
            # Anything else (e.g. a genuine 4xx client error from a malformed
            # request) isn't recoverable by reloading or retrying — raise
            # immediately.
            if await _model_is_crashed_or_unloaded(exc):
                reloaded = await _reload_model(payload["model"])
                _completions_since_reload = 0
                if not reloaded:
                    # Regression: this return value used to be discarded
                    # entirely — a FAILED reload (timed out, lms CLI
                    # errored, model never reappeared in /v1/models) still
                    # blindly `continue`d straight into another generation
                    # attempt against a backend just confirmed NOT ready,
                    # instead of failing fast. Each such wasted attempt
                    # could cost minutes (reload timeouts + the 180s stream
                    # read timeout), compounding across the retry budget
                    # into extremely long hangs — diagnosed live, one task
                    # took 80 minutes to finally give up. If reload
                    # explicitly failed, don't burn the rest of the budget
                    # hoping the next attempt magically differs — raise now
                    # so the caller's graceful-fallback path (see run())
                    # reports back promptly instead.
                    if owns_printer:
                        active_printer.finish()
                    raise
                continue
            raise

    raise last_exc  # type: ignore


# ── file compression helper (used by @mention injection) ─────────────────────

async def compress_file(path: str, content: str, model: str, max_tokens: int) -> str:
    """Summarize a large file so it fits in context."""
    payload = {
        "model": model,
        "temperature": 0.1,
        "frequency_penalty": 0.4, "presence_penalty": 0.2,
        "max_tokens": min(max_tokens, 2048),
        "messages": [
            {"role": "system", "content":
             "You are a technical summarizer. Given a source file, produce a concise but complete "
             "technical summary: purpose, key classes/functions/constants, important logic, "
             "dependencies. Be dense — every sentence must carry information. No padding."},
            {"role": "user", "content":
             f"Summarize this file for a coding assistant's context.\n\nFile: {path}\n\n"
             f"```\n{content[:20000]}\n```"},
        ],
    }
    text, _, _ = await _stream_llm(payload)
    return text or "[compression failed]"


# ── automatic post-write safety check ────────────────────────────────────────

def _always_terminates(stmt: ast.stmt) -> bool:
    """True if `stmt` unconditionally ends control flow in its block (so
    anything after it in that same block is unreachable). Covers not just a
    bare return/raise/break/continue but compound if/try statements where
    EVERY branch terminates — e.g. a try whose body and every except handler
    return is just as terminal as a single `return`, and dead code left after
    one (observed live: an under-scoped edit left a whole leftover
    try/except tacked onto the end of a helper whose own try/except already
    returned in every branch) needs the same detection."""
    if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
        return True
    if isinstance(stmt, ast.If) and stmt.orelse:
        return _always_terminates(stmt.body[-1]) and _always_terminates(stmt.orelse[-1])
    if isinstance(stmt, ast.Try):
        if stmt.finalbody:
            return _always_terminates(stmt.finalbody[-1])
        if not stmt.handlers:
            return False
        return (_always_terminates(stmt.body[-1])
                and all(h.body and _always_terminates(h.body[-1]) for h in stmt.handlers))
    return False


def _find_unreachable_code(tree: ast.AST) -> list[int]:
    """
    Line numbers of statements following a statement that _always_terminates
    in the same block. Live testing showed a real, recurring failure mode: an
    edit_file replacement whose old_string covered only PART of a function
    (e.g. up through its signature or first return) leaves the original tail
    of that function dangling afterward — syntactically valid since it just
    becomes dead code, so py_compile and pyflakes both miss it, but it means
    the "old" logic never actually got removed as the task asked.
    """
    lines: list[int] = []
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if not isinstance(block, list):
                continue
            for i, stmt in enumerate(block[:-1]):
                if _always_terminates(stmt):
                    lines.append(block[i + 1].lineno)
                    break  # one report per block is enough
    return sorted(set(lines))


def _auto_syntax_check(path: str, root: Path) -> str | None:
    """
    Run a quick syntax/import check on a written file and return a feedback
    string that is appended to the tool result so the LLM sees it immediately.
    Returns None if the file type is not checkable.
    """
    from .tools import run_command
    p = Path(path)
    if not p.is_absolute():
        p = root / p

    if p.suffix == ".py":
        import sys as _sys
        py = _sys.executable
        # Syntax check (fast, no imports needed)
        out = run_command(f"{py} -m py_compile {p} && echo OK", root, timeout=15)
        if "OK" not in out:
            return f"SYNTAX ERROR in {path}:\n{out}"
        # Undefined name scan via pyflakes (run separately so exit code is clear)
        undef = run_command(f"{py} -m pyflakes {p} 2>&1", root, timeout=15)
        lines = [l for l in undef.splitlines()
                 if l.strip() and not l.startswith("[exit") and not l.startswith("[no output")]
        if lines:
            return f"UNDEFINED NAMES in {path}:\n" + "\n".join(lines)
        # Unreachable-code scan — only meaningful once the file parses cleanly
        try:
            tree = ast.parse(p.read_text())
        except (SyntaxError, OSError):
            tree = None
        if tree is not None:
            unreachable = _find_unreachable_code(tree)
            if unreachable:
                return (
                    f"UNREACHABLE CODE in {path} at line(s) {', '.join(map(str, unreachable))}: "
                    f"statement(s) follow an unconditional return/raise/break/continue in the "
                    f"same block and can never execute. This usually means an edit only replaced "
                    f"part of a function and left the old tail behind — check whether that dead "
                    f"code should be removed."
                )
        return "syntax OK"

    if p.suffix in (".js", ".ts", ".jsx", ".tsx"):
        out = run_command(f"node --check {p} 2>&1", root, timeout=15)
        if "[exit 0]" not in out:
            return f"SYNTAX ERROR in {path}:\n{out}"
        return "syntax OK"

    return None   # non-checkable file type


# ── XML tool-call fallback parser ─────────────────────────────────────────────

def _parse_xml_calls(text: str) -> list[tuple[str, dict]]:
    calls = []
    for m in _XML_CALL_RE.finditer(text):
        name = m.group(1).replace("-", "_")
        args = {p.group(1): p.group(2).strip()
                for p in _XML_PARAM_RE.finditer(m.group(2))}
        for k, v in args.items():
            try: args[k] = json.loads(v)
            except: pass
        calls.append((name, args))
    return calls


# ── TOOL_REQUEST fallback parser ──────────────────────────────────────────────
# Some responses emit a well-formed {"name": ..., "arguments": {...}} JSON
# object wrapped in TOOL_REQUEST / [END_TOOL_REQUEST] markers instead of
# using the real tool_calls API field — a learned alternative format, not
# fabricated narration (the JSON is valid and structurally correct). Parse
# and execute it for real, same as the XML fallback above.
_TOOL_REQUEST_RE = re.compile(r"\[?TOOL_REQUEST\]?\s*(\{.*?\})\s*\[END_TOOL_REQUEST\]", re.DOTALL)


def _parse_tool_request_calls(text: str) -> list[tuple[str, dict]]:
    calls = []
    for m in _TOOL_REQUEST_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        args = obj.get("arguments", {})
        if name and isinstance(args, dict):
            calls.append((name, args))
    return calls


# Qwen's own chat-template tool-call syntax (<tool_call>{json}</tool_call>) —
# observed live: qwen3-vl-8b-instruct-mlx sometimes emits this as plain text
# content instead of a structured API tool_calls entry (LM Studio's OpenAI-
# compatible layer didn't wrap it), so without this fallback the call is
# silently dropped and the round is wasted or the file never gets its
# intended edit at all.
_QWEN_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _parse_qwen_tool_calls(text: str) -> list[tuple[str, dict]]:
    calls = []
    for m in _QWEN_TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        args = obj.get("arguments", {})
        if name and isinstance(args, dict):
            calls.append((name, args))
    return calls


# ── task classification (shared by the agent loop and the pre-flight check) ──

_MODIFY_TASK_RE = re.compile(
    r"\b(fix|optimi[sz]e?|inefficien\w*|refactor|patch|implement|rewrite|update|"
    r"change|add\b|remove\b|rename\b|extract\w*|consolidat\w*|simplif\w*|split\w*|"
    r"deduplicat\w*|dedup\w*|clean\s*up|flatten\w*|replace\w*|edit\b)\b", re.I)


# ── pre-flight capability check ───────────────────────────────────────────────
# Rule-based, informed directly by empirical failure patterns observed testing
# qwen2.5-coder-7b-instruct on 16 refactoring challenges (see
# tests/test_refactoring_challenges.py — went 3/16 -> 11/16 passing after
# several rounds of real jarvis-code bug fixes; the failures that remained
# were model-capability limits, not tooling bugs). This does NOT ask the model
# to rate its own confidence — small/distilled models are typically
# overconfident and can't reliably introspect on their own failure modes.
# Instead it scores objective, observable properties of the TASK itself.

_DISCOVERY_TASK_RE = re.compile(
    r"\b(find|identify|audit|review)\b.{0,40}\b(worst|issues?|problems?|inefficienc\w*|bugs?)\b"
    r"|\bworst\s+\d+\b"
    r"|\ball\s+(instances?|occurrences?)\b",
    re.I,
)
_TEST_WRITING_RE = re.compile(r"\b(write|build|add|create)\b.{0,20}\b(unit\s*)?tests?\b", re.I)

LARGE_FILE_LINES = 300  # target file bigger than this → higher reproduction-span risk


def _model_size_class(model: str) -> str:
    """'small' (<=8B or unparseable — treated cautiously), 'larger' (>8B)."""
    m = re.search(r"(\d+)\s*b\b", model, re.I)
    if not m:
        return "small"
    return "small" if int(m.group(1)) <= 8 else "larger"


def assess_task_risk(
    task: str,
    model: str,
    target_file_lines: int | None = None,
    mentioned_fn_count: int = 0,
) -> str | None:
    """
    Score a task's likely difficulty for the given model BEFORE running it,
    using only objective task properties already known to correlate with
    real failures (see module docstring above). Returns a short warning to
    show the user, or None if the task looks low-risk. Advisory only — never
    blocks execution.
    """
    if not _MODIFY_TASK_RE.search(task):
        return None   # read-only/question tasks aren't at risk of these failure modes

    # Strong signals: each is independently correlated with a confirmed
    # failure and can trigger a warning on its own (for a small model).
    strong: list[str] = []
    if _DISCOVERY_TASK_RE.search(task):
        strong.append(
            "open-ended discovery phrasing (\"find/identify the worst...\", \"all instances\") — "
            "this model has fabricated plans or invented phantom files on open-ended asks rather "
            "than doing real discovery"
        )
    if _TEST_WRITING_RE.search(task):
        strong.append(
            "asks for a separate verification/test-writing step on top of the edit — this model "
            "has sometimes narrated that step as done without actually doing it"
        )
    if mentioned_fn_count >= 2:
        strong.append(
            f"names {mentioned_fn_count} different functions — multi-location edits are where this "
            f"model has struggled most (e.g. spanning two non-adjacent code blocks in one edit)"
        )

    # Weak signal: a large FILE doesn't mean a large EDIT (e.g. a one-line
    # docstring fix in an 800-line file is still trivial) — it's a noisy
    # proxy, so it must never trigger a warning by itself. It only adds
    # weight alongside at least one strong signal.
    weak: list[str] = []
    if target_file_lines and target_file_lines > LARGE_FILE_LINES:
        weak.append(
            f"target file is large ({target_file_lines} lines) — longer functions mean longer exact "
            f"text spans to reproduce, where this model's error rate rises"
        )

    total = len(strong) + len(weak)
    if _model_size_class(model) == "small":
        triggered = len(strong) >= 1 or total >= 2
    else:
        triggered = total >= 2
    if not triggered:
        return None

    bullets = "\n".join(f"  - {s}" for s in strong + weak)
    return (
        f"heads up: this task looks higher-risk for {model} based on patterns that have "
        f"caused real failures before:\n{bullets}\n"
        f"  Consider: splitting into one task per location, being more directive/scoped instead "
        f"of open-ended, or switching to a larger model if available."
    )


async def _ask_confirm_paused(printer: StreamPrinter, confirm_edit, name: str,
                               args: dict, root: Path) -> bool:
    """
    Await confirm_edit with the task's Live view paused for the duration.
    Regression: the confirmation dialog's blocking console.input() runs
    through prompt_toolkit's own run_in_terminal — a second, independent
    terminal-control mechanism — while Rich's Live kept repainting in the
    background (its footer ticks every ~125ms) the whole time, racing with
    and visually swallowing the prompt text. From the user's side this
    looked exactly like the session had silently frozen: no visible prompt,
    no visible progress, just the last output sitting there — when it was
    actually just waiting on input nobody could see to answer.
    """
    printer.pause()
    try:
        return await confirm_edit(name, args, root)
    finally:
        printer.resume()


# ── main agent loop ───────────────────────────────────────────────────────────

async def run(
    task: str,
    codebase_ctx: str,
    root: Path,
    language: str,
    conversation: list[dict],
    *,
    model: str      = "deepseek-r1-distill-qwen-14b",
    max_tokens: int = 8192,
    max_rounds: int = 24,
    context_budget: int = 32000,
    confirm_edit: "Callable[[str, dict, Path], Awaitable[bool]] | None" = None,
) -> str:
    """
    Run the coding agent. Mutates conversation in place.
    Returns the final assistant text.
    Raises asyncio.CancelledError if interrupted (Ctrl-C).

    confirm_edit, if given, is awaited before every edit_file/write_file
    dispatch with (name, args, root) and must return True to proceed or
    False to skip that call — the interactive REPL wires this to an actual
    diff-preview confirmation prompt; every other caller (tests, one-shot
    mode, orchestrator ticket dispatch) leaves it None, which applies every
    edit immediately exactly as before this was added.
    """
    system = _build_system(codebase_ctx, root, language, context_budget)
    conversation.append({"role": "user", "content": task})
    # Computed once per task (not per round) — see the sampling-profile
    # comment where it's used, in the main round-loop payload below.
    _task_is_question = _looks_like_question(task)
    call_counts: dict[str, int] = {}
    compress_threshold = int(context_budget * 0.70)   # compress at 70 % full
    _empty_search_streak = 0          # consecutive empty grep/find results
    _temp_read_indices: list[int] = [] # conversation indices of file reads done to fix grep syntax
    _file_lines_read: dict[str, int] = {}  # filename → cumulative lines read via sed
    _last_fn_read: tuple[str, int, int] | None = None  # (file, start, end) of last function body read
    _fn_reads_since_patch: int = 0     # consecutive function reads without a patch
    _any_edit_attempted: bool = False  # has edit_file/write_file been CALLED (even if it failed)?
    _any_edit_success: bool = False    # ...and at least one of those calls actually wrote something
    _any_tool_called: bool = False     # has ANY tool been called this task (edit or otherwise)?
    _tool_result_cache: dict[str, str] = {}  # name:args key → result, for non-edit tools only
    _consecutive_failures: int = 0     # consecutive [error]/[skipped] tool results (any tool)
    # Regression: this counter alone missed a real stuck pattern — diagnosed
    # live fixing a RecursionError bug, the model ran pytest, saw it fail,
    # applied a plausible-looking edit (which DISPATCHED successfully —
    # edit_file reported success, so _consecutive_failures stayed at 0),
    # re-ran pytest, saw the SAME failure again, and repeated this cycle
    # with no escalation — never once reaching for search_web/search_github
    # despite the identical failure persisting across multiple patch
    # attempts, because nothing was ever classified as a "failure" at the
    # tool-dispatch level. Tracks consecutive test-command runs whose
    # OUTPUT still shows failures, independent of whether the edits in
    # between dispatched cleanly.
    _consecutive_test_failures: int = 0
    _rounds_since_edit_success: int = 0  # rounds elapsed since the last successful edit_file/write_file
    # Regression: unlike a failed tool call, a reasoning-exhausted/repetition-
    # aborted round `continue`s straight to the next round WITHOUT ever
    # touching _consecutive_failures — so it had no circuit breaker at all.
    # Diagnosed live: a single follow-up question triggered 10+ consecutive
    # repetition-aborts and two model crashes with zero progress, because
    # nothing forced a stop. Tracked and hard-capped separately below.
    _reasoning_stall_streak: int = 0
    _syntax_error_file: str | None = None  # path currently left with a syntax error OR undefined-name issue by a prior edit
    # Ground truth for "is the file actually still broken" — covers BOTH auto-check
    # failure types (SYNTAX ERROR and UNDEFINED NAMES), only cleared when a
    # SUBSEQUENT edit_file/write_file to that path passes the auto check clean.
    # Deliberately NOT cleared by a mere read: live testing showed the model can
    # clear the "must re-read" UX gate below by reading the file, then declare the
    # task done without ever actually re-patching it, and a shared flag let that
    # false "done" slip past the should_nudge/_finalize guard.
    _edit_blocked_pending_reread: str | None = None  # UX-only: forces a fresh read before the next edit_file on this path

    # One printer for the whole task (not one per LLM call) so its Live view
    # — and the persistent status footer it now renders — stays open across
    # every round instead of flickering closed/reopened. This also replaced
    # a separate prompt_toolkit toolbar Application the REPL used to run
    # concurrently; two independent libraries both doing raw terminal
    # cursor control corrupted each other's output (see StreamPrinter's and
    # _status_footer's docstrings in cli/ui.py for the full story).
    printer = StreamPrinter()
    # Regression: start() used to run lazily on the first streamed token
    # (write()/write_reasoning()/write_tool_call_name()). This model does
    # hidden chain-of-thought before its first visible token, so there was a
    # real gap — sometimes many seconds — right after the user hits Enter
    # where run_stats_start() has already fired but no Live view exists yet:
    # the status footer (elapsed time, tool count) was invisible exactly
    # when it's most useful, during the silent "thinking" phase. Starting
    # the Live immediately makes the footer (ticking elapsed time) and the
    # "Jarvis" label appear right away, with blank main content until the
    # first real token arrives.
    printer.start()

    def _finalize(text: str) -> str:
        """
        Guard against ending a turn with the file unchanged while the answer
        reads like the task is done. Two distinct failure modes, both seen
        in practice, need different messages:
          1. Zero edit_file/write_file calls at all — the model narrated a
             fake transcript (markdown code fences that look like grep/sed
             commands) without ever calling a real tool.
          2. edit_file/write_file WAS called, one or more times, but every
             call errored (e.g. old_string == new_string because the model
             was patching from memory instead of a fresh read) — the model
             may have wandered off onto an unrelated tangent afterward and
             produced a confident-sounding final answer regardless.
        Checks _any_edit_attempted/_any_edit_success (this turn's real tool
        activity) before falling back to guessing intent from the task text,
        since in an interactive REPL a follow-up like "please proceed" won't
        match the modify-task keywords even though the goal is still to edit
        a file established earlier in the conversation.
        """
        printer.finish()  # close the task-level Live/footer — this is the only return path
        text = text or ""
        if _syntax_error_file:
            return (
                f"⚠️ **{_syntax_error_file} was left with an unresolved syntax error or "
                f"undefined-name issue and it was never fixed — the file will not run as-is.** "
                f"The last edit introduced the problem (see the [AUTO-CHECK] above) and no "
                f"subsequent read/patch corrected it before the turn ended.\n\n---\n\n" + text
            )
        if _any_edit_success:
            return text
        if _any_edit_attempted:
            return (
                "⚠️ **File edits were attempted but every one failed — nothing was changed on disk.** "
                "See the edit_file/write_file errors above for why.\n\n---\n\n" + text
            )
        if not _MODIFY_TASK_RE.search(task):
            return text
        return (
            "⚠️ **No files were actually modified.** The model described a plan below "
            "but never called a real edit tool — nothing was changed on disk.\n\n---\n\n"
            + text
        )

    for round_num in range(max_rounds):

        # ── context pressure management ────────────────────────────────────
        # Step 1: elide old tool results (fast, permanent)
        freed = _elide_old_tool_results(conversation, keep_rounds=4)
        if freed:
            console.print(f"  [dim]elided {freed:,} chars of old tool output[/]")

        # Step 2: LLM digest if still crowded (every 8 rounds, when > 70 % full)
        if round_num > 0 and round_num % 8 == 0:
            if _ctx_chars(conversation) > compress_threshold:
                console.print("  [dim]context > 70 % — compressing history…[/]")
                await _compress_history(conversation, system, model, max_tokens)

        # Step 3: build per-round history and hard-trim as last resort
        history = [{"role": "system", "content": system}] + conversation
        _trim(history, context_budget)
        run_stats_update_ctx(_ctx_chars(history))

        payload = {
            "model": model,
            "messages": history,
            "tools": OPENAI_TOOLS,
            "tool_choice": "auto",
            # Split sampling profile (see _EDIT_SAFE_SAMPLING/_CHAT_SAMPLING
            # above _stream_llm): a question-phrased task (_looks_like_question)
            # can never legitimately call edit_file — the system prompt's
            # "QUESTIONS ARE NOT TASKS" rule tells the model to just answer —
            # so there is nothing to protect copy-fidelity FOR, and it gets
            # the stronger anti-repetition chat settings instead. Diagnosed
            # live: a GitHub-search follow-up ("tell me what you found") used
            # the edit-safe settings by default (every round shared one
            # payload regardless of task type) and looped into repetition 3
            # times in a row on a task that was never going to touch a file.
            # A modify-style task keeps the gentle settings for every round,
            # since edit_file could legitimately be called in any of them —
            # see the comment on _EDIT_SAFE_SAMPLING for why low temperature/
            # weak penalty matters there.
            **(_CHAT_SAMPLING if _task_is_question else _EDIT_SAFE_SAMPLING),
            "max_tokens": max_tokens,
        }

        # XML/TOOL_REQUEST/Qwen-native <tool_call> fallback parsing now
        # happens inside _stream_llm itself (it needs the raw merged
        # content+reasoning_content buffer, which is no longer exposed here —
        # see the "real_content cleanup" comment there for why).
        try:
            content, tool_calls, stall_reason = await _stream_llm(payload, printer)
        except (httpx.HTTPStatusError, httpx.TimeoutException, RuntimeError) as exc:
            # Regression: _stream_llm exhausting its crash-reload retry
            # budget (see _wait_until_ready/_reload_model) used to propagate
            # all the way out of run() uncaught, abandoning the WHOLE turn —
            # including real work already done (several files could already
            # be written to disk) — as a bare "⚠ agent error: ReadTimeout:"
            # with no indication anything had succeeded. Files already
            # written survive regardless (they're on disk, not in this
            # exception), but the user had no way to know that from the
            # error alone. Report what actually happened instead of just
            # the raw exception.
            console.print(f"  [bold red]model backend unrecoverable this turn[/] "
                          f"— {type(exc).__name__}: {exc}")
            summary = (
                f"⚠️ **The LM Studio backend kept crashing and reload attempts were "
                f"exhausted ({type(exc).__name__}: {exc}).**\n\n"
            )
            if _any_edit_success:
                summary += (
                    "Some files were successfully written before this happened — "
                    "check `git status`/`git diff` to see what's there, then try again "
                    "to continue from where this left off."
                )
            elif _any_tool_called:
                summary += (
                    "Some exploration happened but no files were changed yet — "
                    "safe to just retry."
                )
            else:
                summary += "Nothing was changed yet — safe to just retry."
            return _finalize(summary)

        # ── reasoning burned the whole budget, produced nothing usable ────
        # Diagnosed live: a reasoning model can spend max_tokens entirely on
        # hidden reasoning_content and never reach an answer or tool call.
        # Falling through to the normal is_done/is_greeting nudge logic below
        # would append the raw (often huge) reasoning dump to the
        # conversation as if it were a real response and nudge generically —
        # neither addresses the actual problem, so this repeats every round
        # until max_rounds, burning max_tokens worth of generation time each
        # time for zero progress. React specifically instead.
        if not tool_calls and stall_reason:
            _reasoning_stall_streak += 1
            if stall_reason == "budget":
                # Only genuinely true for this reason — "repetition" and
                # "rambling" both abort WELL BEFORE max_tokens is reached
                # (see _stream_llm's docstring), so printing this wording
                # for those was simply false. Those two are shown via the
                # footer's blinking 🔁 counter (ticked inside _stream_llm)
                # instead — they fire often enough mid-task that a full
                # console line per occurrence was pure noise.
                console.print(f"  [bold red]reasoning exhausted the token budget[/] "
                              f"— no answer or tool call produced, nudging directly "
                              f"({_reasoning_stall_streak}/3)")
            if _reasoning_stall_streak >= 3:
                # Circuit breaker: this failure mode used to be able to repeat
                # indefinitely (no round-count limit at all, unlike a failed
                # tool call) — diagnosed live at 10+ consecutive occurrences
                # plus two model crashes for a single follow-up question, with
                # zero progress the whole time. Three strikes and stop asking
                # it to keep trying; report honestly instead.
                console.print("  [bold red]reasoning stall loop detected[/] — "
                              "3 consecutive reasoning-budget/repetition failures, forcing a summary")
                conversation.append({"role": "user", "content":
                    "[System: your last 3 responses in a row each burned the entire token "
                    "budget on internal reasoning or repetition without ever producing an "
                    "answer or tool call. Stop trying the same thing — give a short, direct "
                    "plain-text answer right now with NO further reasoning and NO tool call, "
                    "summarising what you know so far, even if incomplete.]"})
                break
            conversation.append({"role": "assistant", "content":
                "[internal reasoning exceeded the token budget — no answer or "
                "tool call was produced this round]"})
            conversation.append({"role": "user", "content":
                "[System: your entire response budget was spent on internal reasoning "
                "and you never produced an answer or tool call. Stop deliberating at "
                "length — call a tool immediately, or give a short direct answer with "
                "minimal reasoning.]"})
            continue
        _reasoning_stall_streak = 0

        # ── no tool calls → final answer (or stall guard) ────────────────
        if not tool_calls:
            # Detect "task genuinely complete" vs "model thinking but stuck".
            # Completion keywords: model declared success after doing real work.
            _done_kws = ("task complete", "task is complete", "all done", "all tests pass",
                         "tests pass", "tests passed", "complete.", "complete!",
                         "finished.", "finished!", "task is done", "all pass")
            _not_done_kws = ("todo", "to-do", "remaining task", "still need",
                              "not yet", "next step", "pending", "haven't", "have not yet")
            is_done = content and any(kw in content.lower() for kw in _done_kws)
            is_not_done = content and any(kw in content.lower() for kw in _not_done_kws)
            is_greeting = content and len(content.strip()) < 80 and round_num < 4

            _nudge_limit = 5
            if _syntax_error_file:
                # A prior edit left the file syntactically broken and nothing
                # since has fixed it — never trust a "done" answer over that,
                # no matter how confident it reads. Found live: a ticket's
                # edit introduced a broken indent, the auto py_compile check
                # flagged it, but the model produced a plausible completion
                # summary in the very next round without ever re-reading or
                # patching the break, and the old logic (below) trusted it.
                should_nudge = True
            elif _any_edit_success and content and not is_greeting and not is_not_done:
                # A real edit already landed on disk and the model stopped
                # calling tools with a substantial answer that doesn't flag
                # remaining work — trust it's done. Regression: the old logic
                # required an exact-phrase match ("task complete", etc.) to
                # accept completion and defaulted to nudging otherwise, so a
                # perfectly valid "the task has been completed successfully"
                # summary didn't match and got nudged anyway — the model,
                # confused about why it was still going, then mistook its own
                # already-correct code for "the bug" and reverted the fix.
                # Once real work has landed, the safe default flips: trust
                # completion unless there's a concrete signal otherwise.
                should_nudge = False
            elif _looks_like_question(task) and content and not is_greeting and not is_not_done:
                # This turn was phrased as a question/info request, not a
                # task — it has no "done"/"complete" phrasing to match
                # below, and never will. A substantial answer with no open-
                # work signal (is_not_done) is simply finished; see the
                # _looks_like_question docstring above for the regression.
                should_nudge = False
            else:
                should_nudge = (not content or is_greeting or
                                (not is_done and round_num < max_rounds - 2))
            if should_nudge:
                nudge_key = "__nudge__"
                call_counts[nudge_key] = call_counts.get(nudge_key, 0) + 1
                if call_counts[nudge_key] <= _nudge_limit:
                    console.print("  [dim yellow]model stalled — nudging to continue…[/]")
                    conversation.append({"role": "assistant", "content": content or ""})
                    if _syntax_error_file:
                        _nudge_msg = (
                            f"[System: {_syntax_error_file} currently has an unresolved SYNTAX "
                            f"ERROR or UNDEFINED NAMES issue from your last edit (see the "
                            f"[AUTO-CHECK] above) and it is NOT fixed — do not declare the task "
                            f"done. Re-read the affected section fresh (e.g. cat/sed the file) "
                            f"and apply a corrected edit_file call before doing anything else.]"
                        )
                    elif (not content or is_greeting) and _any_tool_called:
                        # Regression: an empty completion mid-task (after a tool
                        # already ran successfully) fell into the SAME branch as
                        # a genuinely blank start-of-task response, and got the
                        # same "run the FIRST tool call now" instruction. The
                        # model complied literally — re-running the exact same
                        # tool with identical args it already had a result for,
                        # instead of just answering from it. Diagnosed live:
                        # search_github called 3 times in a row for one
                        # question, each time after an empty round, because
                        # this message kept telling it to call a tool again.
                        _nudge_msg = (
                            "[System: your last response was empty, but you already have a "
                            "tool result above from earlier this turn — do NOT call that tool "
                            "(or any tool) again with the same arguments. Write your plain-text "
                            "answer now using the result you already have.]"
                        )
                    elif not content or is_greeting:
                        _nudge_msg = (
                            "[System: you must start executing the task immediately. "
                            "Run the FIRST tool call now — do not greet, do not explain, just run it.]"
                        )
                    elif _last_fn_read:
                        _nf, _ns, _ne = _last_fn_read
                        _nudge_msg = (
                            f"[System: STOP ANALYZING. You already read {_nf} lines {_ns}-{_ne}. "
                            f"Apply the fix RIGHT NOW with edit_file:\n"
                            f"edit_file(path='{_nf}', "
                            f"old_string=<the exact lines {_ns}-{_ne} you just read, copy-pasted "
                            f"verbatim>, new_string=<your real fix, same identifiers copy-pasted "
                            f"from that same output>)\n"
                            f"Run it NOW — do not analyze further.]"
                        )
                    elif re.search(r"```(?:bash|sh|python3?)?\n\s*(?:grep|sed|python3?)\b", content or ""):
                        # The model wrote fenced code blocks that LOOK like
                        # shell/tool commands (grep/sed/python3 -c) as prose
                        # instead of real tool_calls — nothing ran. This is
                        # the "fabricated transcript" failure mode: it can
                        # narrate an entire fake session with no file ever
                        # touched. Call this out explicitly, don't just repeat
                        # the generic nudge.
                        _nudge_msg = (
                            "[System: the code blocks in your last message (grep/sed/python3 commands) "
                            "are just TEXT — you wrote them in a markdown fence, you did NOT call a tool, "
                            "so NOTHING ran and NO file changed. Writing out what a command 'would' look "
                            "like is not the same as running it. Stop narrating. Make ONE real tool_call "
                            "right now (edit_file or run_command) — not a code block describing one.]"
                        )
                    elif re.search(r"```python\n.*?\bdef\s+\w+", content or "", re.DOTALL):
                        # The model wrote what looks like a correct, complete
                        # Python solution as prose (a fenced code block with a
                        # real function def) but never called edit_file to
                        # apply it — the file is untouched. This is the most
                        # common variant of the "did the work in my head, not
                        # on disk" failure: the content isn't fake, it's just
                        # never submitted through a real tool_call.
                        _nudge_msg = (
                            "[System: you just wrote a Python code block that looks like your "
                            "finished solution — but you never called edit_file, so NOTHING was "
                            "written to the file. A code block in a text response changes nothing "
                            "on disk. Take that exact code and submit it right now as a real "
                            "edit_file tool_call: old_string = the current file content you read "
                            "earlier (or re-read it with sed if needed), new_string = the code you "
                            "just wrote. Do not re-explain or repeat the code as text — call the tool.]"
                        )
                    else:
                        _nudge_msg = (
                            "[System: you output analysis but made NO tool call. "
                            "Make a tool call NOW — run the next command in the workflow. "
                            "Do not repeat analysis. Just call the tool.]"
                        )
                    conversation.append({"role": "user", "content": _nudge_msg})
                    continue
            conversation.append({"role": "assistant", "content": content or ""})
            return _finalize(content)

        # ── execute tools ──────────────────────────────────────────────────
        conversation.append({
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls,
        })

        _any_tool_called = True
        for tc in tool_calls:
            fn   = tc["function"]
            name = fn["name"]
            try:
                args = json.loads(fn.get("arguments", "{}") or "{}")
            except Exception:
                args = {}

            if name in ("edit_file", "write_file"):
                _any_edit_attempted = True

            show_tool_call(name, args)

            # ── large-file read_file guard ────────────────────────────────
            # Prevent the model from loading an entire large Python file into
            # context — this is the primary cause of context blowout.
            if name == "read_file":
                target_path = root / args.get("path", "")
                if target_path.exists() and target_path.suffix == ".py":
                    file_lines = target_path.read_text(errors="replace").splitlines()
                    if len(file_lines) > 80:
                        # Build a function map instead of returning the full file
                        def_lines = [(i + 1, l.rstrip()) for i, l in enumerate(file_lines)
                                     if l.startswith("def ") or l.startswith("class ")]
                        entries = []
                        for idx, (lineno, decl) in enumerate(def_lines):
                            end = def_lines[idx + 1][0] - 1 if idx + 1 < len(def_lines) else len(file_lines)
                            entries.append(f"  {lineno:4d}-{end:<4d}  {decl}")
                        map_text = "\n".join(entries)
                        result = (
                            f"[BLOCKED: read_file refused for {target_path.name} ({len(file_lines)} lines) — "
                            f"reading a large file fills context and prevents task completion.\n"
                            f"Use sed to read ONE function at a time: "
                            f"run_command('sed -n \\'START,ENDp\\' {args.get('path','')}')  (max 100 lines per call)\n\n"
                            f"Function map for {target_path.name}:\n{map_text}]"
                        )
                        console.print(f"  [bold red]read_file BLOCKED[/] — {target_path.name} is {len(file_lines)} lines; use sed per-function")
                        show_tool_result(name, result, ok=False)
                        conversation.append({
                            "role": "tool", "tool_call_id": tc["id"],
                            "content": result,
                        })
                        run_stats_tick_tool()
                        continue

            # ── existing-file write_file guard ────────────────────────────
            # write_file is for brand-new files only. Any edit to a file that
            # already has content must go through edit_file, which can only
            # ever touch the exact span it's told to — it structurally can't
            # regenerate (and silently corrupt) the rest of the file the way
            # a full write_file rewrite can.
            if name == "write_file":
                target_path = root / args.get("path", "")
                if target_path.exists() and target_path.is_file():
                    existing_lines = target_path.read_text().count("\n") + 1
                    file_path_str = args.get("path", "")
                    result = (
                        f"[BLOCKED: write_file refused — {target_path.name} already exists "
                        f"({existing_lines} lines). write_file is for creating NEW files only; "
                        f"rewriting an existing file regenerates every line from memory and "
                        f"risks silently corrupting identifiers/imports/functions it didn't "
                        f"need to touch. Use edit_file instead: "
                        f"edit_file(path='{file_path_str}', old_string=<exact text to replace, "
                        f"copy-pasted from a sed/run_command read>, new_string=<replacement>).]"
                    )
                    console.print(f"  [bold red]write_file BLOCKED[/] — {target_path.name} exists ({existing_lines} lines); use edit_file instead")
                    show_tool_result(name, result, ok=False)
                    conversation.append({
                        "role": "tool", "tool_call_id": tc["id"],
                        "content": result,
                    })
                    run_stats_tick_tool()
                    continue

            # ── edit-after-syntax-error requires a fresh read first ────────
            # Regression: after edit_file leaves a file with a syntax error
            # (reported via the auto-check below), the model sometimes tries
            # ANOTHER edit_file call guessing at the current content instead
            # of re-reading it — compounding the corruption (observed: a
            # signature fragment duplicated into the file because the second
            # "fix" was aimed at guessed, not real, content). Block edit_file
            # on that same file until a real read (cat/sed/grep) happens.
            if name == "edit_file" and _edit_blocked_pending_reread == args.get("path", ""):
                result = (
                    f"[BLOCKED: {args.get('path', '')} was left with a syntax error or undefined-name "
                    f"issue by your last edit, and you have not re-read it since. Your mental model of "
                    f"its content is now stale — guessing at another edit_file call from memory is "
                    f"exactly how this got broken. Read the CURRENT content first: "
                    f"run_command('cat {args.get('path', '')}') or a narrower sed range, THEN call "
                    f"edit_file with old_string copied verbatim from that fresh output.]"
                )
                console.print("  [bold red]edit_file BLOCKED[/] — file has a pending syntax/undefined-name issue, read it fresh first")
                show_tool_result(name, result, ok=False)
                conversation.append({
                    "role": "tool", "tool_call_id": tc["id"],
                    "content": result,
                })
                run_stats_tick_tool()
                continue

            # ── sed colon-typo auto-correction ────────────────────────────
            # Regression: the model sometimes writes sed -n 'N:Mp' (colon)
            # instead of the correct sed -n 'N,Mp' (comma), gets an error,
            # "fixes" it on the very next line, then reverts to the colon
            # again the line after — cycling for many rounds without ever
            # settling. It's a purely mechanical typo; just correct it
            # instead of round-tripping through the model repeatedly.
            if name == "run_command":
                _cmd_in = args.get("command", "")
                _cmd_fixed = re.sub(r"(sed\s+-n\s+'?\d+):(\d+p'?)", r"\1,\2", _cmd_in)
                if _cmd_fixed != _cmd_in:
                    console.print("  [dim yellow]auto-corrected sed syntax (: → ,)[/]")
                    args["command"] = _cmd_fixed

            # ── block package-install attempts ──────────────────────────────
            # Regression: when pytest/pip genuinely isn't available in this
            # environment, the model can spend its entire remaining round
            # budget trying every install method (pip, ensurepip, get-pip.py,
            # easy_install, sudo) instead of just finishing the actual task.
            # Installing packages is out of scope — block it immediately with
            # a clear redirect instead of letting each attempt fail slowly.
            if name == "run_command":
                _cmd_l = args.get("command", "").strip().lower()
                if re.search(r"\b(pip3?\s+install|easy_install|ensurepip|get-pip\.py)\b", _cmd_l):
                    result = (
                        "[BLOCKED: installing packages is out of scope for this task — do not "
                        "try pip, ensurepip, get-pip.py, or easy_install, with or without sudo. "
                        "If a package (like pytest) genuinely isn't available, skip that "
                        "verification step and move on — it is not required to complete the task.]"
                    )
                    console.print("  [bold red]pip/install BLOCKED[/] — not required, skip verification instead")
                    show_tool_result(name, result, ok=False)
                    conversation.append({
                        "role": "tool", "tool_call_id": tc["id"],
                        "content": result,
                    })
                    run_stats_tick_tool()
                    continue

            # ── cat / head on large Python files → block and return map ─────
            # Prevent the model from dumping an entire Python file via cat/head.
            if name == "run_command":
                _cat_m = __import__("re").search(
                    r"^\s*(?:cat|head)\s+([^\s|;&]+\.py)", args.get("command", ""))
                if _cat_m:
                    _cat_file = _cat_m.group(1)
                    _cat_path = (root / _cat_file) if not Path(_cat_file).is_absolute() else Path(_cat_file)
                    if _cat_path.exists():
                        _cat_lines = _cat_path.read_text(errors="replace").splitlines()
                        if len(_cat_lines) > 80:
                            _def_ls = [(i+1, l.rstrip()) for i,l in enumerate(_cat_lines)
                                        if l.startswith("def ") or l.startswith("class ")]
                            _entries2 = []
                            for _di2, (_dln2, _dd2) in enumerate(_def_ls):
                                _dend2 = _def_ls[_di2+1][0]-1 if _di2+1 < len(_def_ls) else len(_cat_lines)
                                _entries2.append(f"  {_dln2:4d}-{_dend2:<4d}  {_dd2}")
                            _map2 = "\n".join(_entries2)
                            result = (
                                f"[BLOCKED: cat/head refused for {_cat_path.name} ({len(_cat_lines)} lines) — "
                                f"this fills context. Use sed to read one function at a time.\n\n"
                                f"Function map for {_cat_path.name}:\n{_map2}\n\n"
                                f"Next: sed -n '<START>,<END>p' {_cat_file}]"
                            )
                            console.print(f"  [bold red]cat BLOCKED[/] — {_cat_path.name} is {len(_cat_lines)} lines; use sed per-function")
                            show_tool_result(name, result, ok=False)
                            conversation.append({
                                "role": "tool", "tool_call_id": tc["id"],
                                "content": result,
                            })
                            run_stats_tick_tool()
                            continue

            # ── oversized sed range guard — auto-split, don't block ─────────
            # When model requests > 110 lines, auto-execute the first 100 lines
            # and append a note to call again for the rest. This removes the
            # "stuck trying to split" reasoning loop.
            if name == "run_command":
                _sed_m = __import__("re").search(
                    r"sed\s+-n\s+'?(\d+),(\d+)p", args.get("command", ""))
                if _sed_m:
                    _s, _e = int(_sed_m.group(1)), int(_sed_m.group(2))
                    if _e - _s > 110:
                        _mid = _s + 99
                        # Execute the capped first chunk instead of blocking
                        _capped_cmd = __import__("re").sub(
                            r"(\d+),(\d+)p", f"{_s},{_mid}p", args.get("command", ""), count=1)
                        from .tools import run_command as _rc2
                        _chunk_result = _rc2(_capped_cmd, root, timeout=30)
                        result = (
                            f"[AUTO-SPLIT: range {_s}-{_e} ({_e-_s} lines) — "
                            f"returning lines {_s}-{_mid} only]\n"
                            f"{_chunk_result}\n"
                            f"[Call sed -n '{_mid+1},{_e}p' to read the remaining {_e-_mid} lines]"
                        )
                        console.print(f"  [dim yellow]sed AUTO-SPLIT[/] — {_s}–{_e} → returned {_s}–{_mid}; model must call again for {_mid+1}–{_e}")
                        show_tool_result(name, result, ok=True)
                        conversation.append({
                            "role": "tool", "tool_call_id": tc["id"],
                            "content": result,
                        })
                        run_stats_tick_tool()
                        # Track lines read for cumulative guard
                        _fcmd = args.get("command", "")
                        _fm = __import__("re").search(r"(\S+\.py)", _fcmd)
                        if _fm:
                            _fkey = _fm.group(1).split("/")[-1]
                            _file_lines_read[_fkey] = _file_lines_read.get(_fkey, 0) + 100
                        continue

            # ── cumulative per-file read guard ────────────────────────────
            # Prevent the model from reading an entire large Python file via
            # sequential 100-line sed chunks. Track lines read per file;
            # block when cumulative > 300 and return the function map instead.
            if name == "run_command":
                _sed_m2 = __import__("re").search(
                    r"sed\s+-n\s+'?(\d+),(\d+)p'?\s+(\S+\.py)", args.get("command", ""))
                if _sed_m2:
                    _rs, _re = int(_sed_m2.group(1)), int(_sed_m2.group(2))
                    _rfile = _sed_m2.group(3)
                    _rkey  = Path(_rfile).name
                    _prev  = _file_lines_read.get(_rkey, 0)
                    _CUM_LIMIT = 250
                    if _prev >= _CUM_LIMIT:
                        # Build function map for this file
                        _rpath = (root / _rfile) if not Path(_rfile).is_absolute() else Path(_rfile)
                        _map_text = ""
                        if _rpath.exists() and _rpath.suffix == ".py":
                            _rlines = _rpath.read_text(errors="replace").splitlines()
                            _def_lines = [(i + 1, l.rstrip()) for i, l in enumerate(_rlines)
                                          if l.startswith("def ") or l.startswith("class ")]
                            _entries = []
                            for _di, (_dln, _ddecl) in enumerate(_def_lines):
                                _dend = _def_lines[_di + 1][0] - 1 if _di + 1 < len(_def_lines) else len(_rlines)
                                _entries.append(f"  {_dln:4d}-{_dend:<4d}  {_ddecl}")
                            _map_text = "\n".join(_entries)
                        result = (
                            f"[BLOCKED: cumulative read limit reached for {_rkey} "
                            f"({_prev} lines already read — limit {_CUM_LIMIT}). "
                            f"You are reading the entire file in chunks, which fills context.\n"
                            f"STOP reading. Use the function map below to read ONLY the function "
                            f"you need to patch next:\n\n{_map_text}\n\n"
                            f"Next step: sed -n '<START>,<END>p' {_rfile}  "
                            f"(the specific function you are patching, NOT from line 1)]"
                        )
                        console.print(f"  [bold red]CUM-READ BLOCKED[/] — {_rkey} already read {_prev} lines cumulatively")
                        show_tool_result(name, result, ok=False)
                        conversation.append({
                            "role": "tool", "tool_call_id": tc["id"],
                            "content": result,
                        })
                        run_stats_tick_tool()
                        continue
                    # Track lines read for this file
                    _file_lines_read[_rkey] = _prev + (_re - _rs)

            key = f"{name}:{json.dumps(args, sort_keys=True)}"
            call_counts[key] = call_counts.get(key, 0) + 1
            if name not in ("edit_file", "write_file") and key in _tool_result_cache:
                # Regression: even with the empty-completion nudge telling the
                # model NOT to call a tool again (see _any_tool_called above),
                # a 9B model doesn't reliably follow that instruction — live
                # testing showed `curl` re-run 3 times against the real
                # network for one question, each repeat burning a full LLM
                # round-trip (and once, hitting a model crash) before it
                # finally answered from data it already had on the FIRST
                # call. Prompting alone isn't reliable enough here; this is
                # the structural backstop — any call identical to one that
                # already succeeded this task (excluding edit_file/write_file,
                # whose success/failure is state-dependent and must not be
                # memoized) returns the cached result instantly, no network/
                # subprocess re-execution, with the correction placed
                # directly in the tool result itself — exactly where the
                # model reads right before its next decision, which is a
                # stronger signal than a separate nudge message.
                result = (f"[cached — identical to your call above, already "
                          f"answered]\n{_tool_result_cache[key]}")
            elif call_counts[key] > 3:
                # Regression: a bare "[skipped]" gave no way out — observed live,
                # the model kept reissuing the exact same overly-clever, broken
                # sed command (e.g. a regex-range one-liner invalid on macOS BSD
                # sed) past the skip threshold, burning the whole round budget
                # without ever falling back to something simpler. Naming a
                # concrete simple alternative breaks that loop instead of just
                # blocking the repeat with no path forward.
                _skip_hint = ""
                if name == "run_command":
                    _skip_cmd = args.get("command", "")
                    if "sed" in _skip_cmd:
                        _skip_hint = (
                            " That sed command isn't working — stop retrying it. "
                            "Use the simple form instead: sed -n 'START,ENDp' <file> "
                            "(plain line numbers, comma-separated, no regex ranges or "
                            "braces), or just cat <file> for the whole thing."
                        )
                    elif "grep" in _skip_cmd:
                        _skip_hint = (
                            " That grep command isn't finding it — stop retrying it. "
                            "Try head -40 <file> to see the real content instead."
                        )
                result = (
                    f"[skipped: same call already made {call_counts[key]-1}×]"
                    f"{_skip_hint}"
                )
            elif confirm_edit is not None and name in ("edit_file", "write_file") \
                    and not await _ask_confirm_paused(printer, confirm_edit, name, args, root):
                result = "[skipped: user declined this change]"
            else:
                result = dispatch(name, args, root)
                if name in ("edit_file", "write_file") and not (
                        result.startswith("[error") or result.startswith("[skipped")):
                    _any_edit_success = True
                    _rounds_since_edit_success = 0
                if name not in ("edit_file", "write_file") and not (
                        result.startswith("[error") or result.startswith("[skipped")):
                    _tool_result_cache[key] = result

            if result.startswith("[error") or result.startswith("[skipped"):
                _consecutive_failures += 1
            else:
                _consecutive_failures = 0

            # ── repeated test-command failures (patches not landing) ────────
            # See _consecutive_test_failures' declaration for the regression
            # this covers. Only test-shaped run_command calls move this
            # counter; everything else (reads, unrelated commands) leaves it
            # untouched so it purely tracks "how many times in a row has
            # verification still failed", regardless of what happened in
            # between.
            if name == "run_command" and re.search(
                    r"\bpytest\b|\bunittest\b", args.get("command", "")):
                if "FAILED" in result or re.search(r"\bERROR\b", result):
                    _consecutive_test_failures += 1
                else:
                    _consecutive_test_failures = 0
                if _consecutive_test_failures == 3:
                    conversation.append({"role": "user", "content":
                        "[System: the test command has now failed 3 times in a row, even "
                        "though you've been applying edits in between — whatever approach "
                        "you're taking isn't converging. Before patching again, try "
                        "search_web or search_github for how this is correctly implemented "
                        "(name the specific function/algorithm involved), then apply what "
                        "you find.]"})

            # ── function-read → force patch reminder ─────────────────────
            # After a successful sed read of a function body (≥ 10 lines,
            # result contains a "def " line), inject a reminder to patch
            # immediately rather than reading more functions first.
            if name == "run_command" and not result.startswith("[BLOCKED") and not result.startswith("[skipped"):
                _sed_fn = __import__("re").search(
                    r"sed\s+-n\s+'?(\d+),(\d+)p'?\s+(\S+\.py)", args.get("command", ""))
                if _sed_fn:
                    _fn_s, _fn_e = int(_sed_fn.group(1)), int(_sed_fn.group(2))
                    _fn_file = _sed_fn.group(3)
                    _fn_lines = [l for l in result.splitlines()
                                 if not l.startswith("[") and not l.startswith("exit")]
                    _has_def = any("def " in l for l in _fn_lines[:5])
                    if _has_def and (_fn_e - _fn_s) >= 8:
                        _last_fn_read = (_fn_file, _fn_s, _fn_e)
                        _fn_reads_since_patch += 1
                        if _fn_reads_since_patch >= 2:
                            result += (
                                f"\n\n⚠ [SYSTEM: You have now read {_fn_reads_since_patch} functions. "
                                f"STOP reading. Apply the python3 patch NOW to the function you just read "
                                f"(lines {_fn_s}-{_fn_e} of {_fn_file}). "
                                f"Do not read more functions until this one is patched and verified.]"
                            )
                        else:
                            result += (
                                f"\n\n[SYSTEM: Function body read. "
                                f"NEXT: apply STEP 3 python3 patch to lines {_fn_s}-{_fn_e}. "
                                f"Do NOT read another function yet.]"
                            )

            # an edit_file call is a patch — reset the "read without patching" counter
            if name == "edit_file" and not result.startswith("[error"):
                _fn_reads_since_patch = 0

            # track python3 patch executions; auto-verify syntax after patch
            if name == "run_command":
                _pcmd = args.get("command", "")
                _is_patch = "python3 -c" in _pcmd and ("open(" in _pcmd or "lines[" in _pcmd)
                if _is_patch:
                    _fn_reads_since_patch = 0
                    # Auto-run py_compile on any .py file that was written
                    _wm = __import__("re").search(r"open\(['\"]([^'\"]+\.py)['\"].*['\"]w['\"]", _pcmd)
                    if _wm and not result.startswith("[error") and "exit 0" in result:
                        _wpf = _wm.group(1)
                        _wpath = (root / _wpf) if not Path(_wpf).is_absolute() else Path(_wpf)
                        if _wpath.exists():
                            from .tools import run_command as _rc
                            import sys as _sys
                            _py = _sys.executable
                            _chk = _rc(f"{_py} -m py_compile {_wpath} && echo SYNTAX_OK", root, timeout=15)
                            if "SYNTAX_OK" in _chk:
                                result += "\n[AUTO-CHECK: syntax OK ✓]"
                                console.print("  [dim green]auto py_compile: OK[/]")
                            else:
                                result += (
                                    f"\n[AUTO-CHECK: SYNTAX ERROR ✗ — {_chk[:300]}\n"
                                    f"⚠ STEP 4 FAILED. You MUST fix this syntax error before continuing.\n"
                                    f"Read the broken lines with sed, fix the patch, re-run python3 -c.]"
                                )
                                console.print(f"  [bold red]auto py_compile: SYNTAX ERROR[/]")

            # ── empty search guard ────────────────────────────────────────
            if name == "run_command":
                cmd = args.get("command", "").strip()
                first_word = cmd.split()[0] if cmd.split() else ""
                is_search = first_word in ("grep", "find", "rg", "ag")
                is_file_read = first_word in ("cat", "head", "tail", "sed")

                # A real content read of the file that had a pending syntax
                # error clears the "must re-read before editing again" block
                # — the model's mental model of the file is fresh again. This
                # only unblocks the NEXT edit attempt; it does not mean the
                # file is fixed, so _syntax_error_file (the ground truth used
                # by should_nudge/_finalize) is deliberately left untouched —
                # only a subsequent passing auto py_compile check clears that.
                if (is_file_read and _edit_blocked_pending_reread
                        and _edit_blocked_pending_reread in cmd
                        and not result.startswith("[error")):
                    _edit_blocked_pending_reread = None

                if is_search:
                    no_output = "[no output]" in result
                    bad_exit  = "[exit 1]" in result or "[exit 2]" in result
                    if no_output and bad_exit:
                        _empty_search_streak += 1
                        console.print(f"  [dim yellow]empty search ({_empty_search_streak}) — guiding LLM to fix command…[/]")
                        if _empty_search_streak == 1:
                            # Worth ruling out first: BSD grep/find quirks (\| for
                            # alternation, GNU-only flags) are a common real cause.
                            result += (
                                "\n[SYSTEM: The search returned nothing. This could mean "
                                "the command syntax is wrong for macOS BSD grep/find "
                                "(e.g. \\| instead of | for alternation), OR it could mean "
                                "the pattern genuinely isn't in the file. "
                                "Do: run head -40 on the target file to check, then re-run "
                                "with grep -En using | (not \\|) for alternation if needed.]"
                            )
                        else:
                            # Regression: repeating "assume bad syntax" past the first
                            # miss caused a real stuck loop — the model kept re-querying
                            # for a function name that legitimately did not exist yet
                            # (it was checking, before creating it, whether a helper of
                            # that name was already defined) and never got to the actual
                            # edit. After one miss, a second consecutive empty search on
                            # a well-formed command means the pattern is just genuinely
                            # absent — that's an answer, not a failure to act on.
                            result += (
                                "\n[SYSTEM: Still nothing — at this point that's very "
                                "likely the real, correct answer: the pattern genuinely "
                                "does not exist in this file (e.g. if you're checking "
                                "whether a helper function is already defined before "
                                "creating it, an empty result means it isn't — that's "
                                "expected and fine). Stop re-searching for it and proceed "
                                "with your plan.]"
                            )
                    elif not no_output:
                        # Successful search — elide any temporary file reads we injected
                        _empty_search_streak = 0
                        for idx in _temp_read_indices:
                            if idx < len(conversation):
                                c = conversation[idx].get("content", "")
                                if not c.startswith("[tool output elided"):
                                    freed = len(c)
                                    conversation[idx]["content"] = (
                                        f"[tool output elided — {freed} chars: "
                                        f"temporary file read used to fix grep syntax]"
                                    )
                                    console.print(f"  [dim]elided temporary file read ({freed:,} chars)[/]")
                        _temp_read_indices.clear()

                elif is_file_read and _empty_search_streak > 0 and len(result) > 800:
                    # LLM is reading the file to diagnose a failed grep — mark for later elision
                    _temp_read_indices.append(len(conversation))  # index of the tool msg we're about to append

            # ── auto safety check after write_file / edit_file ─────────────
            if name in ("write_file", "edit_file") and not result.startswith("[error"):
                written_path = args.get("path", "")
                syntax_result = _auto_syntax_check(written_path, root)
                if syntax_result:
                    result += f"\n\n[AUTO-CHECK] {syntax_result}"
                    # Regression: UNDEFINED NAMES/UNREACHABLE CODE used to be reported but
                    # never enforced — unlike SYNTAX ERROR, nothing blocked the model from
                    # declaring the task done right past them. Live testing showed both:
                    # once an edit left a real undefined-name bug, and once an under-scoped
                    # edit left the old function tail dangling as dead code, and in both
                    # cases the model saw the warning, ignored it, and confidently reported
                    # success. All three problem types now share the same ground-truth flag
                    # so the same completion/nudge guards catch any of them.
                    _has_error = ("SYNTAX ERROR" in syntax_result
                                  or "UNDEFINED NAMES" in syntax_result
                                  or "UNREACHABLE CODE" in syntax_result)
                    _syntax_error_file = written_path if _has_error else None
                    _edit_blocked_pending_reread = written_path if _has_error else None

            err = result.startswith("[error") or result.startswith("[skipped")
            show_tool_result(name, result, ok=not err)

            conversation.append({
                "role":        "tool",
                "tool_call_id": tc["id"],
                "content":     result[:12000] + ("\n[truncated — use a narrower sed range]" if len(result) > 12000 else ""),
            })

        # ── stuck-loop hard stop ────────────────────────────────────────────
        # Regression: the model can get stuck repeating variations of the same
        # failing call (e.g. edit_file against the wrong file, or a malformed
        # sed range) — each individual call_key differs slightly so the
        # per-call duplicate guard never fires, but every result is still an
        # [error]/[skipped], round after round, sometimes with near-identical
        # narration each time, until the outer timeout kills the whole run
        # with zero further progress. Force a hard stop instead of burning
        # the rest of the round/time budget on a loop that isn't converging.
        if _consecutive_failures >= 8:
            console.print("  [bold red]stuck loop detected[/] — 8 consecutive failed/skipped tool calls, forcing a summary")
            conversation.append({"role": "user", "content":
                "[System: 8 tool calls in a row have failed or been skipped. Whatever "
                "you're attempting is not working — stop retrying it. Summarise what you "
                "DID successfully change (if anything) and what remains, in plain text, "
                "with no more tool calls.]"})
            break
        if _consecutive_failures in (4, 6):
            # Regression: this nudge just said "try something genuinely
            # different" with no concrete suggestion — the model kept
            # retrying variations of the SAME failing approach because
            # nothing pointed it at an actual alternative, even though
            # search_web/search_github already exist precisely for "I don't
            # know how to solve this." Name them explicitly once stuck is
            # confirmed (not on every call — see search_web's own "max 2
            # searches per sub-task" cap in the system prompt).
            conversation.append({"role": "user", "content":
                "[System: several tool calls in a row have failed or been skipped. "
                "Stop repeating the same approach — it is not working. Try search_web "
                "(the exact error message, or the library/API/algorithm involved) or "
                "search_github (an existing implementation of what you're trying to do) "
                "to find how this is normally solved, then apply what you find — or, if "
                "you already tried searching and the task is actually done, stop calling "
                "tools and summarise now.]"})

        # ── "already done" hard stop ────────────────────────────────────────
        # Regression: once the real edit already succeeded, the model can
        # keep burning rounds trying to RE-verify it — installing pytest,
        # re-cat'ing the file, retrying edit_file with no args — none of
        # which are [error]/[skipped] often enough in a row to trip the
        # consecutive-failure guard above (successful sed/cat/grep calls
        # reset that counter even though no real progress is happening).
        # Cap how long the model can keep "verifying" after a real success.
        # Second regression, found live: _any_edit_success only means an
        # edit_file/write_file call didn't error at the tool level — it says
        # nothing about whether that edit left the file WORKING. A ticket
        # whose first edit immediately triggered UNDEFINED NAMES still set
        # this flag, so this countdown kept ticking through the nudge/retry
        # cycle and forced an early "stop and summarize" cutoff while the
        # file was still genuinely broken, before the model got a real chance
        # to fix it. While _syntax_error_file is outstanding, this is not
        # "done, just over-verifying" — hold the counter at 0 instead.
        if _syntax_error_file:
            _rounds_since_edit_success = 0
        elif _any_edit_success:
            _rounds_since_edit_success += 1
            if _rounds_since_edit_success == 3:
                conversation.append({"role": "user", "content":
                    "[System: your edit already succeeded several rounds ago. If the task "
                    "is done, STOP calling tools and write your final summary now — do not "
                    "keep re-verifying, installing packages, or re-reading the file.]"})
            elif _rounds_since_edit_success >= 6:
                console.print("  [bold red]done-but-still-verifying detected[/] — forcing a summary")
                conversation.append({"role": "user", "content":
                    "[System: the required change was already made several rounds ago. Stop "
                    "immediately — do not call any more tools. Summarise what you changed now.]"})
                break

    # hit MAX_ROUNDS
    conversation.append({"role": "user", "content":
        "[System: max iterations reached. Summarise what you did and what remains.]"})
    try:
        content, _, _ = await _stream_llm({
            "model": model,
            **_CHAT_SAMPLING,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}] + conversation,
        }, printer)
    except (httpx.HTTPStatusError, httpx.TimeoutException, RuntimeError) as exc:
        # Same graceful-fallback reasoning as the main loop's _stream_llm
        # call — see the comment there.
        console.print(f"  [bold red]model backend unrecoverable this turn[/] "
                      f"— {type(exc).__name__}: {exc}")
        summary = (
            f"⚠️ **The LM Studio backend kept crashing and reload attempts were "
            f"exhausted ({type(exc).__name__}: {exc}).**\n\n"
        )
        if _any_edit_success:
            summary += (
                "Some files were successfully written before this happened — "
                "check `git status`/`git diff` to see what's there, then try again "
                "to continue from where this left off."
            )
        else:
            summary += "Some exploration happened but no files were changed yet — safe to just retry."
        return _finalize(summary)
    conversation.append({"role": "assistant", "content": content or ""})
    return _finalize(content)
