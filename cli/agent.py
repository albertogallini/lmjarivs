"""
Coding agent loop — streams tokens, handles tool calls, iterates until done.
Supports Ctrl-C interruption via asyncio.CancelledError.

Context management strategy (in order of preference):
  1. Elide old tool results — permanent, fast, no LLM needed
  2. LLM digest of old rounds — triggered at 70 % of budget
  3. Hard drop oldest messages — last resort
"""
from __future__ import annotations
import asyncio, json, re
from datetime import date
from pathlib import Path

import httpx

from .tools import OPENAI_TOOLS, dispatch, find_venv
from .ui import show_tool_call, show_tool_result, StreamPrinter, console, run_stats_tick_tool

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
    """
    total = _ctx_chars(history)
    i = 1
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
        digest, _ = await _stream_llm(payload)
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
  run_command(cmd)      — PRIMARY tool for all shell work: cat, grep, wc, python, pytest, git …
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
                          Search FIRST, then write code. Max 2 searches per sub-task.
  Avoid read_file/list_files/search_codebase — use run_command instead.
  ALL grep/find searches must target the file being modified, not external modules.

GENERAL WORKFLOW: read-target → plan (output numbered list) → edit_file → verify → done.

⛔ ABSOLUTE RULE — NO NEW FUNCTION DEFS:
  NEVER add a new `def` block anywhere in the file. Not a helper. Not a nested function.
  Not a module-level function. OPTIMIZATION means adding pre-computation INSIDE an existing
  function body, BEFORE its loop. A patch that increases grep -c "^def " is ILLEGAL.
  STEP 4's def-count guard will detect this and you must undo the patch.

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
- ⛔ NEVER add new `def` blocks. No new functions. No new helpers. No nested defs.
  Optimisation = modify EXISTING function bodies only (add pre-computed vars before loops).
- Change ONLY what the task asks. No import reorder, no rename, no new helpers.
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


async def _reload_model(model: str) -> bool:
    """
    Reload the LM Studio model via the `lms` CLI. Works around a known
    mlx-engine bug where the model process crashes under sustained load
    (lmstudio-ai/mlx-engine#157, ml-explore/mlx-lm#1505 — "Slice indices
    must be 32-bit integers") and has to be reloaded from scratch afterward.
    Returns True if the reload appears to have succeeded.
    """
    console.print(f"  [bold yellow]⚠ model crashed — reloading {model}…[/]")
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
    except Exception as e:
        console.print(f"  [dim red]model reload failed: {e}[/]")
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
    return False


async def _stream_llm(payload: dict) -> tuple[str, list[dict] | None]:
    """
    Call LM Studio with stream=True.
    Returns (content_text, tool_calls_list_or_None).
    Retries up to 3 times on 5xx errors (LM Studio internal errors), and
    auto-reloads the model (see _reload_model) if it crashed mid-stream.
    """
    payload = {**payload, "stream": True}
    _timeout = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=10.0)
    last_exc: Exception | None = None

    for _attempt in range(5):
        content_buf = ""
        tool_calls_buf: dict[int, dict] = {}
        printer = StreamPrinter()
        try:
            async with httpx.AsyncClient(timeout=_timeout) as client:
                async with client.stream("POST", LMSTUDIO_URL, json=payload) as resp:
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

                        delta = chunk["choices"][0].get("delta", {})

                        if delta.get("content"):
                            token = delta["content"]
                            printer.write(token)
                            content_buf += token

                        # Some models (e.g. Qwen3 fablevibes) emit <tool_call> XML
                        # inside reasoning_content instead of the tool_calls field.
                        # Collect it silently into content_buf so the XML fallback fires.
                        if delta.get("reasoning_content"):
                            content_buf += delta["reasoning_content"]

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
                            if fn.get("arguments"):
                                buf["function"]["arguments"] += fn["arguments"]
            printer.finish()
            tool_calls = list(tool_calls_buf.values()) if tool_calls_buf else None
            # Return content_buf (includes reasoning_content XML) so XML fallback can parse it.
            # Visible terminal output was already printed by printer.write().
            return content_buf, tool_calls
        except (httpx.HTTPStatusError, RuntimeError) as exc:
            last_exc = exc
            if _attempt >= 4:
                raise
            # RuntimeError (mid-stream crash) and any 5xx/the "no models
            # loaded" 400 all mean the backend is unusable until reloaded —
            # a plain sleep+retry doesn't fix any of these (confirmed: a
            # persistent 500 survived 10 sleep-only retries across ~10 min
            # without recovering). Anything else (e.g. a genuine 4xx client
            # error from a malformed request) isn't recoverable by reloading
            # or retrying — raise immediately.
            if await _model_is_crashed_or_unloaded(exc):
                await _reload_model(payload["model"])
                continue
            raise

    raise last_exc  # type: ignore


# ── file compression helper (used by @mention injection) ─────────────────────

async def compress_file(path: str, content: str, model: str, max_tokens: int) -> str:
    """Summarize a large file so it fits in context."""
    payload = {
        "model": model,
        "temperature": 0.1,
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
    text, _ = await _stream_llm(payload)
    return text or "[compression failed]"


# ── automatic post-write safety check ────────────────────────────────────────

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


# ── main agent loop ───────────────────────────────────────────────────────────

async def run(
    task: str,
    codebase_ctx: str,
    root: Path,
    language: str,
    conversation: list[dict],
    *,
    model: str      = "qwen2.5-coder-7b-instruct",
    max_tokens: int = 8192,
    max_rounds: int = 24,
    context_budget: int = 32000,
) -> str:
    """
    Run the coding agent. Mutates conversation in place.
    Returns the final assistant text.
    Raises asyncio.CancelledError if interrupted (Ctrl-C).
    """
    system = _build_system(codebase_ctx, root, language, context_budget)
    conversation.append({"role": "user", "content": task})
    call_counts: dict[str, int] = {}
    compress_threshold = int(context_budget * 0.70)   # compress at 70 % full
    _empty_search_streak = 0          # consecutive empty grep/find results
    _temp_read_indices: list[int] = [] # conversation indices of file reads done to fix grep syntax
    _file_lines_read: dict[str, int] = {}  # filename → cumulative lines read via sed
    _last_fn_read: tuple[str, int, int] | None = None  # (file, start, end) of last function body read
    _fn_reads_since_patch: int = 0     # consecutive function reads without a patch
    _any_edit_attempted: bool = False  # has edit_file/write_file been CALLED (even if it failed)?
    _any_edit_success: bool = False    # ...and at least one of those calls actually wrote something
    _consecutive_failures: int = 0     # consecutive [error]/[skipped] tool results (any tool)
    _rounds_since_edit_success: int = 0  # rounds elapsed since the last successful edit_file/write_file
    _syntax_error_file: str | None = None  # path currently left mid-syntax-error by a prior edit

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
        text = text or ""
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

        payload = {
            "model": model,
            "messages": history,
            "tools": OPENAI_TOOLS,
            "tool_choice": "auto",
            # Lowered from 0.3: edit_file's whole safety model depends on the
            # model reproducing file content byte-for-byte in old_string —
            # sampling randomness at each token compounds over a multi-line
            # block into frequent copy errors even moments after a fresh
            # read. 0.1 matches the other two _stream_llm call sites in this
            # file (context digest, file compression), which already use it
            # for the same reason: precision over creativity for a coding agent.
            "temperature": 0.1,
            "max_tokens": max_tokens,
        }

        content, tool_calls = await _stream_llm(payload)

        # ── XML fallback ───────────────────────────────────────────────────
        if not tool_calls and content:
            xml = _parse_xml_calls(content)
            if xml:
                tool_calls = [
                    {"id": f"xml_{round_num}_{i}", "type": "function",
                     "function": {"name": n, "arguments": json.dumps(a)}}
                    for i, (n, a) in enumerate(xml)
                ]
                content = None

        # ── TOOL_REQUEST fallback ─────────────────────────────────────────
        if not tool_calls and content:
            treq = _parse_tool_request_calls(content)
            if treq:
                tool_calls = [
                    {"id": f"treq_{round_num}_{i}", "type": "function",
                     "function": {"name": n, "arguments": json.dumps(a)}}
                    for i, (n, a) in enumerate(treq)
                ]
                content = None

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
            if _any_edit_success and content and not is_greeting and not is_not_done:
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
            else:
                should_nudge = (not content or is_greeting or
                                (not is_done and round_num < max_rounds - 2))
            if should_nudge:
                nudge_key = "__nudge__"
                call_counts[nudge_key] = call_counts.get(nudge_key, 0) + 1
                if call_counts[nudge_key] <= _nudge_limit:
                    console.print("  [dim yellow]model stalled — nudging to continue…[/]")
                    conversation.append({"role": "assistant", "content": content or ""})
                    if not content or is_greeting:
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
            if name == "edit_file" and _syntax_error_file == args.get("path", ""):
                result = (
                    f"[BLOCKED: {args.get('path', '')} was left with a syntax error by your last "
                    f"edit, and you have not re-read it since. Your mental model of its content is "
                    f"now stale — guessing at another edit_file call from memory is exactly how this "
                    f"got broken. Read the CURRENT content first: run_command('cat {args.get('path', '')}') "
                    f"or a narrower sed range, THEN call edit_file with old_string copied verbatim "
                    f"from that fresh output.]"
                )
                console.print("  [bold red]edit_file BLOCKED[/] — file has a pending syntax error, read it fresh first")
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
            if call_counts[key] > 3:
                result = f"[skipped: same call already made {call_counts[key]-1}×]"
            else:
                result = dispatch(name, args, root)
                if name in ("edit_file", "write_file") and not (
                        result.startswith("[error") or result.startswith("[skipped")):
                    _any_edit_success = True
                    _rounds_since_edit_success = 0

            if result.startswith("[error") or result.startswith("[skipped"):
                _consecutive_failures += 1
            else:
                _consecutive_failures = 0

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
                # — the model's mental model of the file is fresh again.
                if (is_file_read and _syntax_error_file
                        and _syntax_error_file in cmd
                        and not result.startswith("[error")):
                    _syntax_error_file = None

                if is_search:
                    no_output = "[no output]" in result
                    bad_exit  = "[exit 1]" in result or "[exit 2]" in result
                    if no_output and bad_exit:
                        _empty_search_streak += 1
                        console.print(f"  [dim yellow]empty search ({_empty_search_streak}) — guiding LLM to fix command…[/]")
                        result += (
                            "\n[SYSTEM: The search returned nothing. This almost certainly means "
                            "the command syntax is wrong for macOS BSD grep/find, NOT that the "
                            "pattern is absent from the file. "
                            "Do: run head -40 on the target file to see its actual content, "
                            "identify the correct token to grep for, then re-run with "
                            "grep -En using | (not \\|) for alternation.]"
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
                    _syntax_error_file = written_path if "SYNTAX ERROR" in syntax_result else None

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
            conversation.append({"role": "user", "content":
                "[System: several tool calls in a row have failed or been skipped. "
                "Stop repeating the same approach — it is not working. Either try something "
                "genuinely different (re-read the file fresh with sed first), or if the main "
                "task is already done, stop calling tools and summarise now.]"})

        # ── "already done" hard stop ────────────────────────────────────────
        # Regression: once the real edit already succeeded, the model can
        # keep burning rounds trying to RE-verify it — installing pytest,
        # re-cat'ing the file, retrying edit_file with no args — none of
        # which are [error]/[skipped] often enough in a row to trip the
        # consecutive-failure guard above (successful sed/cat/grep calls
        # reset that counter even though no real progress is happening).
        # Cap how long the model can keep "verifying" after a real success.
        if _any_edit_success:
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
    content, _ = await _stream_llm({
        "model": model, "temperature": 0.3, "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}] + conversation,
    })
    conversation.append({"role": "assistant", "content": content or ""})
    return _finalize(content)
