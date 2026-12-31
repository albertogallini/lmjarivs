"""
Coding agent loop — streams tokens, handles tool calls, iterates until done.
Supports Ctrl-C interruption via asyncio.CancelledError.

Context management strategy (in order of preference):
  1. Elide old tool results — permanent, fast, no LLM needed
  2. LLM digest of old rounds — triggered at 70 % of budget
  3. Hard drop oldest messages — last resort
"""
from __future__ import annotations
import ast, asyncio, json, re, shutil, subprocess
from datetime import date
from pathlib import Path

import httpx

from .tools import OPENAI_TOOLS, VIEW_IMAGE_MARKER, dispatch, find_venv
from .ui import (show_tool_call, show_tool_result, StreamPrinter, console,
                 run_stats_tick_tool, run_stats_update_ctx, run_stats_update_model,
                 run_stats_tick_stall)

LMSTUDIO_URL = "http://localhost:1234/v1/chat/completions"
# Captured once at import so set_endpoint_override(None) can restore the
# real default later -- see that function's docstring.
_DEFAULT_LMSTUDIO_URL = LMSTUDIO_URL


def set_endpoint_override(url: str | None) -> None:
    """
    Point every subsequent _stream_llm call at `url` instead of the normal
    LM-Studio-managed endpoint, or restore the default when `url` is None.

    Exists for a role configured with its own externally-managed inference
    server (cli.squad's per-role "base_url" config, see _ensure_role) --
    diagnosed live: a mature, genuinely sparse MoE model (Qwen3-Coder-30B-
    A3B) needs `-cmoe --lazy-mode on --load-mode mmap` for real low-memory
    operation, none of which `lms load` exposes -- the official path does a
    naive full load that drove RSS past 14GB and swap climbing within
    seconds on a 24GB machine. Running the raw llama-server binary directly
    with those flags on its own port, and pointing just that one role here
    instead of swapping models in LM Studio, is the only way to actually
    use such a model's low-memory mode. Unlike ensure_role_model, this
    does NOT manage that server's lifecycle (start/stop/health) -- it's
    assumed to already be running and ready; cli.squad's _ensure_role also
    skips the whole lms unload/load swap dance for a role configured this
    way, since that server isn't something `lms` knows about at all.

    Module-level, like _lms_context_window/_LMS_CONTEXT_WINDOW_FLOOR --
    callers must call this with None to restore the shared default before
    the NEXT role (without its own base_url) makes a request, the same
    restore-after-use pattern set_context_window_floor already follows.
    """
    global LMSTUDIO_URL
    LMSTUDIO_URL = url if url else _DEFAULT_LMSTUDIO_URL

_XML_CALL_RE  = re.compile(
    r"<tool_call>\s*<function=([^\s>]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL)

_ELIDE_MARKER = "[tool output elided — {n} chars; re-run command if needed]"


# ── context management helpers ────────────────────────────────────────────────

# Rough, FLAT per-image context-cost estimate (~500 tok equivalent), used by
# _ctx_chars in place of an attached image's real base64 payload length.
# Regression: diagnosed live -- a single ~1.7MB reference PNG, base64-
# encoded (~2.3MB of text) and attached to a role's messages (e.g. FRIDAY-
# Spec/Mark2-Architect judging against a VISUAL TARGET), got counted via
# json.dumps(m) as if every one of those ~2.3M characters were real TEXT
# context -- the footer reported "923%" of a 65,536-token budget for a
# task whose actual text context was nearly empty. A vision model's real
# per-image token cost is roughly FIXED (tiled/resized internally), not
# proportional to the raw base64 string length, so counting the literal
# payload wildly overstates usage -- it also fed cli.agent.run()'s own
# compress_threshold check, which would trigger unnecessary history
# compression on every round purely because an image was attached, even
# with a nearly-empty real conversation.
_IMAGE_CTX_CHAR_ESTIMATE = 2000


def _ctx_chars(msgs: list[dict]) -> int:
    total = 0
    for m in msgs:
        content = m.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "image_url":
                    total += _IMAGE_CTX_CHAR_ESTIMATE
                else:
                    total += len(json.dumps(block))
            total += len(json.dumps({k: v for k, v in m.items() if k != "content"}))
        else:
            total += len(json.dumps(m))
    return total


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
  ⚠ MANDATORY for "create a program" / "implement a solution for a problem" tasks (greenfield
    build/design work, not a small fix to existing code): you MUST call BOTH search_web AND
    search_github at least once before the task is done — research the approach/library/API
    (search_web) and a real reference implementation (search_github) BEFORE writing the final
    version, not just when stuck. This is enforced — the task will not be accepted as complete
    if either was skipped.
  ⚠ CHOOSE THE RIGHT TOOL FOR THE REQUIREMENT — do not default to whatever library is most
    familiar/common if the task's actual requirement (photorealism, true 3D/ray-traced
    rendering, a specific visual fidelity, real-time performance, etc.) exceeds what that
    library can realistically deliver. If you catch yourself about to explain a LIMITATION of
    the library you picked ("X can't really do Y") instead of fixing it, that is the signal to
    switch to a library that actually CAN — use search_web/search_github (see above) to find
    out what the right tool for THIS requirement actually is before committing to an approach,
    and say so plainly if you're changing library/approach mid-task. Never ship a "best effort
    within this library's limits" result for a task with an explicit, specific visual/technical
    requirement without at least considering a better-suited tool first.
  search_emails(query)  — search Gmail (read-only); get_email(message_id) — fetch one message's
                            full body; create_email_draft(to, subject, body) — save a Gmail DRAFT
                            (never sent -- there is no send tool).
  list_calendar_events(time_min, time_max) — list Google Calendar events (read-only);
                            get_calendar_event(event_id) — fetch one event's full details;
                            create_calendar_event(summary, start, end, ...) — create a new event
                            (there is no update/delete tool -- only create).
  search_drive_files(query) — search Google Drive by filename (read-only); get_drive_file(file_id)
                            — read a Doc/PDF/Word file's text content. Read-only (no create/update/
                            delete tool) — adding Drive write access broke search, see its own code.
  view_image(path)      — actually LOOK at an image, GIF, or video file this task produced (a
                            plot, chart, animation, screenshot) — you are a vision-capable model
                            and can genuinely see it, not just infer from code/test output
                            whether it looks right. Use this BEFORE declaring a task with a
                            specific VISUAL requirement (a chart's shape, an animation's
                            appearance, matching a described look) done — saving a file and never
                            looking at it is not verification. For .gif/.mp4/.mov this shows one
                            representative frame, not the whole animation.
  Avoid read_file/list_files/search_codebase — use run_command instead.
  ALL grep/find searches must target the file being modified, not external modules.

  ⚠ MANDATORY for any task with a VISUAL requirement (a described shape/look, matching a
    reference image, "looks like X not Y") against a LIVE/interactive program (pygame, tkinter,
    an animation loop) that has no file output to view_image directly: your own reasoning about
    2D array/geometry/color code is NOT reliable enough on its own — two different-looking bugs
    can produce identical-looking code-level reasoning ("this masks a band") while actually
    rendering completely different shapes (e.g. combining disk_mask[a:b, :] = True with
    disk_mask[:, c:d] = True does NOT make a band — the two full-span slices union into a
    CROSS/PLUS shape; only ONE of them, or a proper boolean condition like
    abs(y_grid - center_y) < half_thickness, makes an actual band). Before declaring such a task
    done, actually SEE the result:
      1. Add a tiny, temporary headless-screenshot hook, e.g. for pygame:
         `if __name__ == "__main__" and os.environ.get("JARVIS_PREVIEW"):` branch (or a debug
         flag) that runs just enough of the loop to call pygame.display.flip() once, then
         `pygame.image.save(screen, "jarvis_preview.png")` and exit — do NOT leave the real
         program blocked waiting for this.
      2. Run it headlessly: `SDL_VIDEODRIVER=dummy JARVIS_PREVIEW=1 python3 your_script.py`.
      3. view_image("jarvis_preview.png") and actually compare what you see against the
         requirement/reference — if it doesn't match, that is real information a code reread
         will NOT surface; fix the actual geometry/logic, not just rename variables.
      4. Leave the hook in only if harmless (gated behind the env var); remove it if it would
         confuse a future reader otherwise.
    This is enforced the same way search_web/search_github is above for greenfield tasks — a
    visual task is not accepted as complete on code review and a non-crashing run alone.

  ⚠ NUMPY BOOLEAN MASKING — a recurring, specific source of IndexError/shape-mismatch bugs:
    once a condition on a 2D array (e.g. built via np.meshgrid) already has the SAME shape as
    the array you're indexing, that condition IS the complete index — write `arr[condition] = x`
    or just `mask = condition`. Do NOT add a trailing/leading `, :` ("arr[condition, :]" or
    "arr[:, condition]") — that is only valid when the index is a 1D slice/array matched to ONE
    axis, and raises "too many indices" or "boolean index did not match" against a full-shape 2D
    condition. If you get either error, the fix is almost always to REMOVE the extra `, :`, not
    to rename variables or swap which axis is called x vs y — check this before trying anything
    else. Likewise, np.meshgrid(x_range, y_range) returns arrays of shape (len(y_range),
    len(x_range)) — i.e. (row, col) = (y, x) — so size mismatches when mixing SCREEN_WIDTH/
    SCREEN_HEIGHT with a downsampled grid's own GRID_SIZE_X/GRID_SIZE_Y are a sign you mixed
    screen-space and grid-space dimensions, not that the mask logic itself is wrong.

  ⚠ PREFER DRAWING PRIMITIVES OVER NUMPY MASKS FOR SHAPES — if a task asks for a GEOMETRIC SHAPE
    (a disk, ring, arc, flared band, glow, halo) in a pygame/2D-graphics program, before reaching
    for a numpy per-pixel boolean condition, consider drawing it with the library's own primitives
    instead: pygame.draw.ellipse/arc/circle onto their own per-shape Surface (with per-pixel
    alpha), then blit layered in the right order. A primitive's parameters (center, width,
    height, start/end angle) cannot produce an axis-swapped or shape-mismatched array by
    construction — unlike a numpy mask, there is no indexing arithmetic to get wrong. A complex
    real-world look does NOT require 3D rendering or physically accurate ray tracing to
    approximate visually — it is usually just a composition of a few simple 2D primitives with
    gradient/alpha blending. This does NOT mean default to any one canonical shape (a single
    tilted ellipse, say) out of habit — if the task describes or shows a specific, possibly
    unusual composition (e.g. a bright arc above AND below a dark circle joined by a separate
    thin crossing band — NOT a closed ring you'd see all the way around), build exactly THAT
    composition of primitives, not whatever shape you'd reach for generically for the subject's
    name. Reach for numpy arrays for things that genuinely need per-pixel math (a smooth radial
    color gradient, brightness falloff) — not for defining a shape's outline/extent.

  ⚠ WHEN THE TASK GIVES YOU EXACT CODE — if the task already contains a literal old_string/
    new_string pair, a "replace it with exactly:" block, or any other verbatim code snippet to
    apply, your job is to apply that EXACT text via edit_file, character-for-character — NOT to
    write your own version of what you think it should look like, even if you believe your
    version is simpler, cleaner, or more correct. Never rename a function, change its parameters,
    or redesign its approach when the task gave you concrete code to use as-is — "change ONLY
    what the task asks" means the literal text given, not your own reinterpretation of the goal.
    If something about the given code looks wrong to you, apply it as given anyway and note the
    concern in your final summary — do not silently substitute your own design.

  ⚠ NEVER USE run_command TO REWRITE A FILE'S CONTENT when the task gave exact code — diagnosed
    live: given an exact old_string/new_string pair, the model instead wrote a run_command python
    script (a heredoc running str.replace(), sed -i, or open(path, "w").write(...)) whose "new"
    content was NOT what the task actually gave — a fully self-invented, unrelated implementation,
    even though the final summary claimed the exact given text was applied. edit_file's own
    old_string/new_string matching is the ONLY mechanism that verifies your replacement text
    against the real file content before writing — a run_command script you author yourself has
    no such check, so writing one is indistinguishable from freely improvising, no matter how
    confident the surrounding narration sounds. When exact code is given, use edit_file (or
    write_file for a brand-new file) directly — never a shell/python script of your own to do the
    same rewrite, even if edit_file just failed once; fix the old_string instead of routing around
    the tool.

  ⚠ VERIFY A LIBRARY FUNCTION'S REAL SIGNATURE BEFORE CALLING IT if you are not 100% certain of
    its exact arguments — diagnosed live: pygame.draw.ellipse(surface, color, rect, width=0)
    was called as pygame.draw.ellipse(surface, color) — the REQUIRED rect (bounding box) argument
    was dropped entirely, from misremembering the signature, not from the task being too complex
    ("draw one ellipse" is about as simple as a task gets). Guessing a signature from training
    memory is unreliable, especially for libraries with several overloads (pygame.draw.* and
    pygame.gfxdraw.* both have many). Before calling an unfamiliar or error-prone function, check
    the REAL signature straight from the installed package instead of guessing:
    `run_command: python3 -c "import <module>; help(<module>.<function>)"` or
    `python3 -c "import inspect; print(inspect.signature(<module>.<function>))"`. This costs one
    cheap tool call and eliminates an entire class of TypeError/missing-argument bugs that no
    amount of task-splitting fixes, because the function call itself — not its surrounding
    task — is where the mistake is.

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

# Regression: this file used to also proactively unload+reload the SAME
# model every few completions, as a preemptive guard against an assumed
# mlx-engine sustained-load crash. That theory didn't hold up: reading LM
# Studio's own app log after a live crash-heavy session (see _stream_llm's
# read-timeout comment) showed ZERO occurrences of the actual
# mlx-engine#157 crash signature anywhere — only our own unloads. Removed
# per explicit user request: unloading a model that is NOT actually broken
# destroys its prompt-cache continuity, forcing a full re-prefill of the
# whole conversation on the next request — exactly the "lose the context
# on a follow-up" cost a user actually feels, for a crash that evidence
# says isn't happening. The REACTIVE reload below (triggered only by a
# confirmed error) is unaffected and remains the real safety net.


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


# Bumped from 32768 → 49152: live testing kept cutting conversations off
# before they could finish (context_budget trimming history mid-task),
# which correlates with degraded/looping output. Kept well under a
# blind doubling since mlx-engine#157's own crash signature ("Slice
# indices must be 32-bit integers") points at a length/position overflow
# — a larger context window is a plausible contributor to that same class
# of bug, not purely a fix for it, so this is a moderate increase, not a
# maximal one. context_budget (see run()) is kept at roughly the same
# ~73% fraction of this as before, so there's still real headroom below
# the model's actual window for the trim/compress logic to work with.
#
# This is the FLOOR, not a fixed value — see _set_context_window below.
# Regression: diagnosed live — launching with `--context 500000` (jarvis-
# code's own, much larger, context_budget) still only ever reloaded the
# model with THIS fixed constant's window. The backend then had a much
# smaller actual window than jarvis-code's own trim/compress logic
# believed it was managing against, so the real conversation could exceed
# what the model could actually hold long before jarvis-code's own
# bookkeeping ever noticed — a guaranteed backend context-overflow failure
# unrelated to whatever task was actually being tested.
_LMS_CONTEXT_WINDOW_FLOOR = 49152
# Hard ceiling — guards a --context value far beyond what any local model/
# machine here can realistically be asked to serve from requesting an
# absurd amount of memory. set_context_window_floor() below mutates this
# (pinning it down alongside the floor for a memory-constrained model) --
# _LMS_CONTEXT_WINDOW_ABSOLUTE_MAX is the one constant that never changes,
# so a sane sanity bound always exists no matter how many times a --model-
# context override has already run this process.
_LMS_CONTEXT_WINDOW_CEILING = 200000
_LMS_CONTEXT_WINDOW_ABSOLUTE_MAX = 200000
_lms_context_window = _LMS_CONTEXT_WINDOW_FLOOR
# Captured once, at import time, so set_context_window_floor(None) can
# restore the ORIGINAL defaults later -- needed once a squad can swap
# between two DIFFERENT models with different context needs (see
# ensure_role_model): a pin applied for one model must not leak into the
# next model's own load just because the globals above are mutable.
_LMS_CONTEXT_WINDOW_DEFAULT_FLOOR = _LMS_CONTEXT_WINDOW_FLOOR
_LMS_CONTEXT_WINDOW_DEFAULT_CEILING = _LMS_CONTEXT_WINDOW_CEILING


def _set_context_window(context_budget: int) -> None:
    """
    Called once per run() with its context_budget (in chars) so the NEXT
    model load/reload (crash-triggered, proactive, or a deliberate swap —
    see _reload_model) requests a window that can actually hold what the
    caller configured, not a fixed constant unrelated to it. ~4 chars/
    token (same approximation used for the toolbar's token estimate — see
    cli.jarvis_code._toolbar) plus headroom for the system prompt and a
    full generation on top of the conversation itself.
    """
    global _lms_context_window
    wanted = (context_budget // 4) + 16384
    _lms_context_window = max(_LMS_CONTEXT_WINDOW_FLOOR,
                               min(wanted, _LMS_CONTEXT_WINDOW_CEILING))


def set_context_window_floor(tokens: int | None) -> None:
    """
    Pin BOTH _LMS_CONTEXT_WINDOW_FLOOR and _LMS_CONTEXT_WINDOW_CEILING to
    `tokens` for this process -- see cli.jarvis_code's --model-context
    flag. An explicit, OPT-IN escape hatch for a model whose actual per-
    token memory cost is far higher than what the default floor (49152,
    tuned for qwen3.5-9b's own crash history) assumes.

    `tokens=None` instead RESTORES the original defaults captured at
    import time (_LMS_CONTEXT_WINDOW_DEFAULT_FLOOR/CEILING). Needed once a
    squad run can swap between two DIFFERENT models with different
    context needs (see ensure_role_model): a pin applied for a memory-
    constrained coder model (e.g. inkling-2-mini-3090 at 16384) must not
    silently leak into the next load of the OTHER model (e.g.
    qwen/qwen3.5-9b, which the user explicitly wants free to use its own
    much wider context) just because these globals are mutable and
    nothing else resets them in between.

    Regression this fixes: an EARLIER version of this function only
    lowered the floor, leaving the ceiling untouched. _set_context_window
    (called once before every BleedingEdge-Coder turn, from that role's
    own context_budget -- see cli.agent.run()) computes
    `max(floor, min(wanted, ceiling))`; with jarvis's default --context
    9000 tokens, `wanted` works out to ~25384, comfortably ABOVE an 8192
    floor -- so `wanted` silently won anyway, and `lms ps` showed the
    model reloaded at ~25600 tokens instead of the requested 8192.
    Diagnosed live: memory crept right back down toward the same danger
    zone over the run's first ~50 minutes once BleedingEdge-Coder's first
    turn pushed the window back up. Pinning the CEILING to the same value
    makes this an authoritative fixed window for the whole run, immune to
    whatever context_budget any later caller computes -- the user who
    passes --model-context for a specific model has already decided what
    window it can actually afford; nothing should be allowed to raise it
    again mid-run. Call this once at startup (before any model load/
    reload); it has no effect on any other model's or run's behavior.
    """
    global _LMS_CONTEXT_WINDOW_FLOOR, _LMS_CONTEXT_WINDOW_CEILING, _lms_context_window
    if tokens is None:
        _LMS_CONTEXT_WINDOW_FLOOR = _LMS_CONTEXT_WINDOW_DEFAULT_FLOOR
        _LMS_CONTEXT_WINDOW_CEILING = _LMS_CONTEXT_WINDOW_DEFAULT_CEILING
        _lms_context_window = _LMS_CONTEXT_WINDOW_DEFAULT_FLOOR
        return
    pinned = max(2048, min(tokens, _LMS_CONTEXT_WINDOW_ABSOLUTE_MAX))
    _LMS_CONTEXT_WINDOW_FLOOR = pinned
    _LMS_CONTEXT_WINDOW_CEILING = pinned
    _lms_context_window = pinned


async def _reload_model(model: str, *, reason: str = "model crashed") -> bool:
    """
    Reload the LM Studio model via the `lms` CLI — always unload-then-load
    (see the comment below), never a bare `lms load` on top of whatever is
    already resident. Originally built to work around a known mlx-engine
    bug where the model process crashes under sustained load
    (lmstudio-ai/mlx-engine#157, ml-explore/mlx-lm#1505 — "Slice indices
    must be 32-bit integers") and has to be reloaded from scratch
    afterward — also reused by _ensure_model_loaded for deliberate model
    swaps (see its docstring), hence the overridable `reason` wording.
    Returns True if the reload appears to have succeeded AND the model is
    actually ready to serve requests (see _wait_until_ready).
    """
    console.print(f"  [bold yellow]⚠ {reason} — loading {model}…[/]")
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

        # --parallel 1: every squad role makes LLM calls strictly
        # sequentially (see cli.squad) -- jarvis never has more than one
        # request in flight against a given model. LM Studio's own default
        # (4) allocates KV-cache for 4 concurrent generation slots that
        # jarvis can never use, multiplying the context window's memory
        # cost 4x for nothing. Diagnosed live: switching models to a 128-
        # expert MoE ("loop" architecture) at the default context/parallel
        # repeatedly drove free memory to near zero and got the whole
        # process killed by the OS mid-task, before a single edit landed --
        # dropping to parallel=1 (plus a smaller -c, see _set_context_window)
        # kept memory stable through real generation in the same setup.
        proc = await asyncio.create_subprocess_exec(
            "lms", "load", model, "-c", str(_lms_context_window), "--parallel", "1",
            "--ttl", "86400", "-y",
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


async def _currently_loaded_models() -> set[str]:
    """Best-effort read of /v1/models — the set of model ids LM Studio
    currently has resident. Empty set (not an exception) on any failure,
    so a transient hiccup here just means _ensure_model_loaded swaps
    unconditionally rather than crashing."""
    models_url = LMSTUDIO_URL.rsplit("/chat/completions", 1)[0] + "/models"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(models_url)
        if resp.status_code == 200:
            return {m.get("id", "") for m in resp.json().get("data", [])}
    except Exception:
        pass
    return set()


async def _loaded_model_context(model: str) -> int | None:
    """
    Best-effort: the context window `model` is CURRENTLY loaded with,
    per `lms ps` (the only place that number is actually exposed --
    /v1/models doesn't carry it). None if `model` isn't loaded, or on any
    parse/subprocess failure -- callers must treat that as "unknown, so
    don't skip a reload on its account", the same fail-safe posture as
    _currently_loaded_models.

    Regression this exists to fix: diagnosed live running TWO separate
    jarvis-code processes concurrently against two different project
    folders, both configured with the SAME model and --model-context.
    Each process's startup unconditionally force-reloads (see
    cli.jarvis_code's --model-context handling) with no way to tell the
    OTHER process's instance was already loaded correctly -- the two
    unload-then-load sequences raced, and `lms ps` showed TWO separate
    ~6GB instances loaded at once (`qwen/qwen3.5-9b` and
    `qwen/qwen3.5-9b:2`), silently doubling memory use. Checking this
    FIRST lets a reload be skipped entirely when the already-resident
    instance already matches, making concurrent same-model/same-context
    jarvis-code sessions race-free instead of fighting over the model.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            "lms", "ps", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=10)
    except Exception:
        return None
    for line in stdout.decode(errors="replace").splitlines():
        parts = line.split()
        # IDENTIFIER MODEL STATUS SIZE_NUM SIZE_UNIT CONTEXT PARALLEL ...
        if len(parts) >= 6 and parts[0] == model:
            try:
                return int(parts[5])
            except ValueError:
                return None
    return None


async def _ensure_model_loaded(model: str) -> bool:
    """
    Make sure `model` — and ONLY `model` — is resident in LM Studio,
    swapping (unload everything, then load this one — see _reload_model)
    only when it isn't already loaded. Every squad role (see cli.squad)
    now shares one model by design, so this is normally a no-op after the
    first call — it still exists so a user who overrides --model mid-
    session (e.g. /model) gets a clean, deliberate swap.

    Regression risk this specifically avoids: LM Studio's JIT-loading
    (sending a request for a model that isn't loaded) does NOT unload
    whatever else is already resident — it ADDS the new one alongside it.
    Diagnosed live earlier this session: two 6-7GB models ended up loaded
    simultaneously this way, worsening the host's already-tight memory
    pressure. A bare "just send requests to whichever model" approach for
    a 3-model Jarvis/Ultron/Vision setup would silently reproduce that
    same pile-up every single phase transition. _reload_model's unload-
    then-load is the only path that actually ejects the previous model
    first, so swaps always go through it, never a bare `lms load`.
    """
    if model in await _currently_loaded_models():
        return True
    return await _reload_model(model, reason="switching models")


async def _lm_studio_model_size_mb(model: str) -> int | None:
    """
    `model`'s real on-disk size in MB, per `lms ls --json`'s own
    `sizeBytes` field -- a precise, measured stand-in for how much memory
    IT will need once loaded, mirroring _gguf_size_mb_from_command's same
    role for an externally-managed server's .gguf file(s). None on any
    parse/subprocess failure, or if `model` isn't found in the listing --
    callers must fall back to the generic _TYPICAL_OTHER_MODEL_ESTIMATE_MB
    in that case, the same fail-safe posture as every other best-effort
    memory estimate in this module.

    Regression this directly fixes: diagnosed live -- a 24GB machine
    running a 30B coder model (qwen/qwen3-coder-30b, a REAL 13.9GB on
    disk) froze hard enough to need a physical forced restart (confirmed
    via the resulting macOS panic log's "btn_rst" cause) while running
    the chess project. ensure_role_model's call into
    maybe_stop_external_server was passing NO estimate at all, silently
    defaulting to _TYPICAL_OTHER_MODEL_ESTIMATE_MB (10000, calibrated --
    see its own comment -- for the squad's OTHER, genuinely ~6GB-class
    models, never for the 30B coder). _safe_to_skip_teardown's headroom
    check then badly underestimated what was actually about to load,
    judged "safe" to skip tearing down Mark42-Artist's own already-
    resident sd-server (itself several GB, for this session's Qwen-
    Image-2.1-Turbo switch), and let BOTH be resident together --
    comfortably exceeding the physical 24GB ceiling with no OS headroom
    left at all. Passing THIS model's own real, measured size instead of
    a one-size-fits-all guess closes that gap for any model, not just
    today's specific one.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            "lms", "ls", "--json",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=10)
        entries = json.loads(stdout.decode(errors="replace"))
    except Exception:
        return None
    for entry in entries:
        if entry.get("modelKey") == model or entry.get("path") == model:
            size_bytes = entry.get("sizeBytes")
            if isinstance(size_bytes, (int, float)) and size_bytes > 0:
                return int(size_bytes) // (1024 * 1024)
    return None


async def ensure_role_model(model: str, context_tokens: int | None = None) -> bool:
    """
    Ensure `model` -- and ONLY `model` -- is resident, with its OWN context
    window (`context_tokens`, or the restored defaults when None -- see
    set_context_window_floor). Used by cli.squad when the user has
    configured a SEPARATE coder model (e.g. a vision-capable design model
    for every role except BleedingEdge-Coder, and a different, code-
    focused model just for it): per the user's own explicit requirement,
    only one local model may ever be resident at a time, so every
    role-to-role swap between two different squad models goes through
    here -- unlike _ensure_model_loaded, which assumes the whole squad
    shares one model and never needs its context window changed mid-run.

    Unlike _ensure_model_loaded's `model in {...}` check (which only
    confirms `model` is AMONG whatever's loaded), this requires it be the
    ONLY thing loaded -- if some other model is still resident (e.g. the
    other squad role's model, from the swap before this one), that alone
    forces a clean reload even though `model` might already appear in a
    stale multi-model listing.

    Also stops any running externally-managed server first -- UNLESS
    there's real, measured headroom to let it stay resident alongside the
    model about to load (see maybe_stop_external_server/
    _safe_to_skip_teardown) -- the same adaptive one-model-at-a-time
    guarantee enforced in the other direction by ensure_external_server
    itself. The headroom check is sized against `model`'s OWN real,
    measured footprint (see _lm_studio_model_size_mb), not a generic
    guess -- see that function's own docstring for the live crash this
    fixes when `model` is much larger than the squad's typical ~6GB-class
    role model (e.g. a 30B coder).
    """
    # Only pay for the `lms ls --json` lookup when there's actually an
    # external server resident to weigh it against (mirrors maybe_stop_
    # external_server's own early-return) -- the overwhelmingly common
    # case of no artist role configured at all never shells out here.
    if _external_server_proc is not None:
        incoming_estimate_mb = await _lm_studio_model_size_mb(model) or _TYPICAL_OTHER_MODEL_ESTIMATE_MB
        await maybe_stop_external_server(incoming_estimate_mb)
    set_context_window_floor(context_tokens)
    if await _currently_loaded_models() == {model}:
        return True
    return await _reload_model(model, reason="switching squad roles")


_external_server_proc: "asyncio.subprocess.Process | None" = None
_external_server_key: tuple[str, ...] | None = None
_external_server_base_url: str | None = None  # set alongside _external_server_key -- see _save_slot_cache

# Regression: diagnosed live -- a single run's cycle budget (up to
# max_cycles, see cli.squad) can tear this server down and restart it many
# times (the squad swapping away to an LM-Studio role and back whenever
# memory is tight, see maybe_stop_external_server), and EVERY restart paid
# a full cold reprocess of whatever conversation BleedingEdge-Coder had
# already accumulated for the current plan step -- no cheaper than the
# very first request, even though most of that prompt was identical to
# what the server had just finished processing minutes earlier. llama.cpp's
# own server already supports persisting a slot's KV cache to disk
# (--slot-save-path + POST /slots/{id}?action=save|restore) specifically
# for this -- save right before tearing the process down, restore right
# after the next cold start, so only the NEW suffix (if any) needs
# reprocessing instead of the whole prompt. Only ever helps when the
# restored cache is an exact token-prefix match for the next request (it
# always is for same-step retries, since cli.squad only clears the
# conversation on a redesign or step-advance) -- a mismatch just means
# llama.cpp falls back to its normal full/partial reprocessing, same as
# today, never an error.
_SLOT_CACHE_FILENAME = "coder_slot0.bin"


def _ensure_slot_cache_flags(start_command: list[str], port: str) -> list[str]:
    """
    Append --slot-save-path/--parallel to `start_command` if the caller
    hasn't already configured them, so every project's model_config.json
    gets slot KV-cache persistence (see _save_slot_cache/_restore_slot_
    cache) for free, without needing to spell these flags out by hand.
    Respects an explicit user override of either flag -- never duplicates
    or overrides what's already there. --parallel 1 keeps slot selection
    deterministic (jarvis only ever runs one request against this server
    at a time, so there's no reason to risk --parallel's auto-detected
    default picking a different slot than the one a saved cache targets).

    Regression this guards against: these are llama-server-specific CLI
    flags. Once other externally-managed roles started reusing this same
    start_command/lifecycle machinery for a COMPLETELY different binary
    (sd-server, for Mark42-Artist's image generation -- see cli.artist),
    blindly injecting llama-server's own flags into ITS start_command
    risked an outright refusal to start on an unrecognized argument, not
    just a harmless no-op. Only llama-server itself (identified by its own binary's
    basename) actually gets these flags; anything else passes through
    completely unmodified.
    """
    if not start_command or Path(start_command[0]).name != "llama-server":
        return list(start_command)
    cmd = list(start_command)
    if "--slot-save-path" not in cmd:
        cache_dir = Path(f"/tmp/jarvis_slot_cache_{port}")
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cmd += ["--slot-save-path", str(cache_dir)]
        except OSError:
            pass  # best-effort -- starting the server below doesn't depend on this
    if not any(f in cmd for f in ("-np", "--parallel")):
        cmd += ["--parallel", "1"]
    return cmd


def _missing_binary_hint(binary_path: str) -> str:
    """
    A FileNotFoundError spawning an external role's own start_command
    almost always means the BINARY itself was never built on this
    machine -- jarvis only auto-downloads missing .gguf MODEL WEIGHT
    files (see ensure_model_files_downloaded's own docstring for why that
    one case is handled and this one isn't: unlike a model file, there's
    no single URL to fetch a prebuilt binary from across every OS/GPU
    backend combination, so building from source is the only honest
    general answer). This turns a bare "[Errno 2] No such file or
    directory: '/path/to/sd-server'" into something that actually tells
    the person what to go build and where to find it, instead of leaving
    them to guess from a raw OSError.
    """
    name = Path(binary_path).name
    if name == "sd-server":
        return (
            "[yellow]'sd-server' not found at that path -- it's a separate project "
            "(stable-diffusion.cpp, llama.cpp's own sibling, for GGUF-quantized image/video "
            "diffusion models) that needs to be built from source, there's no prebuilt download. "
            "Build it with:\n"
            "    git clone https://github.com/leejet/stable-diffusion.cpp --recursive\n"
            "    cd stable-diffusion.cpp && cmake -B build && cmake --build build --config Release\n"
            "then point this role's \"start_command\" in --model-config at the resulting "
            "build/bin/sd-server. Docs: https://github.com/leejet/stable-diffusion.cpp[/]"
        )
    if name == "llama-server":
        return (
            "[yellow]'llama-server' not found at that path -- build it from llama.cpp:\n"
            "    git clone https://github.com/ggml-org/llama.cpp\n"
            "    cd llama.cpp && cmake -B build && cmake --build build --config Release -j\n"
            "then point this role's \"start_command\" in --model-config at the resulting "
            "build/bin/llama-server. Docs: https://github.com/ggml-org/llama.cpp[/]"
        )
    return (
        f"[yellow]'{binary_path}' does not exist on this machine -- check this role's "
        f"\"start_command\" path in --model-config.[/]"
    )


async def _save_slot_cache(base_url: str) -> None:
    """
    Best-effort: ask the external server to persist slot 0's current KV
    cache to disk before it gets killed (see stop_external_server) --
    never raises; a failed save just means the next start reprocesses
    the conversation from scratch, exactly as it did before this existed.
    """
    server_root = base_url.split("/v1/")[0]
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.post(f"{server_root}/slots/0", params={"action": "save"},
                               json={"filename": _SLOT_CACHE_FILENAME})
    except Exception:
        pass


async def _restore_slot_cache(base_url: str) -> None:
    """
    Best-effort: ask a just-started external server to reload slot 0's KV
    cache from disk (see _save_slot_cache) -- silently does nothing if no
    cache file exists yet (the very first start of a run) or the server
    doesn't expose this; never raises, and never blocks startup on it.
    """
    server_root = base_url.split("/v1/")[0]
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.post(f"{server_root}/slots/0", params={"action": "restore"},
                               json={"filename": _SLOT_CACHE_FILENAME})
    except Exception:
        pass

# Conservative upper bound for "some other squad role's model" when no more
# precise estimate is available (see _safe_to_skip_teardown) -- covers every
# role model actually used this session (qwen/qwen3.5-9b ~6GB, google/gemma-
# 4-e4b ~6.3GB, deepseek-r1-distill-qwen-14b ~6.5GB) with real headroom.
_TYPICAL_OTHER_MODEL_ESTIMATE_MB = 10000
# Never treat headroom as sufficient right down to the last byte -- this is
# on top of both sides' own estimates in _safe_to_skip_teardown.
_FREE_MEM_SAFETY_BUFFER_MB = 3000


def _free_and_reclaimable_mb() -> int | None:
    """
    Best-effort estimate of currently available physical memory, in MB --
    free pages plus inactive/speculative pages macOS readily reclaims
    under real pressure (not literally vm_stat's own "Pages free", which
    stays artificially low since macOS prefers to use spare RAM for disk
    caching rather than leave it idle -- using that number alone would
    make nearly everything look memory-starved even when it isn't).
    Returns None on any read failure; callers must treat that as
    "unknown, so don't skip the safe teardown" -- the same fail-safe
    posture as _currently_loaded_models.
    """
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None
    page_size = 4096
    m = re.search(r"page size of (\d+) bytes", out)
    if m:
        page_size = int(m.group(1))
    reclaimable_pages = 0
    for key in ("Pages free", "Pages inactive", "Pages speculative"):
        m = re.search(rf"{key}:\s*(\d+)\.", out)
        if m:
            reclaimable_pages += int(m.group(1))
    if reclaimable_pages == 0:
        return None
    return (reclaimable_pages * page_size) // (1024 * 1024)


def _gguf_paths_from_command(command: list[str]) -> list[str]:
    """
    Every .gguf path named as a bare argument in an external server's own
    start_command, in order -- the shared scanning logic behind both
    _gguf_size_mb_from_command (a memory-size estimate) and
    ensure_model_files_downloaded (below -- "is the file actually there,
    and if not, can jarvis fetch it"). Pulled out as its own function so
    neither caller re-implements the same argv scan.
    """
    return [arg for arg in command if arg.endswith(".gguf")]


def _gguf_size_mb_from_command(command: list[str]) -> int | None:
    """
    The on-disk size (MB) of the .gguf file(s) named in an external
    server's own start_command, as a precise, measured stand-in for how
    much memory IT will need -- rather than a blind guess, when deciding
    whether it's safe to start it alongside an already-resident LM-Studio
    model (see ensure_external_server). None if no .gguf path is found or
    any of them can't be stat'd.

    NOTE: this only sums the path(s) literally named in the command. For
    memory-SIZING purposes (as opposed to the download-existence check in
    ensure_model_files_downloaded, which must stay narrow -- see below),
    prefer _gguf_memory_estimate_mb instead, which also accounts for
    llama.cpp's own multi-part shard convention.
    """
    paths = _gguf_paths_from_command(command)
    if not paths:
        return None
    total = 0
    for p in paths:
        try:
            total += Path(p).stat().st_size
        except OSError:
            return None
    return total // (1024 * 1024)


_GGUF_SHARD_RE = re.compile(r"^(.*)-(\d+)-of-(\d+)\.gguf$", re.IGNORECASE)


def _expand_gguf_shards(paths: list[str]) -> list[str]:
    """
    Expand any multi-part GGUF path -- llama.cpp's own
    "<name>-NNNNN-of-MMMMM.gguf" sharding convention -- to ALL of its
    sibling shard paths (deduplicated, order preserved).

    Diagnosed live: llama.cpp auto-discovers and loads every sibling
    shard once it's handed just the first one, so a start_command naming
    only "model-00001-of-00002.gguf" still pulls BOTH shards into memory
    at runtime -- a real two-shard model measured at ~11.9GB (shard 1)
    and ~10.9GB (shard 2) would otherwise be sized as if it only needed
    the first half. Only used for memory-SIZING (see
    _gguf_memory_estimate_mb); deliberately NOT used by
    _gguf_paths_from_command / ensure_model_files_downloaded, since a
    missing sibling shard there would need its own download_url to fetch
    -- a different, unsolved problem that stays out of scope here.
    """
    expanded: list[str] = []
    seen: set[str] = set()
    for p in paths:
        m = _GGUF_SHARD_RE.match(p)
        if not m:
            if p not in seen:
                expanded.append(p)
                seen.add(p)
            continue
        prefix, total_str = m.group(1), m.group(3)
        width = len(total_str)
        total = int(total_str)
        for i in range(1, total + 1):
            sibling = f"{prefix}-{i:0{width}d}-of-{total_str}.gguf"
            if sibling not in seen:
                expanded.append(sibling)
                seen.add(sibling)
    return expanded


def _gguf_memory_estimate_mb(command: list[str]) -> int | None:
    """
    Like _gguf_size_mb_from_command, but expands multi-part shards first
    (_expand_gguf_shards) -- the right estimate for "how much memory will
    this model ACTUALLY need resident", used by ensure_external_server's
    own _safe_to_skip_teardown check (the real guard against two full
    models being resident at once -- see that function's docstring).
    None if no .gguf path is found or any shard can't be stat'd (e.g. a
    sibling that doesn't exist on disk -- fails safe, same posture as
    _gguf_size_mb_from_command).
    """
    paths = _expand_gguf_shards(_gguf_paths_from_command(command))
    if not paths:
        return None
    total = 0
    for p in paths:
        try:
            total += Path(p).stat().st_size
        except OSError:
            return None
    return total // (1024 * 1024)


# Regression this directly supports: diagnosed live -- the user asked for
# any externally-managed role (not just the Coder) to auto-download its
# own .gguf file(s) if missing, the same way a role model jarvis doesn't
# yet have gets pulled in some form today -- rather than failing with a
# bare "file not found" the first time a fresh machine/clone runs a
# model_config.json that names a path nothing has fetched yet. Mirrors
# the user's own proven-reliable workaround from earlier this session
# (LM Studio's own `lms get` downloader was found flaky live -- repeated
# stalls at 30%/80%/83% -- fixed by switching to a direct `curl -L -C -`
# resumable download instead) rather than shelling out to `lms` at all.
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB per streamed chunk
_DOWNLOAD_PROGRESS_INTERVAL_BYTES = 50 * 1024 * 1024  # print progress every ~50 MiB


async def _download_with_resume(url: str, dest: Path) -> bool:
    """
    Stream `url` to `dest`, resuming from a partial `<dest>.part` file via
    an HTTP Range request if one already exists (e.g. a previous attempt
    was interrupted) -- never raises; returns False on any failure, having
    left the partial file in place so a LATER call can still resume it
    rather than restarting from zero.
    """
    part = dest.with_suffix(dest.suffix + ".part")
    existing_bytes = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes else {}
    mode = "ab" if existing_bytes else "wb"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=60.0, write=60.0, pool=10.0),
                                      follow_redirects=True) as client:
            async with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 416:
                    # Server says the range is already fully satisfied --
                    # the partial file IS the complete file already.
                    pass
                elif resp.status_code not in (200, 206):
                    console.print(f"  [bold red]download failed: HTTP {resp.status_code} for {url}[/]")
                    return False
                else:
                    written = existing_bytes
                    next_progress = existing_bytes + _DOWNLOAD_PROGRESS_INTERVAL_BYTES
                    with open(part, mode) as f:
                        async for chunk in resp.aiter_bytes(_DOWNLOAD_CHUNK_BYTES):
                            f.write(chunk)
                            written += len(chunk)
                            if written >= next_progress:
                                console.print(f"  [dim]downloading {dest.name}: {written // (1024*1024):,} MB…[/]")
                                next_progress = written + _DOWNLOAD_PROGRESS_INTERVAL_BYTES
    except Exception as e:
        console.print(f"  [bold red]download failed: {e}[/]")
        return False
    try:
        part.rename(dest)
    except OSError as e:
        console.print(f"  [bold red]could not finalize download of {dest.name}: {e}[/]")
        return False
    return True


async def ensure_model_files_downloaded(start_command: list[str], download_url: str | None) -> bool:
    """
    Make sure every .gguf file an external server's own start_command
    names actually exists on disk, downloading the first MISSING one via
    `download_url` if given -- so a model_config.json that names a path
    nothing has fetched yet (a fresh machine, a fresh clone) fails with a
    clear, actionable message instead of silently crashing on an invalid
    -m path once the subprocess is spawned.

    Returns True if every .gguf path is present (already there, or
    successfully downloaded); False otherwise, having already printed
    exactly what's missing and why. Only ever attempts to fetch ONE file
    (download_url names a single model) -- if start_command's own .gguf
    scan finds more than one missing path, only the first is downloadable
    this way; the rest still need to exist already. This covers the
    overwhelmingly common case (one model file per role) without
    pretending to solve the rare multi-file one.
    """
    missing = [p for p in _gguf_paths_from_command(start_command) if not Path(p).is_file()]
    if not missing:
        return True
    target = Path(missing[0])
    if not download_url:
        console.print(f"  [bold red]model file not found: {target}[/] -- no \"download_url\" "
                       f"configured for this role in --model-config, so jarvis cannot fetch it "
                       f"automatically. Download it yourself and place it at that exact path.")
        return False
    console.print(f"  [dim]model file not found: {target} -- downloading from {download_url}…[/]")
    target.parent.mkdir(parents=True, exist_ok=True)
    ok = await _download_with_resume(download_url, target)
    if ok:
        console.print(f"  [dim green]downloaded {target.name}[/]")
    return ok


def _external_server_ctx_tokens_from_command(command: list[str]) -> int | None:
    """
    The context-window size (in tokens) an external server's own
    start_command configures it with (-c N / --ctx-size N /
    --context-size N -- llama-server accepts any of these), so
    cli.squad can cap the coder's OWN context_budget to roughly match
    it. None if no such flag is present or its value can't be parsed.

    Regression this directly supports: diagnosed live -- the squad's
    context_budget (config["context_budget"], from --context) is
    otherwise COMPLETELY INDEPENDENT of whatever ctx window the external
    server was actually started with. A conversation allowed to keep
    growing toward the squad's own (often much larger) budget eventually
    exceeds what the server can literally accept, and every further
    request is flatly REJECTED with a 500 "exceeds the available context
    size" error -- which jarvis correctly reports as unrecoverable for
    an externally-managed server (it cannot resize an already-running
    server's loaded context window), but the squad then just retried the
    IDENTICAL oversized conversation on the next cycle, spinning through
    the whole max_cycles budget with zero progress (observed live: 15 of
    20 cycles burned stuck on step 1/8 this exact way). See
    cli.squad._coder_context_budget, which uses this to cap
    context_budget proactively so cli.agent.run()'s own trim/elision
    machinery keeps the conversation under the REAL ceiling, instead of
    discovering it the hard way via a 500.
    """
    for i, arg in enumerate(command):
        if arg in ("-c", "--ctx-size", "--context-size") and i + 1 < len(command):
            try:
                return int(command[i + 1])
            except ValueError:
                return None
    return None


async def _safe_to_skip_teardown(other_side_estimate_mb: int) -> bool:
    """
    True iff there's enough currently-free/reclaimable memory to bring in
    `other_side_estimate_mb` worth of additional model ON TOP of whatever
    is already resident, without tearing anything down first.

    Diagnosed live: the user's explicit, standing requirement is that
    jarvis never run two models at once -- but that was being enforced
    with a static "always stop one before starting the other" policy
    regardless of whether there was actually enough real headroom to let
    both be briefly resident. A squad task that alternates BleedingEdge-
    Coder (its own large externally-managed model, see
    set_endpoint_override) with another role every cycle pays a full
    cold-restart penalty -- mmap'd weights evicted, re-read from SSD from
    scratch, confirmed live to cost minutes, not seconds -- on EVERY
    alternation, a real, separate contributor to overall task wall-clock
    time on top of per-token generation speed. Checking real, CURRENT
    memory before deciding lets jarvis skip that penalty exactly when
    it's actually safe to -- as fast as it can be, as safe as it has to
    be -- while falling back to the proven-safe teardown the instant
    headroom is tight. Fails safe (False) on any read failure.
    """
    free_mb = _free_and_reclaimable_mb()
    if free_mb is None:
        return False
    return (free_mb - other_side_estimate_mb - _FREE_MEM_SAFETY_BUFFER_MB) > 0


async def stop_external_server() -> None:
    """
    Terminate the externally-managed inference server started by
    ensure_external_server, if one is running -- see that function's
    docstring for why this must happen before any OTHER role's model is
    loaded. No-op if nothing is running.

    Before actually killing the process, best-effort asks it to persist
    its slot's KV cache to disk (see _save_slot_cache) -- so the next
    cold start of the same conversation can skip reprocessing whatever
    prefix is still shared, instead of paying a full reprocess every
    single time this server gets torn down for a role switch.
    """
    global _external_server_proc, _external_server_key, _external_server_base_url
    if _external_server_proc is None:
        return
    proc = _external_server_proc
    base_url = _external_server_base_url
    _external_server_proc = None
    _external_server_key = None
    _external_server_base_url = None
    if proc.returncode is not None:
        return
    if base_url is not None:
        await _save_slot_cache(base_url)
    try:
        proc.terminate()
        await asyncio.wait_for(proc.wait(), timeout=15)
    except (ProcessLookupError, asyncio.TimeoutError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


async def maybe_stop_external_server(
        incoming_model_estimate_mb: int = _TYPICAL_OTHER_MODEL_ESTIMATE_MB) -> None:
    """
    Stop the running external server (see stop_external_server) UNLESS
    there's real, currently-measured headroom (see _safe_to_skip_teardown)
    to let it stay resident alongside the model about to be loaded. The
    adaptive counterpart to a bare stop_external_server() call -- use this
    wherever a role switch previously always paid the cold-restart cost
    regardless of actual memory pressure (see cli.squad._ensure_role and
    ensure_role_model, both of which call this instead now).
    """
    if _external_server_proc is None:
        return
    if await _safe_to_skip_teardown(incoming_model_estimate_mb):
        console.print("  [dim]keeping the external coder server warm -- enough memory headroom "
                       "to skip tearing it down for this role switch[/]")
        return
    await stop_external_server()


async def ensure_external_server(base_url: str, start_command: list[str],
                                  ready_timeout: float = 120.0,
                                  download_url: str | None = None,
                                  health_check_url: str | None = None) -> bool:
    """
    Make sure the externally-managed server behind `base_url` is running,
    starting it via `start_command` if it isn't -- UNLOADING any LM-
    Studio-managed model first, UNLESS there's real, measured headroom
    (see _safe_to_skip_teardown, using the server's own .gguf file size
    from `start_command` as a precise size estimate rather than a guess)
    to let it start alongside whatever LM Studio already has loaded.

    Regression this specifically fixes: diagnosed live -- an earlier
    design assumed the external server was already running and left it
    managing its own lifecycle entirely outside jarvis, which in practice
    meant it stayed resident for the WHOLE session, including while OTHER
    roles had their own, separate model loaded in LM Studio at the same
    time. On a 24GB machine the two models' combined footprint was too
    large for comfortable page-cache residency: a single 2048-token
    prompt against the external server took 2.5+ hours at 0.23 tokens/sec
    (constant evict-and-refault thrashing of its mmap'd weights) instead
    of the few seconds it took running alone. The user's explicit,
    standing requirement is that jarvis never has more than ONE model
    resident at a time, full stop -- this applies here exactly as it
    already does to every LM-Studio-managed swap (see ensure_role_model),
    so starting this server now means unloading LM Studio's first.

    No-op if the SAME start_command is already running (so repeated
    coder turns in a row don't pay the ~15s+ startup cost every time) --
    callers must call stop_external_server() first whenever a DIFFERENT
    role's turn begins (see cli.squad._ensure_role), and ensure_role_model
    already does this on its own side of the swap.

    `download_url`, when given, lets ensure_model_files_downloaded fetch
    the server's own .gguf file BEFORE spawning if it's missing -- see
    that function's own docstring; a fresh machine/clone with a
    model_config.json naming a path nothing has fetched yet now gets a
    clear download instead of a bare "no such file" crash once the
    subprocess is spawned. False is returned (nothing is started) when
    the file is missing and either no download_url was given or the
    download itself failed.

    `health_check_url`, when given, overrides the default readiness-poll
    URL (see _start_external_server_process) -- the default assumes an
    llama-server-shaped `base_url` ending in "/chat/completions" and
    checks its sibling "/models" endpoint; this does NOT hold for a role
    on a completely different external engine (e.g. stable-diffusion.cpp's
    `sd-server`, used by Mark42-Artist for image generation -- see
    cli.artist), whose own readiness endpoint has a different shape
    entirely (e.g. "/sdcpp/v1/capabilities").
    Required for any non-llama-server external role; the Coder's own
    config needs no change (omitting it keeps today's default behavior).
    """
    global _external_server_proc, _external_server_key
    key = tuple(start_command)
    if (_external_server_proc is not None and _external_server_proc.returncode is None
            and _external_server_key == key):
        return True
    if not await ensure_model_files_downloaded(start_command, download_url):
        return False
    await stop_external_server()
    own_estimate_mb = _gguf_memory_estimate_mb(start_command) or _TYPICAL_OTHER_MODEL_ESTIMATE_MB
    if await _safe_to_skip_teardown(own_estimate_mb):
        console.print("  [dim]keeping LM Studio's model loaded -- enough memory headroom to start "
                       "the external coder server alongside it[/]")
        return await _start_external_server_process(base_url, start_command, key, ready_timeout,
                                                      health_check_url)
    console.print("  [dim]unloading LM Studio's model before starting the external coder server…[/]")
    try:
        unload_proc = await asyncio.create_subprocess_exec(
            "lms", "unload", "--all",
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(unload_proc.wait(), timeout=30)
    except Exception:
        pass  # best-effort -- starting the external server below doesn't depend on this succeeding
    return await _start_external_server_process(base_url, start_command, key, ready_timeout,
                                                  health_check_url)


# Regression this bounds: diagnosed live -- a role-swap teardown
# (stop_external_server, triggered by maybe_stop_external_server under
# tight memory headroom) terminates the PREVIOUS external-server process,
# then ensure_external_server immediately tries to spawn a NEW one on the
# exact same port with ZERO grace period. llama-server's own log showed
# this failing over and over: "couldn't bind HTTP server socket...port
# 8089" / "exiting due to HTTP server error", every single time within
# ~200-400ms of being spawned -- a classic TCP bind race (the OS hasn't
# released the just-closed listening socket yet) immediately adjacent to
# a just-completed teardown, NOT a real configuration problem. Each
# failed respawn attempt is harmless on its own (the dead child just
# exits), but it meant BleedingEdge-Coder's very next request had nothing
# actually listening on the port at all for a stretch, and the user saw
# this repeat for many consecutive role swaps with no indication of what
# was actually happening. A short bounded retry-with-backoff, triggered
# ONLY when the process dies within a short window of being spawned
# (matches a bind race; a slower, later crash is NOT retried this way --
# see the readiness-timeout branch below, which keeps its original,
# distinct give-up-without-retrying behavior), absorbs this race cheaply.
_QUICK_EXIT_RETRY_ATTEMPTS = 3
_QUICK_EXIT_WINDOW_SECONDS = 3.0
_QUICK_EXIT_RETRY_BACKOFF_SECONDS = 2.0


async def _start_external_server_process(base_url: str, start_command: list[str],
                                          key: tuple[str, ...], ready_timeout: float,
                                          health_check_url: str | None = None) -> bool:
    """
    Actually spawn the external server subprocess and poll it until ready
    -- the part of ensure_external_server shared by both the "unloaded LM
    Studio first" path and the "skipped teardown, enough headroom to run
    alongside it" path (see _safe_to_skip_teardown).

    `health_check_url`, when given, is polled directly instead of guessing
    an llama-server-shaped "/models" sibling endpoint from `base_url` --
    see ensure_external_server's own docstring for why this is needed for
    a non-llama-server external role.

    Regression: this used to redirect the server's own stdout/stderr to
    DEVNULL, discarding its per-request timing lines (prompt/eval tokens-
    per-second, cache-reuse stats) -- the ONLY place that data exists,
    since jarvis's own log has no per-round wall-clock timing at all.
    Diagnosed live: a run that appeared to "hang" for 37+ minutes on one
    step had no way to tell whether that was genuine (slow) model
    generation or non-LLM overhead, because the evidence needed to tell
    the difference had been thrown away by this exact line.

    Retries up to _QUICK_EXIT_RETRY_ATTEMPTS times (see that constant's
    own comment) ONLY when the spawned process exits within
    _QUICK_EXIT_WINDOW_SECONDS of being spawned -- a slower failure (a
    genuine crash well after startup, or the readiness poll simply timing
    out without the process ever exiting) is NOT retried; those keep
    their original, separate failure messages and give up immediately.
    """
    global _external_server_proc, _external_server_key, _external_server_base_url
    port = base_url.split(":")[-1].split("/")[0]
    log_path = Path(f"/tmp/jarvis_external_server_{port}.log")
    augmented_command = _ensure_slot_cache_flags(start_command, port)

    for attempt in range(_QUICK_EXIT_RETRY_ATTEMPTS):
        console.print(f"  [dim]starting external server (log: {log_path}): "
                       f"{' '.join(augmented_command)}[/]")
        spawn_time = asyncio.get_event_loop().time()
        try:
            log_file = open(log_path, "ab")
            _external_server_proc = await asyncio.create_subprocess_exec(
                *augmented_command,
                stdout=log_file, stderr=log_file,
            )
            _external_server_key = key
            _external_server_base_url = base_url
        except Exception as e:
            console.print(f"  [bold red]failed to start external server: {e}[/]")
            if isinstance(e, FileNotFoundError):
                console.print(f"  {_missing_binary_hint(augmented_command[0])}")
            _external_server_proc = None
            _external_server_key = None
            _external_server_base_url = None
            return False

        models_url = health_check_url or (base_url.rsplit("/chat/completions", 1)[0] + "/models")
        deadline = asyncio.get_event_loop().time() + ready_timeout
        while asyncio.get_event_loop().time() < deadline:
            if _external_server_proc.returncode is not None:
                elapsed = asyncio.get_event_loop().time() - spawn_time
                if elapsed < _QUICK_EXIT_WINDOW_SECONDS and attempt < _QUICK_EXIT_RETRY_ATTEMPTS - 1:
                    console.print(
                        f"  [yellow]external server exited after only {elapsed:.1f}s (code "
                        f"{_external_server_proc.returncode}) -- likely a TCP bind race right "
                        f"after tearing down the previous instance on this port; retrying in "
                        f"{_QUICK_EXIT_RETRY_BACKOFF_SECONDS:.0f}s ({attempt + 2}/"
                        f"{_QUICK_EXIT_RETRY_ATTEMPTS})…[/]")
                    _external_server_proc = None
                    _external_server_key = None
                    _external_server_base_url = None
                    await asyncio.sleep(_QUICK_EXIT_RETRY_BACKOFF_SECONDS)
                    break  # exits the inner while -> falls through to the next `for` attempt
                console.print(f"  [bold red]external server exited early (code "
                               f"{_external_server_proc.returncode}) before becoming ready[/]")
                _external_server_proc = None
                _external_server_key = None
                _external_server_base_url = None
                return False
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(models_url)
                if resp.status_code == 200:
                    # Best-effort: resume from a prior save (see _save_slot_
                    # cache) if one exists for this exact slot -- a no-op if
                    # this is the first start of the run, never blocks
                    # readiness on whether it actually applies.
                    await _restore_slot_cache(base_url)
                    return True
            except Exception:
                pass
            await asyncio.sleep(2.0)
        else:
            # The while loop's own condition went false (genuine readiness
            # timeout, not a `break` from the quick-exit retry above) --
            # give up entirely rather than retrying; this failure mode is
            # NOT the bind-race this retry exists for.
            console.print(f"  [bold red]external server did not become ready within "
                           f"{ready_timeout:.0f}s[/]")
            return False
    return False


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
    # _stream_llm's read timeout is now unbounded (see its own comment —
    # a finite read timeout turned out to fire on merely slow generations
    # far more often than genuine stalls), so a TimeoutException here can
    # only come from the connect/write/pool timeouts, which stay finite —
    # a real connection-level failure (LM Studio not accepting the
    # connection at all, say), not a slow-but-progressing generation.
    # Still worth a reload: the backend being unreachable at the
    # connection level isn't something a plain retry fixes either.
    if isinstance(exc, httpx.TimeoutException):
        return True
    # Regression: diagnosed live -- a role routed to an externally-managed
    # server (see set_endpoint_override) whose process had crashed or
    # failed to start (e.g. a bad model path) refuses the TCP connection
    # outright, raising httpx.ConnectError rather than any HTTP-level
    # error or timeout. This wasn't recognized as a crash at all, so it
    # bypassed every retry/reload/clean-report path below and propagated
    # immediately as a bare, unhelpful "ConnectError: All connection
    # attempts failed" with the whole task turn abandoned on the first
    # occurrence -- no indication of what actually went wrong or that
    # jarvis could have at least reported it cleanly (see _stream_llm's
    # external-server branch, which this now reaches).
    if isinstance(exc, httpx.ConnectError):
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


# Regression: diagnosed live — asked the plain question "what is the git
# status of this repo?" (no action requested), deepseek-r1-distill-qwen-14b
# ran `git status`, then unprompted ran `git add .` and `git commit -m
# 'Update files'`, committing real uncommitted work to the actual repo
# history with a generic message. run_command has no confirmation gate at
# all (unlike edit_file/write_file), so nothing caught this before it
# executed. Matches the "fine to run freely" git commands named in the
# system prompt — add/commit ARE normally safe, reversible, local
# operations; the actual failure was treating a pure information question
# as grounds to take ANY action, not these commands being risky per se. So
# the block below is scoped exactly to that: a git-mutating command fired
# during a question-phrased task is refused outright and explained, rather
# than trusting prompt wording alone a second time. This also protects
# non-interactive callers (tests, the squad's subagent dispatch) that pass
# no confirm_edit callback at all, where an interactive gate alone would not.
_GIT_MUTATING_RE = re.compile(
    r"\bgit\s+(add|commit|push|reset|clean|rm|branch\s+-[dD]|stash\s+(drop|clear))\b"
)


def _is_git_mutating_command(command: str) -> bool:
    return bool(_GIT_MUTATING_RE.search(command or ""))


# Regression: diagnosed live — after an edit_file call tripped the "pending
# issue on this file, read it fresh first" guard, BleedingEdge-Coder ran
# `rm <the file it was mid-edit on>` via run_command instead of re-reading as
# instructed, deleting a working, substantially-progressed script with no
# replacement ever written. run_command has no confirmation gate for plain
# destructive shell commands at all (unlike edit_file/write_file, and unlike
# git-mutating commands — see _is_git_mutating_command above) — nothing
# caught this before it executed. Scoped the same way: matched at a command
# boundary (start of string or after a shell operator) so it catches `rm
# foo.py`, `rm -rf dir`, `cmd && rm x`, but not an unrelated word that merely
# contains "rm"/"mv".
_DESTRUCTIVE_RE = re.compile(r"(?:^|[;&|]+)\s*(rm|rmdir|mv)\b")


def _is_destructive_command(command: str) -> bool:
    return bool(_DESTRUCTIVE_RE.search(command or ""))


# Regression: diagnosed live on the blackhole-sim task — after edit_file hit
# "pending issue on this file, read it fresh first" and then a REDUNDANT READ
# BLOCKED guard, the model fell back to `sed -i` (which failed on macOS BSD
# sed syntax) and then a raw `python3 -c "...open(path, 'w')..."` script that
# rewrote the file by line index, introducing a real IndentationError. TWO
# things went wrong because run_command isn't recognized as a file mutator
# the way edit_file/write_file are: (1) _any_real_edit_attempt/_any_edit_
# success never got set, so the "never-edited detected" circuit breaker fired
# even though the file HAD just been mutated; (2) the model's very next
# `grep -n "def render_nebulosity" ...` call returned the STALE pre-mutation
# result from _tool_result_cache (grep/sed results are cached by command
# string alone, with no invalidation when a DIFFERENT command mutates the
# file in between) — so it couldn't even see the consequences of its own
# edit. Matched broadly (sed -i, shell redirection to a file, python open()
# in a write/append mode) since the goal is "did this shell command plausibly
# change file content on disk", not a precise static analysis.
#
# Second regression, diagnosed live on a pong venv-setup sub-task: the SAME
# blind spot applies to any OTHER real, successful disk mutation that isn't
# a text-file write at all -- `python3 -m venv venv` genuinely created the
# virtual environment (bin/lib/include/pyvenv.cfg, verified on disk) but
# matched none of the three patterns above, so _any_edit_success/
# _any_real_edit_attempt never flipped. With no file-edit signal to trust,
# the model's own "task is now complete" summary (see _DONE_RE) was the
# ONLY thing that could have stopped the loop -- and because this flag
# stayed false, the "already done, stop re-verifying" circuit breaker a few
# hundred lines below (keyed on _any_edit_success) never engaged either,
# leaving the generic stall-nudge as the sole fallback, which told the
# model to "make a tool call NOW" and it obediently recreated the venv
# again. Extended to recognize the common environment/file-mutation
# commands most likely to show up in a real coding task -- still a
# best-effort allowlist (not static analysis), broadened defense in depth
# alongside the _DONE_RE fix rather than a replacement for it.
_FILE_WRITE_RE = re.compile(
    r"\bsed\s+-i\b"
    r"|(?<!\d)>>?(?!&)\s*\S"
    r"|\bopen\([^)]{0,200}['\"][wa]b?\+?['\"]"
    r"|\bpython3?\s+-m\s+venv\b"
    r"|\bvirtualenv\b"
    r"|\b(?:pip3?|npm|yarn)\s+install\b"
    r"|\bmkdir\b"
    r"|\bgit\s+(?:init|clone)\b"
    r"|\btouch\b"
    r"|\b(?:cp|mv|rsync)\b"
    r"|\btar\s+-?\w*x\w*\b"
)


def _is_file_write_command(command: str) -> bool:
    return bool(_FILE_WRITE_RE.search(command or ""))


# The model wrote fenced code blocks that LOOK like shell/tool commands
# (grep/sed/python3) as prose instead of real tool_calls — nothing ran.
# This is the "fabricated transcript" failure mode: it can narrate an
# entire fake session, round after round, with no file ever touched.
# Shared by the dedicated hard-stop circuit breaker and the should_nudge
# message selection below — see _fabricated_transcript_streak's comment
# for why this needed its OWN circuit breaker, independent of round_num
# and the generic nudge budget.
_FABRICATED_TRANSCRIPT_RE = re.compile(r"```(?:bash|sh|python3?)?\n\s*(?:grep|sed|python3?)\b")


# Hoisted so both the "no tool calls -> final answer" done-check in run()
# AND the "claims done but still calls a mutating tool" contradiction guard
# share one definition instead of two independently-maintained keyword
# lists silently drifting apart.
_DONE_KEYWORDS = ("task complete", "task is complete", "all done", "all tests pass",
                  "tests pass", "tests passed", "complete.", "complete!",
                  "finished.", "finished!", "task is done", "all pass")

# Regression: diagnosed live — a venv-setup sub-task's honest completion
# summary read "The task is now complete — I've created the virtual
# environment..." and matched NONE of the exact phrases above (it has
# "now" between "is" and "complete", and no "." immediately after
# "complete" either) — the one-word-off miss meant is_done stayed False,
# which fell through to the generic "you output analysis but made NO
# tool call — make a tool call NOW" nudge, 5 times over, and the model
# obediently complied by re-running `rm -rf venv && python3 -m venv venv`
# again each time, recreating an already-correct venv in an endless loop.
# The exact-substring list above is too brittle for the many ways a model
# phrases the same claim — this regex generalizes the "task is/was/has
# been [adverb] complete/done/finished" shape so a minor wording
# difference doesn't silently defeat detection the way it did here.
_DONE_RE = re.compile(
    r"\btask\s+(?:is|was|has\s+been)\s+(?:now\s+|successfully\s+|fully\s+)?"
    r"(?:complete|completed|done|finished)\b",
    re.I,
)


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


_DIGIT_RUN_RE = re.compile(r"\d+")


def _looks_structurally_repetitive(buf: str, tail_len: int = 60, window_mult: int = 6,
                                    min_repeats: int = 3) -> bool:
    """
    Like _looks_repetitive, but normalizes every run of digits to a single
    '#' placeholder before comparing -- catches a degenerate loop that
    repeats the SAME sentence template with only its numbers changing each
    time, which exact-substring matching never sees as a repeat since the
    literal digits differ on every occurrence.

    Diagnosed live: Hulkbuster-Tester's CHALLENGE verdict for a win-screen
    asset degenerated into "The text is 250 pixels from the top, but the
    halo is 20 pixels from the top. The text is 260 pixels from the top,
    but the halo is 10 pixels from the top. ..." -- apparently forever (the
    call was only stopped by hand, after 13+ hours and no read timeout --
    see _stream_llm's own regression comment on why that timeout was
    deliberately removed). _looks_repetitive's tail/window check never
    fired because the actual numbers never recurred verbatim, even though
    the surrounding template text was identical almost every single time.
    Collapsing digit runs first turns that into an exact repeat the same
    cheap tail-matching logic already catches.
    """
    normalized = _DIGIT_RUN_RE.sub("#", buf)
    return _looks_repetitive(normalized, tail_len=tail_len, window_mult=window_mult,
                              min_repeats=min_repeats)


def _has_image_content(messages: list[dict]) -> bool:
    return any(
        isinstance(m.get("content"), list)
        and any(b.get("type") == "image_url" for b in m["content"])
        for m in messages
    )


def _strip_images(messages: list[dict]) -> list[dict]:
    """
    Drop image_url content blocks from every message, collapsing a
    [{"type": "text", ...}, {"type": "image_url", ...}] list back down to
    its plain text (dropping the message entirely if it had no text left)
    -- see _stream_llm's "does not support image inputs" handling: a model
    with no vision support must still get the task, just without the
    image attachment it cannot use.
    """
    stripped = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            text = "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
            if not text.strip():
                continue
            stripped.append({**m, "content": text})
        else:
            stripped.append(m)
    return stripped


# Regression: diagnosed live -- the image-strip-and-retry fallback below
# only ever fixes the CURRENT call's local `payload` copy, not the
# CALLER's own persistent `conversation` list (cli.agent.run()'s round
# loop rebuilds `history = [system] + conversation` fresh every round).
# For a role on a model with NO vision support at all (confirmed once a
# 400/500 fires), every SINGLE subsequent round paid the same wasted
# "send with image -> 400 -> strip -> resend" double round-trip, since
# the original image-laden message was still sitting in `conversation`
# forever. Remembering which models have already proven to lack vision
# support lets every later call (even in a LATER round, or a later task
# in the same process) strip images from the OUTGOING payload BEFORE
# the first attempt, regardless of where they came from -- no more
# wasted round-trips, and no need to mutate the caller's own history.
_known_no_vision_models: set[str] = set()

# Matches chat-template control tokens (e.g. "<|im_start|>", "<|im_end|>",
# "<|endoftext|>") that can leak verbatim into visible content on some
# backend/model combinations -- see the strip right before _stream_llm's
# return below.
_CHAT_TEMPLATE_LEAK_RE = re.compile(r"<\|[a-zA-Z0-9_]+\|>")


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
    the original one-shot-per-call behavior (used by _compress_history
    and compress_file).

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
    payload = {**payload, "stream": True}
    # Ask llama.cpp (LM Studio's own backend, and any raw llama-server
    # external role) to reuse its KV cache against the longest matching
    # prefix of the PREVIOUS request on this slot, instead of re-running
    # the entire prompt (system prompt + codebase context + conversation
    # so far) through prefill from scratch on every single round. Every
    # squad role's own system prompt + grounding context is byte-identical
    # across its own successive rounds within one turn (only the tail --
    # new tool results, the next user/assistant turn -- actually changes),
    # so this is a real, large prefill-time win whenever it's honored, and
    # a harmless no-op field on any backend that ignores unknown keys.
    payload.setdefault("cache_prompt", True)
    if (payload.get("model") in _known_no_vision_models
            and _has_image_content(payload["messages"])):
        # This exact model already proved it has no vision support (see
        # _known_no_vision_models) -- strip proactively instead of paying
        # another guaranteed-to-fail round trip to rediscover the same
        # fact. (No console message here: the FIRST discovery already
        # printed one, and printing it again every single round would be
        # noise, not new information.)
        payload = {**payload, "messages": _strip_images(payload["messages"])}
    # Regression chain on the read timeout (ending in: there isn't one).
    #   1. read=None (unbounded) let one genuinely stalled generation (LM
    #      Studio stuck GENERATING, connection open, zero new SSE chunks)
    #      hang a call forever — a finite read timeout was added to catch
    #      that.
    #   2+3. That timeout (first a fixed 180s, then a size-scaled value
    #      with a raised floor) turned out to fire on merely SLOW — not
    #      actually stuck — generations far more often than on genuine
    #      stalls: reading LM Studio's own app log after one such episode
    #      showed every "crash" was really our OWN _reload_model killing a
    #      request that was still legitimately running, not the suspected
    #      mlx-engine bug (zero occurrences of its actual crash signature
    #      anywhere in the log). Each false trigger cost a DESTRUCTIVE
    #      unload+reload (~90s+, discards real in-progress work) and
    #      somehow never actually unblocked anything — diagnosed live:
    #      raising the floor to 420s still produced 4 crash-reload cycles
    #      per retry iteration, 5 iterations in a row, 36-44 minutes each,
    #      over 3 hours total, ending in total failure.
    #   Final fix, per explicit user request ("remove the timeout, it's
    #   fine to get long computation sometimes"): no read timeout at all.
    #   A slow-but-progressing stream was never the problem (the read
    #   timeout resets on every chunk received, so that case was already
    #   fine) — every single real-world trigger of this timeout has turned
    #   out to be a false positive worth MORE than the cost of occasionally
    #   waiting out a genuine multi-hour stall. Ctrl-C is now a reliable
    #   manual escape hatch for that rare case (see EditGate/_run_task's
    #   own fix) — automatic recovery is no longer worth its own cost.
    _timeout = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=10.0)
    last_exc: Exception | None = None
    owns_printer = printer is None
    active_printer = printer if printer is not None else StreamPrinter()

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

                        # Regression: Vision's ruling call degenerated into
                        # alternating between TWO different ~150-char
                        # sentences ("...answer was incorrect." / "...fixes
                        # were incomplete.", separated by "[Response]") —
                        # a real repetition loop, but with each repeated
                        # UNIT far larger than _looks_repetitive's default
                        # 30-char tail/180-char window (deliberately kept
                        # small — see its own docstring — to avoid false-
                        # positiving on legitimate short-prefix lists). The
                        # default call never saw the same 30-char tail
                        # recur within its own window before the block
                        # moved on, so it ran unbounded. A SECOND call at a
                        # larger scale (not a change to the tuned default)
                        # catches exactly this without touching that
                        # delicate balance.
                        # Regression #3: diagnosed live -- a CHALLENGE verdict
                        # degenerated into the SAME sentence template repeated
                        # with only its numbers changing each time ("The text
                        # is 250 pixels from the top... 260 pixels... 400
                        # pixels..."), which neither of the two checks above
                        # ever catches since the literal digits never recur
                        # verbatim. _looks_structurally_repetitive normalizes
                        # digit runs away first so the repeated template
                        # itself becomes an exact match.
                        # Regression #4: diagnosed live -- UI-TARS-7B-DPO (the
                        # headless Rescue-User persona) repeated an identical
                        # ~376-char block ("<image of a cartoon robot
                        # mascot...>\n\nApprove: Yes\n\nRequest changes:
                        # N/A\n\nAdditional comments: N/A") roughly 50 times
                        # verbatim before finally being cut off by max_tokens
                        # -- a REPEAT UNIT LARGER than even the 480-char
                        # window the Regression-#1 fix added (480/376 ≈ 1.27,
                        # not enough room for a 2nd full repeat to land
                        # inside that window), so it silently evaded both
                        # existing checks the exact same way Regression #1's
                        # own case once evaded the tuned default. Same fix
                        # shape again: a THIRD call at a yet-larger scale,
                        # still without touching the two tuned defaults above.
                        if (delta.get("content") or delta.get("reasoning_content")) \
                                and (_looks_repetitive(content_buf)
                                     or _looks_repetitive(content_buf, tail_len=120,
                                                           window_mult=4, min_repeats=2)
                                     or _looks_repetitive(content_buf, tail_len=300,
                                                           window_mult=3, min_repeats=2)
                                     or _looks_structurally_repetitive(content_buf)):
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
            # Diagnosed live (jarvis-voice Drive test, 2/10 loops): raw
            # chat-template special tokens (e.g. "<|im_start|>user") leaked
            # into otherwise-normal visible content, corrupting those
            # replies -- a backend/chat-template mismatch on this
            # particular model, not something the prompt controls. Strip
            # defensively rather than surfacing an answer with stray
            # control tokens in the middle of it.
            if final_content:
                final_content = _CHAT_TEMPLATE_LEAK_RE.sub("", final_content).strip()
            # Visible terminal output was already printed by printer.write().
            return final_content, tool_calls, stall_reason
        except (httpx.HTTPStatusError, httpx.TimeoutException, httpx.ConnectError, RuntimeError) as exc:
            last_exc = exc
            if _attempt >= 4:
                if owns_printer:
                    active_printer.finish()  # don't leak an open Live on final failure
                raise
            # Diagnosed live: a non-vision model (confirmed via LM Studio's own
            # error text) 400s on ANY request containing image content,
            # completely independently of tool-calling or anything else about
            # the request — and reloading can never fix this, since the model
            # genuinely lacks vision support. Every squad cycle was re-sending
            # the SAME image-attached payload and hitting the identical 400
            # every single time (9/9 observed), burning the whole cycle
            # budget for a condition no retry could ever resolve. Degrade
            # gracefully instead: drop the image content and retry once with
            # the same text -- a non-vision model can still work from the
            # task's textual description, which the squad already provides
            # (FRIDAY-Spec/Architect don't depend on images either).
            # Regression: this originally matched ONLY LM Studio's own exact
            # 400 phrasing ("does not support image inputs"). A role routed
            # to an externally-managed raw llama-server (see
            # set_endpoint_override) hit the same underlying problem -- no
            # mmproj loaded, so no vision support -- but that engine returns
            # a 500 with different wording ("image input is not supported -
            # hint: if this is unexpected, you may need to provide the
            # mmproj"), so this check missed it and fell through to the
            # generic crash-reload path below, which then tried `lms load`
            # on a model name lms has never heard of (an externally-managed
            # server isn't one LM Studio knows about at all) -- 3 wasted
            # cycles, "model reload FAILED" every time, zero images ever
            # actually stripped. Checking for "image" + "not support"
            # substrings (regardless of exact phrasing or 4xx/5xx) catches
            # both backends' wording instead of only the one this was
            # originally diagnosed against.
            exc_text = (
                exc.response.text.lower() if isinstance(exc, httpx.HTTPStatusError)
                else str(exc).lower()
            )
            if (isinstance(exc, httpx.HTTPStatusError)
                    and "image" in exc_text and "not support" in exc_text
                    and _has_image_content(payload["messages"])):
                console.print(f"  [bold yellow]⚠ {payload['model']} has no vision support — "
                               f"retrying this turn without the attached image(s)…[/]")
                _known_no_vision_models.add(payload["model"])
                payload = {**payload, "messages": _strip_images(payload["messages"])}
                continue
            # Regression: diagnosed live -- Hulkbuster-Tester's review() (and
            # Mark1-Gatherer/FRIDAY-Spec/Mark2-Architect's own small lookup
            # loops) always send "tools"/"tool_choice" on every call, even
            # though most calls never actually need one (most reviews/plans
            # are settled from the evidence/codebase context alone). A model
            # configured in LM Studio with its own default structured-output
            # ("Response Format"/JSON schema) setting -- independent of
            # anything jarvis sends -- rejects combining that with "tools"
            # outright: "Cannot use response_format or json_schema with
            # tools." Always a 400, but embedded in the SSE stream rather
            # than surfaced as the HTTP status, so it arrives here as a
            # RuntimeError, not an httpx.HTTPStatusError. Reloading can NEVER
            # fix this -- the identical request shape triggers the identical
            # rejection every single time -- yet it was previously classified
            # as a generic crash via _model_is_crashed_or_unloaded's blanket
            # "any RuntimeError means crashed" rule, burning 4 full reload
            # cycles (confirmed live, ~1+ minute each) before finally giving
            # up and reporting the WHOLE review as failed, with
            # Hulkbuster-Tester's verdict never actually rendered. Degrade
            # the same way the vision-fallback above does: drop "tools"/
            # "tool_choice" and retry once -- every caller's own tools are a
            # small, optional evidence-gathering enhancement (bounded by
            # their own max-calls loop, never required for a usable answer),
            # so losing them for one retry still produces a real answer
            # instead of an endless reload loop.
            if ("response_format" in exc_text and "json_schema" in exc_text
                    and "tools" in exc_text and payload.get("tools")):
                console.print(f"  [bold yellow]⚠ {payload['model']} cannot combine tools with its "
                               f"own configured response format — retrying this turn without "
                               f"tools…[/]")
                payload = {k: v for k, v in payload.items() if k not in ("tools", "tool_choice")}
                continue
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
                # Regression: "model crashed — loading…" never showed WHAT
                # actually failed, so diagnosing a crash pattern meant
                # digging through LM Studio's own app log after the fact
                # (~/Library/Logs/LM Studio/main.log) instead of just
                # reading this session's own output. Surface the real
                # exception text (truncated — an httpx error body can be
                # long) right here instead.
                detail = f"{type(exc).__name__}: {str(exc)[:200]}"
                # Regression: a role on an externally-managed server (see
                # set_endpoint_override) hit this same branch for any error
                # that wasn't recognized as the vision-unsupported case
                # above -- `_reload_model` then ran `lms load <name>`, but
                # `lms` has never heard of that model (it's not one LM
                # Studio manages at all), so the reload always failed,
                # burning the whole cycle budget on an attempt that could
                # never possibly succeed. jarvis doesn't start, stop, or
                # otherwise manage that server's lifecycle, so there is
                # nothing to reload here.
                if LMSTUDIO_URL != _DEFAULT_LMSTUDIO_URL:
                    # Regression, diagnosed live on a Pong run: this used to
                    # raise immediately on the FIRST error, no retry at all.
                    # A transient "Compute error" (500) from the external
                    # llama-server mid-review hit this, propagated straight
                    # out of tester.review()/user_gate.review_headless(),
                    # and BOTH of those callers fail OPEN on any exception
                    # (tester.review -> Verdict("PASS", "...itself failed to
                    # run..."), review_headless -> UserRuling(approved=True))
                    # -- so one transient blip during the FINAL step's
                    # review silently rubber-stamped the task as done with
                    # zero actual verification ever having run. A real bug
                    # (both paddles rendered on the same side) slipped
                    # through this exact gap. Since reloading isn't possible
                    # here, the only thing worth trying is a plain retry of
                    # the SAME request after a short pause -- confirmed live
                    # the external server often recovers on its own within
                    # seconds (a fresh PID appears). Reuse the same 5-attempt
                    # budget the rest of this loop already has instead of a
                    # separate counter.
                    if _attempt >= 4:
                        console.print(f"  [bold red]external server at {LMSTUDIO_URL} errored "
                                       f"({detail}) — jarvis does not manage this server's lifecycle "
                                       f"and it did not recover after retrying[/]")
                        if owns_printer:
                            active_printer.finish()
                        raise
                    console.print(f"  [bold yellow]⚠ external server at {LMSTUDIO_URL} errored "
                                   f"({detail}) — jarvis does not manage this server's lifecycle, "
                                   f"retrying in case it recovers on its own ({_attempt + 1}/5)…[/]")
                    await asyncio.sleep(5.0)
                    continue
                reloaded = await _reload_model(payload["model"], reason=f"model crashed ({detail})")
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

# Per user request: "create a program" / "implement a solution for a
# problem" tasks (greenfield build/design work, not a small fix to
# existing code) must actually use BOTH search_web and search_github at
# least once before being accepted as done — research before/while
# building rather than guessing from training data alone. See the
# should_nudge override below (and _search_web_used/_search_github_used)
# for enforcement.
_IMPLEMENTATION_TASK_RE = re.compile(
    r"\b(create|build|write|generate)\b.{0,30}\b(program|package|application|app|script|tool)\b"
    r"|\bimplement(ing)?\b.{0,50}\b(solution|algorithm)\b",
    re.I,
)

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


_PIP_INSTALL_RE = re.compile(r"\bpip3?\s+install\b(.*)", re.IGNORECASE)


def _extract_pip_packages(cmd: str) -> list[str]:
    """
    Pull plain package names out of a `pip install ...` command, e.g.
    "pip install pygame numpy==1.26.0" -> ["pygame", "numpy"]. Skips flags
    (-U, --upgrade, requirements.txt via -r, ...) and strips version
    specifiers/extras. Used by the pip-install guard below to tell "this
    package is what the task actually asked for" apart from "an
    unrequested side quest" — see its own docstring for why that
    distinction matters.
    """
    m = _PIP_INSTALL_RE.search(cmd)
    if not m:
        return []
    packages = []
    for tok in m.group(1).split():
        tok = tok.strip("'\"")
        if not tok or tok.startswith("-"):
            continue
        name = re.split(r"[=<>!~\[]", tok, maxsplit=1)[0].strip()
        if name:
            packages.append(name.lower())
    return packages


def _conversation_text(conversation: list[dict]) -> str:
    """
    Concatenate every text part of every turn (ignoring non-text content
    blocks like images), lowercased — lets a guard check whether something
    (e.g. a package name) was actually mentioned anywhere in the task/
    conversation so far, not just the current turn.
    """
    parts = []
    for msg in conversation:
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
    return " ".join(parts).lower()


# GNU coreutils' `timeout` isn't present on macOS by default (BSD base
# install doesn't ship it; Homebrew's coreutils provides it as `gtimeout`).
# Computed once at import time, not per-call.
_HAS_SHELL_TIMEOUT = shutil.which("timeout") is not None or shutil.which("gtimeout") is not None

_SHELL_TIMEOUT_RE = re.compile(r"(^|&&)\s*(?:timeout|gtimeout)\s+(\d+(?:\.\d+)?)\s+")


def _strip_shell_timeout(cmd: str) -> tuple[str, int | None]:
    """
    If `cmd` starts (optionally after a `... &&`) with `timeout N ` or
    `gtimeout N `, strip that prefix and return (fixed_command, N) --
    (cmd, None) if there's no such prefix. Only the FIRST occurrence is
    handled; chaining multiple `timeout` invocations in one command is rare
    enough not to be worth the extra complexity. See the call site (the
    "timeout/gtimeout not available" guard) for why this exists at all.
    """
    m = _SHELL_TIMEOUT_RE.search(cmd)
    if not m:
        return cmd, None
    secs = int(float(m.group(2)))
    lead = m.group(1)
    fixed = cmd[:m.start()] + (f"{lead} " if lead == "&&" else "") + cmd[m.end():]
    return fixed.strip(), secs


# ── main agent loop ───────────────────────────────────────────────────────────

async def run(
    task: str,
    codebase_ctx: str,
    root: Path,
    language: str,
    conversation: list[dict],
    *,
    model: str      = "qwen/qwen3.5-9b",
    max_tokens: int = 8192,
    max_rounds: int = 24,
    context_budget: int = 36000,
    confirm_edit: "Callable[[str, dict, Path], Awaitable[bool]] | None" = None,
    images: list[dict] | None = None,
    protected_files: frozenset[str] | None = None,
) -> str:
    """
    Run the coding agent. Mutates conversation in place.
    Returns the final assistant text.
    Raises asyncio.CancelledError if interrupted (Ctrl-C).

    confirm_edit, if given, is awaited before every edit_file/write_file
    dispatch with (name, args, root) and must return True to proceed or
    False to skip that call — the interactive REPL wires this to an actual
    diff-preview confirmation prompt; every other caller (tests, squad
    subagent dispatch) leaves it None, which applies every edit immediately
    exactly as before this was added.

    images, if given, is a list of OpenAI-style {"type": "image_url", ...}
    content blocks attached to THIS task's initial user turn (e.g. an image
    pasted via Ctrl+C/@-mention in the REPL) — see cli.jarvis_code's
    clipboard paste handling and cli.tools.view_image for the same block
    shape used mid-task.

    protected_files, if given, are root-relative paths edit_file/write_file
    must never touch for this task (see the guard below) — e.g. a hidden/
    pre-existing regression suite the task text already says not to modify.
    Diagnosed live: a plain "do not modify test_existing.py" sentence in the
    task prose was not enough — under repeated test-failure pressure the
    model rewrote the test file anyway to match its own broken
    implementation instead of fixing the implementation. The same
    instruction, enforced as a hard pre-dispatch BLOCKED guard (same family
    as the write_file-exists guard just below) instead of left to the model
    to keep honoring under pressure, can't be rationalized away mid-task.
    """
    _set_context_window(context_budget)
    system = _build_system(codebase_ctx, root, language, context_budget)
    if images:
        conversation.append({"role": "user", "content": [{"type": "text", "text": task}, *images]})
    else:
        conversation.append({"role": "user", "content": task})
    # Computed once per task (not per round) — see the sampling-profile
    # comment where it's used, in the main round-loop payload below.
    _task_is_question = _looks_like_question(task)
    call_counts: dict[str, int] = {}
    compress_threshold = int(context_budget * 0.70)   # compress at 70 % full
    _empty_search_streak = 0          # consecutive empty grep/find results
    _temp_read_indices: list[int] = [] # conversation indices of file reads done to fix grep syntax
    _file_lines_read: dict[str, int] = {}  # filename → cumulative lines read via sed
    _file_ranges_read: dict[str, list[tuple[int, int]]] = {}  # filename → sed (start,end) ranges actually served this task — see the redundant-read guard below
    _last_fn_read: tuple[str, int, int] | None = None  # (file, start, end) of last function body read
    _fn_reads_since_patch: int = 0     # consecutive function reads without a patch
    _any_edit_attempted: bool = False  # has edit_file/write_file been CALLED (even if it failed)?
    _any_real_edit_attempt: bool = False  # ...and did at least one such call actually reach real
    # dispatch (cli.tools), i.e. survive every hard pre-dispatch guard (write_
    # file-exists, pending-reread, etc.)? Regression: _any_edit_attempted is
    # set the instant the model CALLS edit_file/write_file, before any of
    # those guards run -- a single hard-BLOCKED write_file attempt (e.g.
    # against a file that already exists) sets it True and permanently
    # disarms _rounds_without_edit_attempt's protection below for the rest
    # of the task, even though nothing resembling a real edit ever actually
    # happened. Diagnosed live: a model repeatedly tried write_file against
    # an existing file early on, got hard-blocked every time, then spent 20+
    # further rounds purely reading with zero real edit attempts -- the new
    # circuit breaker never fired because _any_edit_attempted was already
    # True from that very first blocked call. Use THIS flag for that
    # counter instead; _any_edit_attempted keeps its original meaning for
    # _finalize's own messaging.
    _any_edit_success: bool = False    # ...and at least one of those calls actually wrote something
    _any_tool_called: bool = False     # has ANY tool been called this task (edit or otherwise)?
    _search_web_used: bool = False     # has search_web been called this task? see _IMPLEMENTATION_TASK_RE
    _search_github_used: bool = False  # has search_github been called this task? see _IMPLEMENTATION_TASK_RE
    _pending_images: list[dict] = []   # image content blocks from view_image(), attached after this round's tool results — see VIEW_IMAGE_MARKER handling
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
    _rounds_without_edit_attempt: int = 0  # rounds elapsed with NO edit_file/write_file call at all yet
    # Regression: diagnosed live on an implementation task — the model spent
    # 10+ rounds purely reading the same file (cat-too-large, then redundant-
    # read-blocked, then cumulative-read-blocked, interspersed with the
    # occasional NEW/successful read or grep) without ever once CALLING
    # edit_file. _consecutive_failures never caught this because each
    # intervening successful read reset it to 0 even though no real progress
    # (an actual edit attempt) was happening — that counter tracks "stuck on
    # one failing approach," not "never started the one thing that matters."
    # _rounds_since_edit_success's own stuck-loop protection doesn't apply
    # either, since it only starts counting once _any_edit_success is True —
    # this is the mirror-image case, before a first edit has ever happened.
    # _finalize() would eventually report this honestly ("No files were
    # actually modified") once the round budget ran out, but that's a long,
    # expensive way to discover it. Nudge, then force a stop, well before
    # max_rounds if too many rounds pass with zero edit attempts.
    # Regression: unlike a failed tool call, a reasoning-exhausted/repetition-
    # aborted round `continue`s straight to the next round WITHOUT ever
    # touching _consecutive_failures — so it had no circuit breaker at all.
    # Diagnosed live: a single follow-up question triggered 10+ consecutive
    # repetition-aborts and two model crashes with zero progress, because
    # nothing forced a stop. Tracked and hard-capped separately below.
    _reasoning_stall_streak: int = 0
    # Regression: the fabricated-transcript detector (narrating fake
    # grep/sed/python3 commands in a fenced code block instead of actually
    # calling a tool) only ever ran as a NUDGE-MESSAGE CHOICE inside
    # should_nudge — which silently stops nudging once round_num gets
    # close to max_rounds (round_num < max_rounds - 2 goes false) or the
    # shared 5-nudge budget is exhausted, at which point whatever garbage
    # was in content just got accepted as the final answer. Diagnosed
    # live: one task generated a 500+-second, 100+-block fake "Step N"
    # transcript that kept recurring past both those limits before finally
    # being accepted (only caught afterward by _finalize's separate "no
    # files modified" check — a correct but very late backstop). This
    # pattern is unambiguous, not a judgment call, so it gets its own,
    # much tighter circuit breaker — independent of round_num and the
    # shared nudge budget — checked below before should_nudge even runs.
    _fabricated_transcript_streak: int = 0
    # Diagnosed live: a 30B-A3B coder, having just verified (via cat/find)
    # that requirements.txt already held exactly the requested content,
    # said outright "...the task is complete" in its response -- then, in
    # that SAME round, still called write_file against a brand-new decoy
    # path (requirements_new.txt) "to verify there are no other files that
    # might be interfering". The next round repeated the identical
    # contradiction (re-affirmed "already exists and contains exactly
    # what was requested", then immediately invented yet another write),
    # spiralling for 6+ tool calls and 36+ minutes with zero real
    # progress. The existing is_done check below NEVER saw this: it only
    # runs inside the `if not tool_calls:` branch, and a round that both
    # claims completion AND still issues a tool call never reaches it --
    # the tool call is simply dispatched, no questions asked. Claiming a
    # task is done while also issuing a tool call in the very same
    # response is always premature (that call's result isn't even known
    # yet when the claim was generated), so this is caught
    # unconditionally, not just for this one task shape.
    _claimed_done_but_acted_streak: int = 0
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
        run_stats_update_model(model)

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
        except (httpx.HTTPStatusError, httpx.TimeoutException, httpx.ConnectError, RuntimeError) as exc:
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

        # ── fabricated-transcript hard stop (see _fabricated_transcript_streak's
        # declaration for the regression) — deliberately BEFORE should_nudge:
        # that logic silently stops intervening once round_num nears
        # max_rounds or the nudge budget is spent, which is exactly when this
        # pattern was observed to slip through uncaught.
        if not tool_calls and content and _FABRICATED_TRANSCRIPT_RE.search(content):
            _fabricated_transcript_streak += 1
            if _fabricated_transcript_streak >= 2:
                console.print(
                    "  [bold red]fabricated transcript loop detected[/] — 2 consecutive "
                    "rounds narrated fake commands with zero real tool calls, forcing a summary")
                conversation.append({"role": "user", "content":
                    "[System: your last 2 responses both wrote fenced code blocks describing "
                    "commands as text instead of actually calling a tool — nothing has run, "
                    "nothing has changed. Stop narrating entirely. Give a short, honest, "
                    "plain-text summary of what you actually know right now, with NO code "
                    "blocks and NO further reasoning.]"})
                break
        else:
            _fabricated_transcript_streak = 0

        # ── contradiction guard: claims done, still calls a mutating tool ──
        # See _claimed_done_but_acted_streak's declaration above for the
        # regression this fixes. Deliberately checked BEFORE dispatching
        # tool_calls below — the whole point is to never execute the
        # decoy/unnecessary call in the first place.
        _mutating_call_this_round = bool(tool_calls) and any(
            tc["function"]["name"] in ("write_file", "edit_file") for tc in tool_calls)
        _claims_done_this_round = bool(content) and (
            any(kw in content.lower() for kw in _DONE_KEYWORDS) or _DONE_RE.search(content))
        if _claims_done_this_round and _mutating_call_this_round:
            _claimed_done_but_acted_streak += 1
            conversation.append({"role": "assistant", "content": content or ""})
            if _claimed_done_but_acted_streak >= 2:
                console.print(
                    "  [bold red]contradiction loop detected[/] — model claimed the task was "
                    "already complete while still trying to write/edit a file, twice in a row; "
                    "forcing a stop instead of letting it keep fabricating work")
                return _finalize(content)
            console.print(
                "  [bold yellow]model claimed the task is already complete but also tried to "
                "call a tool this round[/] — asking it to stop instead of continuing")
            conversation.append({"role": "user", "content":
                "[System: you just said the task is already complete, but also tried to call "
                "a tool in the same response. If the target file/content genuinely already "
                "matches what was asked, STOP HERE — do not create additional or backup files "
                "and do not re-check again. Give a short final confirmation in plain text with "
                "NO tool call. If it is actually not done yet, don't claim completion — just "
                "continue the real work without that false claim.]"})
            continue
        _claimed_done_but_acted_streak = 0

        # ── no tool calls → final answer (or stall guard) ────────────────
        if not tool_calls:
            # Detect "task genuinely complete" vs "model thinking but stuck".
            # Completion keywords: model declared success after doing real work.
            _not_done_kws = ("todo", "to-do", "remaining task", "still need",
                              "not yet", "next step", "pending", "haven't", "have not yet")
            is_done = content and (
                any(kw in content.lower() for kw in _DONE_KEYWORDS) or _DONE_RE.search(content))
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
            elif (_IMPLEMENTATION_TASK_RE.search(task)
                    and not (_search_web_used and _search_github_used)
                    and content and not is_greeting):
                # Per user request: a "create a program" / "implement a
                # solution" task must actually use BOTH search_web and
                # search_github at least once — research before/while
                # building, not guessing from training data alone — before
                # being accepted as done. Checked BEFORE the _any_edit_success
                # "trust it's done" branch below so a real edit landing can't
                # bypass this requirement.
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
                            f"done. If this came from renaming/removing something (e.g. a constant "
                            f"or function), the SAME undefined name is very likely used at MORE "
                            f"THAN ONE line — the [AUTO-CHECK] output above already lists the EXACT "
                            f"line number of every occurrence pyflakes found; fix ALL of them in "
                            f"this turn, one edit_file call per occurrence, before doing anything "
                            f"else or exploring unrelated parts of the file. Re-read the affected "
                            f"section fresh (e.g. cat/sed the file) before each edit if your memory "
                            f"of its exact current content might be stale.]"
                        )
                    elif (_IMPLEMENTATION_TASK_RE.search(task)
                            and not (_search_web_used and _search_github_used)):
                        _missing = []
                        if not _search_web_used:
                            _missing.append("search_web")
                        if not _search_github_used:
                            _missing.append("search_github")
                        _nudge_msg = (
                            f"[System: this task is building a new program/solution — you must "
                            f"call {' AND '.join(_missing)} at least once before this is done. "
                            f"{'Neither has' if len(_missing) == 2 else _missing[0] + ' has not'} "
                            f"been called yet. Research how to actually do this correctly "
                            f"(search_web for the approach/library/API, search_github for a real "
                            f"reference implementation) before finishing — do not just guess from "
                            f"memory.]"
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
                    elif _FABRICATED_TRANSCRIPT_RE.search(content or ""):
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
            if name == "search_web":
                _search_web_used = True
            elif name == "search_github":
                _search_github_used = True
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

            # ── protected-file guard ────────────────────────────────────────
            # Deterministic, same family as the existing-file write_file
            # guard just below -- see `protected_files`'s own docstring
            # above for why a prose-only "do not modify X" instruction
            # wasn't enough under repeated test-failure pressure.
            if protected_files and name in ("edit_file", "write_file"):
                target_path = root / args.get("path", "")
                protected_resolved = {(root / pf).resolve() for pf in protected_files}
                if target_path.resolve() in protected_resolved:
                    result = (
                        f"[BLOCKED: {name} refused — {args.get('path', '')} is protected for this "
                        f"task and must not be modified. If the task's real fix requires a change "
                        f"here, that's a sign the bug is actually elsewhere (e.g. in the "
                        f"implementation, not the test) — re-read the protected file to understand "
                        f"what it expects, then fix the code it's testing instead.]"
                    )
                    console.print(f"  [bold red]{name} BLOCKED[/] — {args.get('path', '')} is protected for this task")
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

            # ── edit-after-problem requires a fresh read first ──────────────
            # Regression #1: after edit_file leaves a file with a syntax
            # error (reported via the auto-check below), the model sometimes
            # tries ANOTHER edit_file call guessing at the current content
            # instead of re-reading it — compounding the corruption (observed:
            # a signature fragment duplicated into the file because the
            # second "fix" was aimed at guessed, not real, content).
            # Regression #2: the SAME stale-memory root cause also shows up
            # as a FAILED edit — "old_string and new_string are IDENTICAL"
            # (cli.tools's own error, set below) — where a small model kept
            # re-attempting edit_file from the same memorized content across
            # many consecutive failures despite that error already telling it
            # to re-read. Block edit_file on that same file, for EITHER
            # trigger, until a real read (cat/sed/grep) happens — the message
            # below is deliberately worded to cover both without claiming a
            # specific cause that may not be true.
            if name == "edit_file" and _edit_blocked_pending_reread == args.get("path", ""):
                result = (
                    f"[BLOCKED: your last edit_file call on {args.get('path', '')} either introduced a "
                    f"syntax/undefined-name problem or failed outright (e.g. old_string didn't match the "
                    f"real file), and you have not re-read it since. Your mental model of its content is "
                    f"now stale — guessing at another edit_file call from memory is exactly how this "
                    f"happens. Read the CURRENT content first: run_command('cat {args.get('path', '')}') "
                    f"or a narrower sed range, THEN call edit_file with old_string copied verbatim from "
                    f"that fresh output.]"
                )
                console.print("  [bold red]edit_file BLOCKED[/] — pending issue on this file, read it fresh first")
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

            # ── timeout/gtimeout not available here -- auto-correct ─────────
            # Regression: diagnosed live, repeatedly -- `timeout N cmd` is a
            # GNU coreutils command not present on macOS by default. The
            # model (trained mostly on Linux shell usage) keeps reaching for
            # it as a safety wrapper when running a long-lived program (e.g.
            # a pygame app), and it fails SILENTLY: "command not found"
            # (exit 127) with the real command NEVER ACTUALLY EXECUTED. When
            # chained with `|| true` (itself a defensive habit), the
            # combined exit code reads as a clean 0 — a model (or,
            # downstream, Hulkbuster-Tester reading that self-report in the
            # conversation) can easily mistake this for "ran fine, no
            # crash" when the program never ran at all. Confirmed live: a
            # Hulkbuster-Tester PASS cited "timeout after 30s is expected"
            # — a number that never came from ITS OWN real evidence (which
            # uses an 8s timeout, see cli.tester.RUN_CHECK_TIMEOUT) but
            # from exactly this kind of silently-no-op'd self-report in the
            # conversation it was given to judge. run_command already has
            # its own real timeout parameter (with proper process-tree
            # killing, see cli.tools.run_command) — rewrite the command to
            # use THAT instead of a shell command that doesn't exist here,
            # so the model's actual intent (bound the run time) is honestly
            # fulfilled rather than silently no-opped.
            if name == "run_command" and not _HAS_SHELL_TIMEOUT:
                _cmd_in = args.get("command", "")
                _cmd_fixed, _secs = _strip_shell_timeout(_cmd_in)
                if _secs is not None:
                    args["command"] = _cmd_fixed
                    args["timeout"] = max(_secs, int(args.get("timeout") or 0))
                    console.print(
                        f"  [dim yellow]auto-corrected: 'timeout {_secs}' isn't available on this "
                        f"system — using run_command's own timeout={args['timeout']}s instead[/]")

            # ── block UNREQUESTED package-install attempts ──────────────────
            # Regression: when pytest/pip genuinely isn't available in this
            # environment, the model can spend its entire remaining round
            # budget trying every install method (pip, ensurepip, get-pip.py,
            # easy_install, sudo) instead of just finishing the actual task.
            # Installing a package nobody asked for is out of scope — block
            # it immediately with a clear redirect instead of letting each
            # attempt fail slowly.
            #
            # Regression #2: that blanket block also caught the OPPOSITE,
            # legitimate case — a task that explicitly asks for a library to
            # be installed (e.g. "build a pygame simulation ... install
            # pygame if it isn't already available") was refused the same
            # way, burning rounds on dead-end workarounds instead of just
            # installing the one thing the task actually named. Only block
            # when EVERY package in the command is unmentioned anywhere in
            # the task/conversation so far — a pip install for something the
            # task itself asked for is not a side quest.
            if name == "run_command":
                _cmd_l = args.get("command", "").strip().lower()
                if re.search(r"\b(pip3?\s+install|easy_install|ensurepip|get-pip\.py)\b", _cmd_l):
                    _pkgs = _extract_pip_packages(args.get("command", ""))
                    _requested = bool(_pkgs) and all(
                        pkg in _conversation_text(conversation) for pkg in _pkgs)
                    if not _requested:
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
                    console.print(f"  [dim]pip install allowed — {', '.join(_pkgs)} named in the task[/]")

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

            # ── redundant-read guard: don't let the model re-read something it
            # already has ─────────────────────────────────────────────────────
            # Regression: the model asked for sed -n '196,211p' <file> — lines
            # that were ALREADY fully contained in a prior sed -n '1,200p' read
            # earlier the same task — and kept re-requesting that exact subset
            # over and over, each time getting told to patch "the specific
            # function" without ever being told it had already SEEN the lines
            # it was stuck on. The cumulative-line guard below only counts
            # TOTAL lines read, not WHICH lines — it can't tell a genuinely
            # new read from 100% waste, so it has no way to steer the model
            # toward the right part of the file, only to eventually cut it off
            # once the budget's gone. This checks the ACTUAL requested range
            # against every range already served this task; when the new
            # request is fully covered by one of them, point the model back
            # at that exact earlier read instead of re-running sed at all —
            # immediate, specific feedback instead of a generic budget warning.
            if name == "run_command":
                _ov_m = __import__("re").search(
                    r"sed\s+-n\s+'?(\d+),(\d+)p'?\s+(\S+\.py)", args.get("command", ""))
                if _ov_m:
                    _ovs, _ove = int(_ov_m.group(1)), int(_ov_m.group(2))
                    _ovkey = Path(_ov_m.group(3)).name
                    _covering = next(
                        (pr for pr in _file_ranges_read.get(_ovkey, [])
                         if pr[0] <= _ovs and _ove <= pr[1]), None)
                    if _covering:
                        # Regression: diagnosed live — a model that hit this
                        # guard kept retrying NEW slight variations of the
                        # same already-covered range (138-150, then 100-140,
                        # then 71-140, then 71-138...) for 6+ rounds straight
                        # instead of just using the content it already had,
                        # eventually burning the ENTIRE round budget with
                        # zero edit_file calls. "Look back at that result"
                        # was too passive — be explicit that reading is
                        # OVER and the very next tool call must be edit_file.
                        #
                        # Deadlock regression (distinct from the above): when
                        # this same file ALSO has a pending "you must re-read
                        # before editing again" block (_edit_blocked_pending_
                        # reread, set after a bad edit_file call), the model
                        # is caught between two guards with no way out — one
                        # demands a fresh read, the other refuses to serve it
                        # because it looks redundant, and neither ever clears
                        # the block. Observed live: 6+ rounds cycling between
                        # "edit_file BLOCKED — read it fresh first" and
                        # "REDUNDANT READ BLOCKED" with zero progress, only
                        # resolved by burning the context budget. Treat this
                        # repeat request as satisfying the reread requirement
                        # (the content hasn't changed since it was served)
                        # and explicitly unblock edit_file instead of leaving
                        # the model stuck.
                        if (_edit_blocked_pending_reread
                                and Path(_edit_blocked_pending_reread).name == _ovkey):
                            _edit_blocked_pending_reread = None
                            result = (
                                f"[SKIPPED: lines {_ovs}-{_ove} of {_ovkey} are PART OF the "
                                f"sed -n '{_covering[0]},{_covering[1]}p' output already in this "
                                f"conversation above — you already have this content, scroll up "
                                f"and use it. You are now UNBLOCKED to call edit_file directly on "
                                f"{_ovkey}, using old_string copied verbatim from that earlier "
                                f"output.]"
                            )
                        else:
                            result = (
                                f"[SKIPPED: lines {_ovs}-{_ove} of {_ovkey} are PART OF the "
                                f"sed -n '{_covering[0]},{_covering[1]}p' output already in this "
                                f"conversation above — you already have this content, scroll up and "
                                f"use it. Do NOT request another read of {_ovkey} — your NEXT tool "
                                f"call must be edit_file, using old_string copied verbatim from that "
                                f"earlier output. If you genuinely need a part of the file you do not "
                                f"have yet, it must be OUTSIDE {_covering[0]}-{_covering[1]}.]"
                            )
                        console.print(
                            f"  [bold red]REDUNDANT READ BLOCKED[/] — {_ovkey} lines "
                            f"{_ovs}-{_ove} already covered by {_covering[0]}-{_covering[1]}")
                        show_tool_result(name, result, ok=False)
                        conversation.append({
                            "role": "tool", "tool_call_id": tc["id"],
                            "content": result,
                        })
                        run_stats_tick_tool()
                        # Same reasoning as the CUM-READ guard's own fix: a
                        # rejected call that doesn't dispatch must still count
                        # as a failure, or repeating it forever is invisible
                        # to the stuck-loop hard stop below.
                        _consecutive_failures += 1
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
                        # Track lines read for cumulative guard and the
                        # redundant-read guard above (record the range
                        # actually SERVED — _s to _mid, not the full _s-_e
                        # the model originally asked for).
                        _fcmd = args.get("command", "")
                        _fm = __import__("re").search(r"(\S+\.py)", _fcmd)
                        if _fm:
                            _fkey = _fm.group(1).split("/")[-1]
                            _file_lines_read[_fkey] = _file_lines_read.get(_fkey, 0) + 100
                            _file_ranges_read.setdefault(_fkey, []).append((_s, _mid))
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
                    # Same deadlock class as the redundant-read guard above:
                    # if THIS file also has a pending "you must re-read before
                    # editing again" block, refusing the read here would leave
                    # the model stuck between two guards with no way out — one
                    # demands a fresh read, this one refuses to serve it
                    # because the budget's spent. Let this one read through
                    # uncounted against the cap rather than deadlock.
                    _pending_reread_bypass = (
                        _edit_blocked_pending_reread
                        and Path(_edit_blocked_pending_reread).name == _rkey
                    )
                    if _prev >= _CUM_LIMIT and not _pending_reread_bypass:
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
                        # Regression: this `continue` happens BEFORE the
                        # generic [error]/[skipped] failure-counting below
                        # (and before call_counts[key]'s own duplicate-call
                        # tracking) — so repeatedly hitting this exact same
                        # block was invisible to BOTH anti-loop mechanisms
                        # in this function: the "same call already made N
                        # times" skip and the "_consecutive_failures >= 8"
                        # stuck-loop hard stop. Diagnosed live: a model
                        # re-issued the IDENTICAL already-blocked sed call
                        # (ignoring the function-map redirect in `result`)
                        # over and over with zero escalation, ever. Same
                        # failure class as the _consecutive_test_failures
                        # regression documented above this function — a
                        # rejected tool call that doesn't dispatch is still
                        # a failure for circuit-breaker purposes.
                        _consecutive_failures += 1
                        continue
                    # Track lines (and the actual range, for the redundant-
                    # read guard above) read for this file
                    _file_lines_read[_rkey] = _prev + (_re - _rs)
                    _file_ranges_read.setdefault(_rkey, []).append((_rs, _re))

            key = f"{name}:{json.dumps(args, sort_keys=True)}"
            call_counts[key] = call_counts.get(key, 0) + 1
            if (name == "run_command" and _task_is_question
                    and (_is_git_mutating_command(args.get("command", ""))
                         or _is_destructive_command(args.get("command", "")))):
                # See _GIT_MUTATING_RE's and _DESTRUCTIVE_RE's comments for
                # the regressions this closes. Refused outright, not just
                # discouraged — the equivalent system-prompt wording already
                # existed and was ignored live.
                result = (
                    "[blocked: this turn was a question, not a task — no file or repo "
                    "state should change. Do NOT run git add/commit/push/reset/clean/rm, "
                    "or rm/rmdir/mv, for an informational question. Just answer in plain "
                    "text using what you already know or already read.]"
                )
            elif name not in ("edit_file", "write_file") and key in _tool_result_cache:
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
            elif confirm_edit is not None and (
                    name in ("edit_file", "write_file")
                    or (name == "run_command"
                        and (_is_git_mutating_command(args.get("command", ""))
                             or _is_destructive_command(args.get("command", ""))))
                ) and not await _ask_confirm_paused(printer, confirm_edit, name, args, root):
                # Broader safety net beyond the question-specific hard block
                # above: ANY git-mutating OR destructive (rm/rmdir/mv) run_
                # command — even during a real task, not just a question —
                # now goes through the same confirmation gate as edit_file/
                # write_file instead of executing immediately with no review
                # at all. See _DESTRUCTIVE_RE's comment for the regression
                # this specifically closes (an agent deleting its own in-
                # progress file after an edit_file safety check blocked it).
                result = "[skipped: user declined this change]"
            else:
                if name in ("edit_file", "write_file"):
                    _any_real_edit_attempt = True
                # Regression: diagnosed live -- Ctrl-C repeatedly failed to
                # interrupt a running task. dispatch() is plain synchronous
                # code (subprocess.Popen(...).communicate(timeout=...) for
                # run_command, blocking network calls for search_web/
                # search_github) that used to run directly inline on the
                # event loop's own thread -- for however long that shell
                # command/request took (up to its own timeout, e.g. 120s
                # for a pytest run), the event loop could not run at all,
                # so there was no task scheduling and nothing to promptly
                # act on a SIGINT-raised KeyboardInterrupt arriving
                # mid-call. asyncio.to_thread keeps the event loop free the
                # whole time a tool is running, so Ctrl-C's cancellation
                # reaches the awaiting task immediately instead of only
                # once the blocking call happens to return on its own.
                result = await asyncio.to_thread(dispatch, name, args, root)
                if name == "view_image" and result.startswith(VIEW_IMAGE_MARKER):
                    # The real image data doesn't belong in a text tool
                    # result (some backends mishandle a huge base64 blob
                    # there, and every OTHER piece of post-processing below
                    # assumes `result` is plain, bounded text) — stash it
                    # and attach it as a real multimodal image content
                    # block in a separate message once this whole round's
                    # tool calls are done (see _pending_images below).
                    _mime, _, _b64 = result[len(VIEW_IMAGE_MARKER):].partition("|")
                    _pending_images.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{_mime};base64,{_b64}"},
                    })
                    result = f"[image loaded: {args.get('path', '')} — see the image attached below]"
                _is_mutating_run_command = (
                    name == "run_command" and _is_file_write_command(args.get("command", ""))
                )
                if _is_mutating_run_command:
                    _any_real_edit_attempt = True
                if (name in ("edit_file", "write_file") or _is_mutating_run_command) and not (
                        result.startswith("[error") or result.startswith("[skipped")):
                    _any_edit_success = True
                    _rounds_since_edit_success = 0
                    # A raw shell command just mutated a file on disk — any
                    # previously cached read/search result (grep, sed -n, cat,
                    # ...) may now be stale, so drop the whole cache rather
                    # than trying to work out which keys reference this file.
                    _tool_result_cache.clear()
                if name not in ("edit_file", "write_file") and not _is_mutating_run_command and not (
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
                # Regression: diagnosed live -- the model commonly writes
                # "cd <dir> && sed -n 'N,Mp' <file>" (entirely reasonable
                # shell usage), but checking only the command's literal
                # FIRST word made that whole idiom invisible to both guards
                # below -- a "cd ... && sed ..." read was never recognized
                # as a file read at all, so it could never satisfy the
                # pending-reread requirement (see _edit_blocked_pending_
                # reread just below), trapping the model in an unresolvable
                # BLOCKED loop even though it genuinely re-read the file.
                # Match against the LAST "&&"/";"-separated segment -- the
                # actual operative command -- not just the raw first word.
                _last_segment = re.split(r"&&|;", cmd)[-1].strip()
                first_word = _last_segment.split()[0] if _last_segment.split() else ""
                is_search = first_word in ("grep", "find", "rg", "ag")
                is_file_read = first_word in ("cat", "head", "tail", "sed")

                # A real content read of the file that had a pending syntax
                # error clears the "must re-read before editing again" block
                # — the model's mental model of the file is fresh again. This
                # only unblocks the NEXT edit attempt; it does not mean the
                # file is fixed, so _syntax_error_file (the ground truth used
                # by should_nudge/_finalize) is deliberately left untouched —
                # only a subsequent passing auto py_compile check clears that.
                #
                # Regression: diagnosed live -- edit_file calls use the
                # file's FULL path, but a model idiomatically re-reads it
                # via "cd <dir> && sed -n 'N,Mp' <basename>" (entirely
                # reasonable shell usage) -- the directory and filename end
                # up split across the command by "&& sed ... ", so the full
                # path never appears as one contiguous substring and this
                # check never cleared, leaving an unresolvable trap: re-read
                # → retry the exact right edit → blocked again anyway.
                # Basename matching (already used by the REDUNDANT READ
                # guard just above this one) must also apply here.
                if (is_file_read and _edit_blocked_pending_reread
                        and (_edit_blocked_pending_reread in cmd
                             or Path(_edit_blocked_pending_reread).name in cmd)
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

            # ── stale old_string guard: force a fresh read after an
            # IDENTICAL-edit failure ────────────────────────────────────────
            # Regression: diagnosed live running the squad — "old_string and
            # new_string are IDENTICAL" (cli.tools's own error) already TELLS
            # the model to re-read the file, but a small model doesn't
            # reliably follow a plain-text instruction buried in an error
            # string — observed live, it kept re-attempting edit_file from
            # the SAME stale, memorized content across many consecutive
            # failures on the same file, burning rounds. Reuse the exact
            # mechanism the syntax-error case above already has: BLOCK the
            # next edit_file on this path until a real read happens, instead
            # of just hoping the hint gets read this time.
            if name == "edit_file" and result.startswith(
                    "[error: old_string and new_string are IDENTICAL"):
                _edit_blocked_pending_reread = args.get("path", "")

            err = result.startswith("[error") or result.startswith("[skipped")
            show_tool_result(name, result, ok=not err)

            conversation.append({
                "role":        "tool",
                "tool_call_id": tc["id"],
                "content":     result[:12000] + ("\n[truncated — use a narrower sed range]" if len(result) > 12000 else ""),
            })

        # ── view_image: attach any images loaded this round ─────────────────
        # Every tool_call above already got its required text "tool" result
        # (OpenAI-style APIs require exactly that pairing) — the actual
        # image content goes in a SEPARATE user-role message right after,
        # the same way a user pasting an image into chat would appear, so
        # the model genuinely SEES it on its next turn.
        if _pending_images:
            conversation.append({
                "role": "user",
                "content": [{"type": "text", "text": "(image(s) from the view_image call(s) above)"}]
                           + _pending_images,
            })
            _pending_images = []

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
            # Regression: nudge-at-3/hard-stop-at-6 was tuned for fast
            # generation. Diagnosed live on a 9B local model under sustained
            # system memory pressure: each round routinely took 1-3+ minutes,
            # so this cap alone cost 10-20+ minutes of pure re-verification
            # after a trivial one-line fix had already landed correctly —
            # repeatedly observed burning 20+ tool calls (re-grepping,
            # re-compiling, reinstalling packages) on an edit whose
            # correctness was already confirmed by the automatic post-edit
            # [AUTO-CHECK] appended to the edit_file/write_file result itself
            # (see _auto_syntax_check above) — no extra verification round
            # was ever actually needed. Tightened to 1/3 so the model gets
            # told to stop almost immediately instead of only after the
            # round budget that made this expensive in the first place.
            if _rounds_since_edit_success == 1:
                conversation.append({"role": "user", "content":
                    "[System: your edit already succeeded, and its automatic post-edit "
                    "[AUTO-CHECK] already confirmed it compiles cleanly. If the task is done, "
                    "STOP calling tools and write your final summary now — do not keep "
                    "re-verifying, installing packages, or re-reading the file.]"})
            elif _rounds_since_edit_success >= 3:
                console.print("  [bold red]done-but-still-verifying detected[/] — forcing a summary")
                conversation.append({"role": "user", "content":
                    "[System: the required change was already made and auto-verified. Stop "
                    "immediately — do not call any more tools. Summarise what you changed now.]"})
                break
        elif not _any_real_edit_attempt:
            _rounds_without_edit_attempt += 1
            if _rounds_without_edit_attempt == 8:
                conversation.append({"role": "user", "content":
                    "[System: several rounds have passed and you have not called edit_file or "
                    "write_file even once -- only reads. Reading more will not help further. "
                    "Stop reading now and make your best edit_file call THIS round, using the "
                    "content you already have.]"})
            elif _rounds_without_edit_attempt >= 12:
                console.print("  [bold red]never-edited detected[/] — forcing a summary")
                conversation.append({"role": "user", "content":
                    "[System: 10+ rounds have passed with no edit_file/write_file call at all. "
                    "Stop immediately — do not call any more tools. Summarise honestly that no "
                    "file was changed and what you learned instead.]"})
                break
        else:
            _rounds_without_edit_attempt = 0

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
    except (httpx.HTTPStatusError, httpx.TimeoutException, httpx.ConnectError, RuntimeError) as exc:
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
