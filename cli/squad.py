"""
The Jarvis squad: six subagents, each a stage in one pipeline, replacing
the old single Jarvis/Ultron/Vision loop.

  Mark1-Gatherer      -- gathers outside information (Google/GitHub)
                          before anything is designed or written.
  FRIDAY-Spec         -- turns the task + Gatherer's findings into a short,
                          falsifiable Definition of Done -- BEFORE anyone
                          designs or writes code -- so Architect designs to
                          it and Tester/Rescue-User both judge against the
                          SAME checklist instead of each re-reading the raw
                          task and inventing their own bar.
  Mark2-Architect     -- turns the task + Gatherer's findings + FRIDAY-Spec's
                          Definition of Done + the real codebase into a
                          concrete implementation plan, broken into small,
                          ordered steps (see architect.parse_steps) --
                          BleedingEdge-Coder runs on a small local model, so
                          handing it one big multi-part plan in one shot is
                          exactly what it chokes on.
  BleedingEdge-Coder  -- executes the plan ONE STEP AT A TIME (the existing
                          cli.agent.run() tool loop, unchanged -- just given
                          one step's instruction instead of the whole plan),
                          with Hulkbuster-Tester reviewing each step's real
                          evidence before the next step is attempted.
  Hulkbuster-Tester   -- adversarial QA against real evidence (file diffs,
                          test output, and -- when its own configured model
                          is vision-capable -- images, when the evidence
                          alone can't settle a dispute) AND against
                          FRIDAY-Spec's Definition of Done, when given.
  Rescue-User         -- the actual human (or, headless, an AI stand-in)
                          giving final sign-off, also against the
                          Definition of Done when given.

One FURTHER role exists but is deliberately NOT part of the fixed
pipeline above -- it only runs when a specific step actually needs it:
  Mark42-Artist       -- generates a game-art image (sprite, background,
                          texture) from a text brief. Runs ONLY when
                          Mark2-Architect marks a step "[GENERATE-IMAGE:
                          ...]" (see architect.parse_asset_marker), or the
                          user asks for art directly.
Talks to an externally-managed stable-diffusion.cpp `sd-server` process
(see cli.artist's own module docstring for why this is architecturally a
different kind of model than every other role's chat/vision LLM, and why
that's NOT an LM-Studio-vs-raw-llama.cpp choice the way BleedingEdge-
Coder's own external-server option is) -- same externally-managed-server
lifecycle every other external role already uses (see _ensure_role
below), same one-model-at-a-time guarantee.

Each of the six roles above (and the situational one) can be configured to run on its OWN model --
see cli.jarvis_code's --model-config (a JSON file mapping role name ->
{"model": ..., "context": ...}) and the --coder-model/--coder-model-context
shortcut for the single most common override. config["role_models"] holds
this mapping; _role_model() resolves a role's (model, context), falling
back to config["model"] (the squad's default) when a role has no override.
Only ONE model is EVER resident in LM Studio at once: every role-to-role
transition that actually changes which model is needed goes through
agent.ensure_role_model, which forces a clean unload-everything-then-load
before that role's turn -- the user's explicit requirement, since running
two local models side by side is exactly what blew out this machine's
memory earlier. When role_models is empty (the default), _ensure_role is a
complete no-op (not even a status check) and the whole squad shares one
model exactly as before -- zero behavior change for existing single-model
runs.

Feedback flows backward exactly one hop at a time: Rescue-User's pushback
goes to Hulkbuster-Tester/BleedingEdge-Coder; if BleedingEdge-Coder can't
satisfy Hulkbuster-Tester after CODER_ATTEMPTS_PER_PLAN tries against the
SAME step of the plan, the problem escalates to Mark2-Architect to
redesign the WHOLE plan (not just that one step); if
Mark2-Architect's redesigns keep failing after
ARCHITECT_REDESIGNS_PER_FINDINGS tries, it escalates further back to
Mark1-Gatherer for fresh research -- FRIDAY-Spec also re-runs at that point
(fresh findings may change what "done" should even mean), but NOT on every
Mark2-Architect redesign in between: the Definition of Done is meant to be
the fixed contract redesigns work WITHIN, not something that moves every
time a redesign is tried. Those two constants are small, fixed, internal
tuning (not CLI-exposed) -- per-stage work is kept to small, bounded steps
on purpose.

The one externally meaningful budget is max_cycles (default
DEFAULT_MAX_CYCLES, override via --max-cycles): the TOTAL number of
coder-attempt + tester-review cycles across every escalation level, in this
one run, before the squad gives up honestly -- reporting the last real
attempt, not a fabricated success -- rather than looping forever.

When that budget runs out, Rescue-User (interactively) gets one final look
at the last attempt -- including launching it for real, see
cli.user_gate._launch_for_viewing -- before the squad actually reports
failure. If they approve despite Hulkbuster-Tester's disagreement, that's
accepted (final human sign-off beats an automated verdict). Otherwise, per
the user's explicit request, the squad honestly admits the result isn't
good enough and asks how many MORE cycles to try (see
cli.user_gate.ask_for_more_cycles) -- offering a concrete suggestion (see
_more_cycles_suggestion) based on the squad's own state: how many plan
steps are still unfinished when that's the issue, or an honest "more
cycles alone may not fix a recurring problem" when the SAME check keeps
failing after repeated redesigns. Any feedback given alongside that choice
feeds a real Mark2-Architect redesign, same as before -- but UNLIKE the
one-time bonus this replaces, the human may be asked again (and again)
every time the (now larger) budget runs out, since a real person is
making each extension decision, not an automatic unbounded loop.
"""
from __future__ import annotations

from pathlib import Path

from . import agent as coding_agent
from . import architect, artist, coder, scout, spec, tester, user_gate
from .ui import console, print_labeled_markdown, run_stats_reset

# The eight squad roles a model can be independently assigned to -- see
# cli.jarvis_code's --model-config. Keys into config["role_models"].
# "artist" is the one situational, non-pipeline role (see this module's
# own docstring) -- included here so it gets the SAME externally-managed-
# server lifecycle machinery (_role_base_url/_role_start_command/
# _ensure_role, all already generic over any role string) as every other
# role, at zero extra cost. "decision" is a second situational role (see
# _decision_role/cli.decision's own module docstring) -- UNLIKE every
# other entry here, it deliberately never goes through _ensure_role at
# all (see _decision_role's own docstring for why), so only its "model"/
# "base_url" fields are ever actually read.
ROLE_NAMES = ("gatherer", "spec", "architect", "coder", "tester", "user", "artist", "decision")

# Internal escalation tuning -- deliberately small and NOT CLI-exposed, so
# each hop in the backward cascade stays a small, bounded step rather than
# its own open-ended budget. The externally meaningful knob is max_cycles.
CODER_ATTEMPTS_PER_PLAN = 3          # BleedingEdge-Coder tries this many times against ONE plan before Mark2-Architect redesigns
ARCHITECT_REDESIGNS_PER_FINDINGS = 2  # Mark2-Architect redesigns this many times before Mark1-Gatherer re-gathers

DEFAULT_MAX_CYCLES = 10  # total cycles across the whole pipeline before giving up honestly -- override via --max-cycles

# Bounds on the SUGGESTED (not enforced) cycle count the "one last look"
# give-up check (see run_task/_more_cycles_suggestion) offers the human --
# the human can always type any other number; this only shapes the default
# so it's never a silly suggestion like "0 more" or "200 more".
_MIN_SUGGESTED_EXTRA_CYCLES = 1
_MAX_SUGGESTED_EXTRA_CYCLES = 10

# Cap on how many confirmed issues stay visible in every subsequent coder/
# architect prompt -- bounded so cycle 10's prompt isn't carrying cycle 1's
# noise verbatim; small and simple on purpose, like every other per-stage
# step in this pipeline.
MAX_KNOWN_ISSUES = 5


def _role_model(config: dict, role: str) -> tuple[str, int | None]:
    """
    Resolve the (model, context) to use for `role` -- one of ROLE_NAMES.
    Falls back to (config["model"], None) -- the squad's own default
    model, with ITS OWN unconstrained context -- when `role` has no entry
    in config.get("role_models", {}), or that entry names no model. The
    common single-shared-model run always resolves here, at zero cost
    beyond a dict lookup -- no LM Studio call, no reload.
    """
    override = (config.get("role_models") or {}).get(role) or {}
    model = override.get("model") or config["model"]
    context = override.get("context")
    return model, context


def _has_role_overrides(config: dict) -> bool:
    """True iff ANY role has been given a model different from the
    squad's default (config["model"]) -- gates every per-role swap call
    below so the common single-shared-model case never even queries LM
    Studio's /v1/models between roles."""
    roles = config.get("role_models") or {}
    return any((r or {}).get("model") and (r or {}).get("model") != config["model"] for r in roles.values())


def _role_base_url(config: dict, role: str) -> str | None:
    """The externally-managed inference endpoint configured for `role`
    (see cli.jarvis_code's --model-config "base_url" field / --coder-
    base-url shortcut), or None for the common case of every role sharing
    LM Studio's own managed endpoint. See agent.set_endpoint_override's
    docstring for why this exists -- a role on its own base_url skips the
    whole lms unload/load swap dance in _ensure_role below, since that
    server isn't something `lms` knows about or can swap for us."""
    return (config.get("role_models") or {}).get(role, {}).get("base_url")


def _role_start_command(config: dict, role: str) -> list[str] | None:
    """The command (argv list) that starts `role`'s externally-managed
    server (see cli.jarvis_code's --model-config "start_command" field),
    letting agent.ensure_external_server launch and stop it automatically
    around this role's turns -- WITHOUT this, a "base_url"-only role is
    assumed to already be running, managed entirely outside jarvis, and
    _ensure_role cannot enforce the one-model-at-a-time guarantee for it
    (the user remains responsible for that themselves in that case)."""
    return (config.get("role_models") or {}).get(role, {}).get("start_command")


def _role_download_url(config: dict, role: str) -> str | None:
    """The URL (see cli.jarvis_code's --model-config "download_url" field)
    agent.ensure_model_files_downloaded fetches `role`'s own .gguf file
    from if it's missing on disk -- None (the common case) means a
    missing file fails with a clear, actionable message instead of being
    auto-fetched."""
    return (config.get("role_models") or {}).get(role, {}).get("download_url")


def _role_health_check_url(config: dict, role: str) -> str | None:
    """The URL (see cli.jarvis_code's --model-config "health_check_url"
    field) agent.ensure_external_server polls to decide `role`'s server
    is ready, overriding the default llama-server-shaped guess (see that
    function's own docstring) -- REQUIRED for any external role whose
    server isn't llama-server (e.g. Mark42-Artist's sd-server, see
    cli.artist); the Coder's own config needs no change (None keeps
    today's default behavior)."""
    return (config.get("role_models") or {}).get(role, {}).get("health_check_url")


def _role_generation_params(config: dict, role: str) -> dict | None:
    """Model-specific sampling parameters (see cli.jarvis_code's
    --model-config "generation_params" field), merged into
    cli.artist.generate's request -- e.g. a Turbo model's fixed sigma
    schedule and CFG value: {"custom_sigmas": [...], "guidance":
    {"txt_cfg": 1.0}}. None (the common case) means the role's own
    hardcoded default (see cli.artist._DEFAULT_SAMPLE_STEPS) is used
    unmodified."""
    return (config.get("role_models") or {}).get(role, {}).get("generation_params")


def _role_native_alpha(config: dict, role: str) -> bool:
    """True iff `role` (see cli.jarvis_code's --model-config "native_alpha"
    field) is configured as genuinely supporting real alpha-channel output
    (e.g. Qwen-Image-2.1) -- switches cli.artist.generate from the
    chroma-key background-removal workaround to the model's own native
    transparency, see cli.artist.generate's own docstring. False (the
    common case, and every model that doesn't document this support, e.g.
    FLUX) keeps the chroma-key path."""
    return bool((config.get("role_models") or {}).get(role, {}).get("native_alpha"))


def _decision_role(config: dict) -> tuple[str, str] | None:
    """
    The (model, base_url) configured for the optional "decision" role --
    see cli.jarvis_code's --model-config and cli.decision's own module
    docstring for the full rationale. Reached directly by
    cli.tester.review/cli.user_gate.review_headless via a plain HTTP call
    (see cli.decision.classify), like Mark42-Artist/the "user" interactive-
    play role's own externally-managed server (see _role_base_url) --
    NEVER through _ensure_role's shared model-swap machinery, unlike every
    other role in ROLE_NAMES. That matters: this role's whole point is to
    run resident ALONGSIDE whatever the squad's primary model currently
    is (it's small and fast specifically so that's cheap), so forcing it
    through the same "only one model resident at a time" teardown/reload
    dance every other role swap uses would be actively counterproductive.

    Unlike every other role helper in this module, there is no sensible
    default-model fallback here: silently reusing the squad's own shared
    model as a second "vote" on its own verdict would add real latency
    with no genuine second opinion, defeating the entire point of a fast,
    independent classifier. Returns None (the common case) unless BOTH
    "model" and "base_url" are explicitly configured for this role --
    cli.tester.review/cli.user_gate.review_headless treat None identically
    to this role never having existed at all.
    """
    entry = (config.get("role_models") or {}).get("decision") or {}
    model, base_url = entry.get("model"), entry.get("base_url")
    return (model, base_url) if model and base_url else None


def _role_interactive_play(config: dict, role: str) -> bool:
    """True iff `role` (see cli.jarvis_code's --model-config
    "interactive_play" field) is configured to actually PLAY a final-step
    pygame program (press keys/move the mouse, see cli.user_gate.
    play_and_report) rather than only passively watching it run. False
    (the common case, and every project that hasn't opted in) keeps
    today's passive-screenshot-only behavior unchanged."""
    return bool((config.get("role_models") or {}).get(role, {}).get("interactive_play"))


async def _ensure_role(config: dict, role: str) -> str:
    """
    Ensure the model configured for `role` (see cli.jarvis_code's
    --model-config / --coder-model flags) is the ONLY model resident
    ANYWHERE -- in LM Studio, or as an externally-managed server this
    function itself starts/stops -- swapping via agent.ensure_role_model
    (LM-Studio-managed) or agent.ensure_external_server (a role with its
    own "start_command") when it differs from whatever's currently
    resident. This is the user's explicit, standing requirement: jarvis
    never runs two models side by side. The enforcement is ADAPTIVE, not a
    blind always-tear-down: agent.maybe_stop_external_server/
    ensure_external_server check real, CURRENT memory headroom first (see
    agent._safe_to_skip_teardown) and only skip tearing something down
    when there's actually enough room to let both be briefly resident --
    otherwise they fall back to the original teardown-first behavior that
    prevented the severe page-cache thrashing diagnosed live (a 2048-token
    prompt took 2.5+ hours at 0.23 tokens/sec with no memory check at all,
    an externally-managed 30B model and LM Studio's own resident model
    both competing for the same limited RAM with zero headroom to spare).
    This avoids paying a full cold-restart penalty (the external server's
    mmap'd weights evicted and re-read from SSD from scratch) on every
    role alternation when it isn't actually necessary for safety. No-ops
    entirely (not even a status check) when no role has been given a
    model different from the squad's default AND no role has an external
    server configured, so a plain single-model run costs nothing extra.
    Call this immediately before every LLM call made on behalf of a
    specific squad role.

    A role with "base_url" but no "start_command" is the one case this
    function CANNOT enforce the guarantee for (adaptively or otherwise) --
    that server is assumed already running, managed entirely outside
    jarvis (useful for manual testing), and the user is responsible for
    not also having an LM-Studio model loaded while it's in use.

    Returns the model name actually ensured for `role` -- identical to
    `_role_model(config, role)[0]`. Pulled out as its own return value
    (rather than making every caller re-derive it) purely so the two
    coder-role call sites don't need a separate _role_model() lookup
    right after calling this.

    Deliberately does NOT second-guess whether there's currently enough
    free memory to load an externally-managed role's own model before
    even trying -- diagnosed live: a naive "free RAM >= model's raw .gguf
    file size" pre-check is the wrong mental model for a start_command
    that uses mmap'd/lazy loading (see ensure_external_server's own
    "--load-mode mmap --lazy-mode on" usage), since those weight pages
    are file-backed and OS-reclaimable, not required to be ~100%
    resident. The REAL risk this guards against -- TWO full models
    resident at once (this role's external server AND whatever's already
    loaded elsewhere) -- is already handled by ensure_external_server's
    own agent._safe_to_skip_teardown check right before it starts the
    process, using a real measured size estimate (agent.
    _gguf_memory_estimate_mb, which accounts for multi-part GGUF shards)
    and tearing the other side down first whenever headroom is tight.
    """
    base_url = _role_base_url(config, role)
    start_command = _role_start_command(config, role)
    coding_agent.set_endpoint_override(base_url)
    if base_url:
        if start_command:
            await coding_agent.ensure_external_server(
                base_url, start_command,
                download_url=_role_download_url(config, role),
                health_check_url=_role_health_check_url(config, role),
            )
        return _role_model(config, role)[0]
    await coding_agent.maybe_stop_external_server()
    if not _has_role_overrides(config):
        return config["model"]
    model, context = _role_model(config, role)
    await coding_agent.ensure_role_model(model, context)
    return model


def _coder_overridden(config: dict) -> bool:
    """True iff BleedingEdge-Coder specifically has been given a
    different model than the squad's default -- gates the weak-coder-
    specific accommodations below (doubled step cap, focused per-step
    task text with no full-plan dump, no cross-step conversation
    carryover) that assume a coder override implies a smaller/weaker
    model than the rest of the squad (why else configure it separately)."""
    coder_model, _ = _role_model(config, "coder")
    return coder_model != config["model"]


def _steps_cap(config: dict) -> int:
    """
    architect.parse_steps's max_steps: doubled when BleedingEdge-Coder
    runs on a separate model (see _coder_overridden), on the assumption
    that's typically a SMALLER/weaker model than the squad's main one --
    trading more, smaller steps for a shared cycle budget that stretches
    further per step is the right call for a model that chokes on
    anything bigger (diagnosed live: a bundled multi-fix step repeatedly
    burned a weak coder's entire round budget on reading alone, never
    reaching an edit). Unchanged (architect._MAX_STEPS) for the common
    single-shared-model case.
    """
    return architect._MAX_STEPS * 2 if _coder_overridden(config) else architect._MAX_STEPS


def _pure_asset_plan(done_spec: str) -> str | None:
    """
    If FRIDAY-Spec's own Definition of Done already names a SINGLE
    generated image as the task's entire output -- using Mark2-Architect's
    own literal `[GENERATE-IMAGE: ...]` bracket syntax, per spec.py's
    prompt -- build that one-step plan directly and skip Mark2-Architect's
    design() call entirely.

    Why this is safe: Architect's planning machinery (task decomposition,
    step budgeting, deciding code-vs-asset per step) has nothing left to
    contribute when the WHOLE deliverable already is that one named asset
    and nothing else -- running a full LLM round just to re-arrive at the
    identical single step FRIDAY-Spec already named is pure overhead (and,
    per the user's own observation watching this live, real wall-clock
    time: ~1-2 minutes on a small local model for zero actual decision).

    Deliberately conservative: only fires when EXACTLY one marker is
    found, done_spec overall looks like a genuine short checklist (not a
    rambling wall of text), and the marker appears early (where a real
    "- Output: [...]" line always does). A checklist naming two+ assets,
    or mixing an asset with real code requirements, still needs
    Architect's genuine decomposition -- this only short-circuits the
    trivial, unambiguous case.

    Regression this directly fixes: diagnosed live -- FRIDAY-Spec stalled
    (see spec.define's own stall_reason handling) and, even after the
    forced "stop reconsidering" nudge, produced a long, rambling response
    that literally echoed fragments of ITS OWN system-prompt instructions
    back as if they were its answer. Buried somewhere in that multi-
    thousand-character noise was exactly one INCIDENTAL substring shaped
    like an asset marker -- enough to pass the old "exactly one match"
    check alone -- and the whole mess got treated as a deliberate, clean
    single-asset declaration: Mark42-Artist was sent off to generate an
    image from a "brief" that was really a chunk of internal prompt text,
    not a real one, producing a nonsense image as the task's reported
    "final result". A genuine checklist following FRIDAY-Spec's own
    formatting instructions (3-6 short '- ' lines) is always short and
    states its output near the top -- length and position catch this
    failure mode without needing to parse the checklist's structure.
    """
    matches = list(architect._ASSET_MARKER_RE.finditer(done_spec))
    if len(matches) != 1:
        return None
    if len(done_spec) > 700 or matches[0].start() > 300:
        return None
    return f"STEP 1: {matches[0].group(0)}"


# Safety margin (tokens) subtracted from an external server's own ctx
# window before using it as a context_budget cap -- see
# _coder_context_budget. Leaves room for the server's own internal
# bookkeeping/special tokens rather than landing EXACTLY at the ceiling.
_EXTERNAL_CTX_SAFETY_MARGIN_TOKENS = 1024


def _coder_context_budget(config: dict) -> int:
    """
    The context_budget (in CHARS, same unit as config["context_budget"])
    to actually use for BleedingEdge-Coder. Normally identical to the
    squad's own default (config["context_budget"], from --context) -- but
    when the coder role is routed to an externally-managed server with
    its own start_command (see cli.agent.ensure_external_server), that
    server was started with its OWN, independently-configured context
    window (-c/--ctx-size/--context-size -- see cli.agent.
    _external_server_ctx_tokens_from_command), which can be smaller than
    the squad's default.

    Regression this directly fixes: diagnosed live -- WITHOUT this cap,
    BleedingEdge-Coder's conversation was allowed to keep growing toward
    the squad's own (often much larger) --context budget, completely
    independent of what the external server could actually accept. Once
    the conversation exceeded the server's real ctx window, EVERY further
    request was flatly rejected with a 500 "exceeds the available context
    size" error -- which jarvis correctly reports as unrecoverable for an
    externally-managed server (it cannot resize an already-running
    server's loaded context on the fly, see _stream_llm's external-server
    branch), but the squad then just retried the IDENTICAL oversized
    conversation every subsequent cycle, burning the whole max_cycles
    budget with zero progress (observed live: 15 of 20 cycles spent stuck
    re-failing the exact same step for this exact reason). Capping
    context_budget here lets cli.agent.run()'s own trim/elision machinery
    proactively keep the conversation under the REAL ceiling, so the 500
    simply never happens in the first place -- a prevention, not a
    reaction to the failure after the fact.
    """
    start_command = _role_start_command(config, "coder")
    if not start_command:
        return config["context_budget"]
    ctx_tokens = coding_agent._external_server_ctx_tokens_from_command(start_command)
    if ctx_tokens is None:
        return config["context_budget"]
    capped_chars = max(ctx_tokens - _EXTERNAL_CTX_SAFETY_MARGIN_TOKENS, 1) * 4
    return min(config["context_budget"], capped_chars)


def _coder_task_text(
    task: str, plan: str, step_desc: str, step_index: int, total_steps: int,
    known_issues: list[str], *, focused: bool = False,
) -> str:
    """
    Regression this directly fixes: diagnosed live -- once
    Hulkbuster-Tester's repeated challenges escalated to Mark2-Architect
    for a redesign, the FRESH plan-based task text handed to
    BleedingEdge-Coder carried only the original request + the new plan,
    silently dropping the specific, concrete bugs Hulkbuster-Tester had
    already confirmed (e.g. a named AttributeError). A redesign is a new
    APPROACH, not permission to forget what's already known to be broken
    -- known_issues (accumulated across the whole run, see run_task) is
    always included so BleedingEdge-Coder stays focused on actually
    fixing them, not just re-attempting the original request in the
    abstract.

    BleedingEdge-Coder runs on a small local model that chokes on a whole
    multi-part plan at once -- the full plan is included as CONTEXT ONLY;
    the one thing it's actually told to DO right now is `step_desc`
    (step_index+1 of total_steps, from architect.parse_steps(plan)).

    `focused=True` (see cli.squad._coder_overridden) drops the full plan
    dump entirely -- diagnosed live running a separate, weaker coder
    model: even as "context only", a 16-step plan's full text was real
    tokens the model had to read on EVERY turn before even starting on
    its one small step, on top of re-reading the target file itself --
    cutting it to just the one step's instruction is exactly the
    "smaller, more focused task" a model this constrained needs to
    actually reach edit_file instead of burning its round budget on
    reading alone.

    Regression this ALSO fixes (same underlying issue as `focused`, but
    for the raw `task` itself rather than the plan): a task written as
    several large, independently-complete FIX blocks (each with its own
    exact code to apply) still got reproduced in FULL on every single
    round for every single step, once split -- the coder doing step 2 of
    5 still saw all 5 fixes' full code every turn, giving a model this
    size both far more context to burn (compounding into context-
    compression even mid-step) and a standing temptation to "helpfully"
    work ahead or substitute its own version of a LATER fix, since that
    fix's complete code was sitting right there. When total_steps > 1,
    the full task is replaced with a short, bounded pointer back to it --
    `step_desc` (from architect.parse_steps) is what actually carries
    this step's own instructions, so the model doesn't need the other
    steps' content to do its one job.
    """
    task_for_step = (
        task if total_steps <= 1 else
        f"(part of a larger task, split into {total_steps} steps -- your job this turn is ONLY "
        f"the step below; ignore anything else the larger task may have mentioned)\n"
        f"{task[:300]}{'…' if len(task) > 300 else ''}"
    )
    if focused:
        text = f"{task_for_step}\n\n[YOUR ONLY JOB RIGHT NOW -- step {step_index + 1} of {total_steps}]\n{step_desc}"
    else:
        text = (
            f"{task_for_step}\n\n"
            f"[{architect.CODENAME}'s full plan, for context only -- do NOT attempt the whole thing at "
            f"once]\n{plan}\n\n"
            f"[YOUR ONLY JOB RIGHT NOW -- step {step_index + 1} of {total_steps}]\n{step_desc}"
        )
    if known_issues:
        issues_block = "\n".join(f"- {d}" for d in known_issues)
        text += (
            f"\n\n[Confirmed issues from earlier review(s) -- {tester.CODENAME} found these "
            f"SPECIFIC, real problems before. The new implementation must actually fix them, "
            f"not just restate the original request. If an issue above describes the wrong "
            f"STRUCTURE or approach (e.g. the wrong kind of visual/behavior entirely, not a "
            f"missing detail on an otherwise-right approach), REMOVE or REPLACE the prior "
            f"code responsible for it -- do not leave it in place and just add more code "
            f"alongside it. Diagnosed live: a black-hole visualization task's own plan called "
            f"for a procedurally-rendered warped disk, but the coder's first attempt instead "
            f"built an unrelated N-body orbiting-particle simulation; every later redesign and "
            f"retry kept patching cosmetic details onto that same wrong particle code instead "
            f"of tearing it out, so the required disk shape was never actually produced even "
            f"after 16 cycles.]\n{issues_block}"
        )
    return text


def _feedback_task_text(source: str, detail: str) -> str:
    """
    Per the user's explicit request: every same-step retry -- not just a
    hard runtime crash (see _runtime_error_task_text) -- must be maximally
    incremental, scoped to the ONE problem {source} just found, nothing
    else. An EARLIER version of this also appended every other
    accumulated known_issue ("Also still outstanding from earlier
    review(s): ...") to every single retry -- reasonable for NOT losing
    track of confirmed bugs across a redesign (that purpose is still
    served: see _coder_task_text's own known_issues block, used when
    starting a fresh step or a fresh plan), but it worked against "fix
    one thing at a time" for the common case of simply retrying the SAME
    step -- a model already struggling to finish one fix doesn't need
    three others listed alongside it as homework.
    """
    return (
        f"[ISOLATED FIX -- {source} reviewed your last attempt and found ONE specific problem. "
        f"Do NOT work on anything else from the task/step in this turn -- your ONLY job is to fix "
        f"this one thing.]\n\n"
        f"{source}'s finding: {detail}\n\n"
        f"Fix ONLY this. Once it's addressed, stop -- do not attempt any other part of the step."
    )


def _delete_files_for_restart(root: Path, changed_files: list[str]) -> list[str]:
    """
    Actually remove, from disk, every file BleedingEdge-Coder has touched so
    far this run -- used only when Hulkbuster-Tester/Rescue-User flags a
    FOUNDATIONAL violation (tester.Verdict.foundational_violation/
    user_gate.UserRuling.foundational_violation): the coder ignored a
    structural instruction from the plan and built something fundamentally
    different, not just something with a missing/wrong detail. Per the
    user's explicit request: in this specific case, patch-style retries
    never recover it -- the existing (wrong) code must be thrown away, not
    built around. Diagnosed live on a black-hole visualization task: the
    coder's very first attempt built an unrelated N-body orbiting-particle
    simulation instead of the architect-specified procedurally-rendered
    disk; every later redesign and retry just patched cosmetic details onto
    that same wrong code for 16 cycles, so the required shape was never
    actually produced.

    Best-effort and silent on any individual file -- a path that's already
    gone, or can't be removed, is simply skipped, not an error; returns
    only the paths actually deleted, for the next task text to name.

    Both call sites in run_task additionally guard this with `cycle <
    max_cycles` before calling it at all -- diagnosed live on a harder
    3-file synthetic challenge: a foundational-violation ruling on the
    LAST allowed cycle deleted the one file holding an already-correct
    fix, then the loop immediately ran out of budget with nothing left
    to rebuild it, turning a solved task into a destroyed one. On the
    last cycle there is no next coder turn to actually use the fresh
    start this buys -- so the guard just leaves the (possibly still
    wrong, but at least present) file in place and falls through to the
    ordinary feedback path instead, exactly as if this had been an
    ordinary CHALLENGE/rejection rather than a foundational one.
    """
    deleted = []
    for f in changed_files:
        if f.endswith(" (deleted)"):  # tester.snapshot's own diff already marks these gone
            continue
        path = root / f
        try:
            if path.is_file():
                path.unlink()
                deleted.append(f)
        except OSError:
            pass
    return deleted


def _foundational_restart_task_text(
    task: str, plan: str, step_desc: str, step_index: int, total_steps: int,
    violation_detail: str, deleted_files: list[str],
) -> str:
    """
    Companion to _delete_files_for_restart: the coder's next prompt for a
    FOUNDATIONAL violation must be a fresh start, not an isolated patch
    like _feedback_task_text -- and per the user's explicit request, it
    must say explicitly what NOT to do, not just what's missing, since the
    whole point is the wrong approach must not simply be rebuilt in a
    slightly different shape.
    """
    deleted_note = (
        f"The previous implementation ({', '.join(deleted_files)}) has just been DELETED -- it is "
        f"gone, not merely wrong. There is nothing to patch; write this from nothing."
        if deleted_files else
        "The previous implementation's approach must not be reused, even though its files may still "
        "be present -- treat this as starting from nothing."
    )
    task_for_step = (
        task if total_steps <= 1 else
        f"(part of a larger task, split into {total_steps} steps -- your job this turn is ONLY "
        f"the step below; ignore anything else the larger task may have mentioned)\n"
        f"{task[:300]}{'…' if len(task) > 300 else ''}"
    )
    # Mark2-Architect's plan is exactly what got ignored -- re-include it
    # here (unlike the ordinary isolated-fix retry, which omits it) so the
    # fresh attempt actually sees the structural instruction it must now
    # follow, not just the one step in isolation.
    plan_block = f"\n\n[Mark2-Architect's plan, for context]\n{plan}" if total_steps > 1 else ""
    return (
        f"[FRESH START -- this is NOT a patch, see below]\n{deleted_note}\n\n"
        f"WHAT NOT TO DO (the exact mistake just confirmed -- do not reproduce this in any form, "
        f"even restructured or renamed): {violation_detail}\n\n"
        f"{task_for_step}{plan_block}\n\n"
        f"[YOUR ONLY JOB RIGHT NOW -- step {step_index + 1} of {total_steps}]\n{step_desc}\n\n"
        f"Build this step from scratch, following the plan above -- not the discarded approach "
        f"described in WHAT NOT TO DO."
    )


def _runtime_error_task_text(task: str, test_output: str) -> str:
    """
    Per the user's own request: when the previous attempt CRASHED with a
    real interpreter error (tester.Verdict.is_runtime_error -- the
    deterministic _runtime_failure_reason gate, not an LLM opinion), hand
    BleedingEdge-Coder a retry scoped to ONLY that crash, with the exact
    traceback attached (_feedback_task_text's isolated framing is also
    maximally narrow, but has no traceback to show -- a crash's exact
    error text is worth including verbatim here instead of paraphrasing
    it through an LLM's own verdict prose). One small thing at a time:
    make it run again, nothing else, before resuming the rest of the step.
    """
    return (
        f"[ISOLATED BUGFIX -- the program CRASHED when actually run just now. Do NOT work on "
        f"anything else from the task/plan in this turn -- your ONLY job is to make it run again "
        f"without this specific error.]\n\n"
        f"Original task (context only, do not act on the rest of it yet): {task}\n\n"
        f"Exact error from actually running the program:\n{test_output}\n\n"
        f"Fix ONLY this crash. Once the program runs without it, stop -- do not attempt any other "
        f"plan item in this same turn."
    )


_FALSE_NO_CHANGES_PREFIXES = (
    "⚠️ **No files were actually modified.**",
    "⚠️ **File edits were attempted but every one failed",
)


def _correct_false_no_changes_banner(answer: str, changed_files: list[str]) -> str:
    """
    Regression: diagnosed live on a synthetic bug-fix challenge -- the
    actual fix landed correctly in an EARLIER cycle, Hulkbuster-Tester
    verified it against real test evidence, and Rescue-User approved it.
    But the LAST cycle's own BleedingEdge-Coder sub-call made no edit of
    its own (correctly -- nothing was left to fix) and its local, per-call
    cli.agent.run()._finalize banner ("No files were actually modified...")
    only tracks THAT call's own edit attempts, with no visibility into
    earlier cycles -- so the task's final, approved answer opened with a
    flatly false "nothing was changed" claim, even though changed_files
    (diffed against before_snapshot, taken once before the very first
    cycle -- see run_task's own before_snapshot) proves real files WERE
    changed over the course of this task. Same principle the rest of this
    module already applies (trust the deterministic snapshot diff over
    any single turn's own claimed text, e.g. the step_desc-and-not-
    changed_files gate in tester.review): if the raw answer opens with
    one of these known false-negative banners while changed_files says
    otherwise, replace it with an accurate one instead of forwarding a
    self-contradicting result onward.

    Second, more serious regression, diagnosed live on a harder 3-file
    challenge: leaving this correction for only the FINAL returned answer
    wasn't enough. Mid-task, an uncorrected banner is handed straight to
    Hulkbuster-Tester's evidence and Rescue-User's prompt every cycle --
    and Rescue-User, reading "no actual code changes were made" at face
    value, wrote "FOUNDATIONAL VIOLATION" into its own rejection (a
    reasonable reading of what it was shown: a correct fix is
    indistinguishable from a wrong-foundation non-fix if the model's own
    narration insists nothing happened). That one word triggers run_task's
    delete-and-restart escalation (_delete_files_for_restart) -- which
    deleted the file holding the already-correct fix, on the LAST of 10
    cycles, with no budget left to rebuild it, destroying an otherwise-
    solved task. This is now called right after BleedingEdge-Coder's (or
    Mark42-Artist's) turn produces `answer`, BEFORE it's shown to
    Hulkbuster-Tester or Rescue-User at all -- not just at the end.
    Idempotent: once corrected, the text no longer starts with a known
    false-negative prefix, so a later call (e.g. at the final return) is
    a no-op.

    Third regression, diagnosed live on a follow-up LRU-cache challenge:
    the first fix for the above only PREPENDED a disclaimer ("do NOT
    treat the banner below as evidence...") while still forwarding the
    literal false banner sentence afterward. A small local model doesn't
    reliably weigh a disclaimer against a flat contradiction sitting a
    few lines below it in the same message -- it kept re-deriving "the
    text says no files were modified" on its own and calling that a
    FOUNDATIONAL VIOLATION regardless of the disclaimer, deleting a
    correct fix twice in one run. The robust fix is to not show the
    false sentence at all: strip the banner (and its own explanatory
    clause) out of `answer` entirely and keep only whatever real content
    followed it, rather than arguing with the model about which half of
    a self-contradictory message to believe.
    """
    if not changed_files:
        return answer
    stripped = answer.lstrip()
    if not stripped.startswith(_FALSE_NO_CHANGES_PREFIXES):
        return answer
    _, sep, remainder = stripped.partition("\n\n---\n\n")
    correction = (
        f"✅ {', '.join(changed_files)} were actually changed on disk earlier this task, "
        f"verified by a real before/after file snapshot."
    )
    if sep and remainder.strip():
        return correction + "\n\n---\n\n" + remainder
    return correction


def _final_answer_for_approval(answer: str, verdict: "tester.Verdict") -> str:
    """Final-return-time application of _correct_false_no_changes_banner
    (see its own docstring) -- kept as its own call site, alongside the
    mid-cycle one in run_task, as defense in depth: idempotent either way,
    since a banner already corrected mid-cycle no longer matches the
    prefixes this checks for."""
    return _correct_false_no_changes_banner(answer, verdict.changed_files)


def _more_cycles_suggestion(verdict: "tester.Verdict", steps: list[str], step_index: int) -> tuple[str, int]:
    """
    Honest, state-based suggestion for run_task's give-up prompt (see
    user_gate.ask_for_more_cycles) -- never a blind guess. Two distinct
    cases, each needing different, honest framing:
      1. The plan itself still has unfinished steps -- more cycles are
         plausibly just what's needed to get through them, so suggest
         roughly one cycle per remaining step (capped so the suggestion
         is never silly either way).
      2. Every step is already attempted (the CURRENT, final step keeps
         failing the same check after repeated redesigns) -- more cycles
         alone may not fix a genuinely recurring problem; say so plainly
         rather than oversell a bigger number as a guaranteed fix.
    Returns (suggestion text, suggested cycle count) -- the human sees
    both and may type any other number instead.
    """
    remaining = max(len(steps) - step_index, 0)
    if remaining > 1:
        suggested = min(max(remaining, _MIN_SUGGESTED_EXTRA_CYCLES), _MAX_SUGGESTED_EXTRA_CYCLES)
        return (
            f"Suggestion: {remaining} of {len(steps)} plan step(s) are still unfinished -- "
            f"about {suggested} more cycle(s) may be enough to get through them.",
            suggested,
        )
    return (
        f"Suggestion: the squad kept failing the same check after repeated attempts and "
        f"redesigns ({verdict.detail[:200]!r}) -- more cycles alone may not fix a genuinely "
        f"recurring issue like this; simplifying the task or its reference requirements may "
        f"help more than just retrying. A handful more cycles can still be worth a try.",
        5,  # a modest default -- NOT _MAX_SUGGESTED_EXTRA_CYCLES, since more cycles are
            # explicitly NOT the confident fix in this branch
    )


async def run_task(
    task: str, codebase_ctx: str, root: Path, language: str, conversation: list[dict],
    confirm_edit, config: dict, *, images: list[dict] | None = None, interactive: bool = True,
    tester_enabled: bool = True,
) -> str:
    """
    Run `task` through the full squad pipeline. Falls straight through to
    BleedingEdge-Coder alone (no Gatherer/Spec/Architect/Tester/User) for
    plain questions, or when `tester_enabled` is False.
    """
    model = config["model"]
    # See cli.agent.run's own `protected_files` docstring: root-relative
    # paths the Coder must never touch for this task, enforced as a hard
    # pre-dispatch guard rather than left to prose in `task` alone.
    protected_files = config.get("protected_files")
    max_cycles = config.get("max_cycles", DEFAULT_MAX_CYCLES)
    vlm_model = config.get("vlm_model") or user_gate.DEFAULT_VLM_MODEL
    # See _coder_context_budget's own docstring for the regression this
    # prevents -- an external coder server's own, smaller ctx window
    # (-c/--ctx-size) otherwise gets silently exceeded by a conversation
    # allowed to grow toward the squad's own (often much larger) budget.
    coder_context_budget = _coder_context_budget(config)
    if coder_context_budget < config["context_budget"]:
        console.print(
            f"  [dim]BleedingEdge-Coder's context budget capped to "
            f"{coder_context_budget // 4:,} tok to match its external server's own "
            f"configured context window (was {config['context_budget'] // 4:,} tok)[/]"
        )

    if not tester_enabled or coding_agent._looks_like_question(task):
        coder_model = await _ensure_role(config, "coder")
        return await coder.implement(
            task, codebase_ctx, root, language, conversation,
            model=coder_model, max_tokens=config["max_tokens"], max_rounds=config["max_rounds"],
            context_budget=coder_context_budget, confirm_edit=confirm_edit, images=images,
            protected_files=protected_files,
        )

    await _ensure_role(config, "gatherer")
    gatherer_model, _ = _role_model(config, "gatherer")
    console.print(f"\n[bold cyan]🔰 {scout.CODENAME} gathering information…[/]")
    findings = await scout.gather(task, None, model=gatherer_model, max_tokens=config["max_tokens"], root=root)

    await _ensure_role(config, "spec")
    spec_model, _ = _role_model(config, "spec")
    console.print(f"\n[bold cyan]📋 {spec.CODENAME} writing the Definition of Done…[/]")
    done_spec = await spec.define(task, findings, codebase_ctx, root,
                                   model=spec_model, max_tokens=config["max_tokens"], images=images)

    before_snapshot = tester.snapshot(root)
    plan: str | None = None
    steps: list[str] = []  # architect.parse_steps(plan) -- driven one at a time, see below
    step_index = 0
    architect_feedback: str | None = None
    task_text = ""
    pending_images = images
    answer = ""
    verdict: "tester.Verdict | None" = None
    coder_attempts_this_plan = 0  # attempts against the CURRENT STEP of the current plan
    # Consecutive cycles tester.review()'s own interactive-play gate has hard-
    # CHALLENGEd this step for lack of play evidence (see cli.tester.
    # MAX_PLAY_VERIFICATION_RETRIES, which this is compared against) -- reset
    # at the SAME two points as coder_attempts_this_plan, for the same reason:
    # a play failure against a step that's since advanced or been redesigned
    # proves nothing about the NEW context.
    play_verification_failures = 0
    architect_redesigns_this_findings = 0
    known_issues: list[str] = []  # confirmed problems, accumulated across the whole run (see _coder_task_text)
    # Mark42-Artist's own retry feedback for the CURRENT asset-
    # generation step -- unlike BleedingEdge-Coder, which gets Hulkbuster-
    # Tester's CHALLENGE detail folded into its next task_text via
    # _feedback_task_text, an asset step re-read the SAME original brief
    # verbatim on every retry with zero course-correction (diagnosed live: a
    # ball-sprite brief CHALLENGEd for "missing the required white outer
    # ring" was resubmitted completely unchanged -- a blind reroll, not a
    # guided fix). Reset to None whenever the step actually advances (PASS)
    # or the whole plan is redesigned -- same lifecycle as coder_attempts_
    # this_plan, since it's scoped to attempts against ONE step.
    asset_retry_feedback: str | None = None

    cycle = 0
    while True:
        cycle += 1
        if cycle > max_cycles:
            cycle -= 1  # this cycle never actually ran -- undo so a granted extension resumes cleanly
            # Regression this directly addresses: diagnosed live -- Rescue-
            # User only ever gets a turn when Hulkbuster-Tester actually
            # PASSes. On a run where Tester never once agrees, the human
            # never got a chance to look at the actual result themselves
            # before the squad reported failure -- give them one final look
            # (including launching the app, see
            # cli.user_gate._launch_for_viewing) rather than silently
            # giving up with no human touchpoint. Skipped when the LAST
            # verdict was already PASS (the user already reviewed and
            # rejected it THIS cycle, above -- asking again would just
            # repeat that same prompt).
            if interactive and verdict is not None and verdict.verdict != "PASS":
                console.print(f"\n[bold yellow]🛡 {user_gate.CODENAME} — "
                              f"one last look before giving up…[/]")
                final_ruling = await user_gate.review_interactive(
                    task, answer, verdict, root, vlm_model=vlm_model, done_spec=done_spec,
                    play_report=verdict.play_report, play_required=verdict.play_required)
                if final_ruling.approved:
                    console.print(f"[bold green]🛡 {user_gate.CODENAME} says it's actually fine "
                                  f"-- accepting it.[/]")
                    user_gate._stop_launched_viewer()
                    return answer
                if final_ruling.feedback:
                    # Regression this directly addresses: diagnosed live --
                    # the human's final-look feedback ("check, take a
                    # screenshot and judge yourself") was being folded into
                    # the give-up MESSAGE but never actually acted on --
                    # the squad just stopped instead of trying again with
                    # genuinely new information a human just supplied
                    # (something no automated check could have produced,
                    # e.g. a visual judgment call). Carry it forward as a
                    # real Mark2-Architect redesign input if more cycles
                    # are actually granted below.
                    known_issues.append(final_ruling.feedback)
                    known_issues = known_issues[-MAX_KNOWN_ISSUES:]
                # Per the user's explicit request: don't just silently give
                # up (or grant one fixed, hidden bonus) -- honestly admit
                # the result isn't good enough and ask the human how many
                # MORE cycles to try, with a concrete, state-based
                # suggestion (see _more_cycles_suggestion) rather than a
                # blind guess. 0 (or declining/no interactive stdin) gives
                # up exactly as before this existed.
                suggestion, suggested_n = _more_cycles_suggestion(verdict, steps, step_index)
                extra_cycles = await user_gate.ask_for_more_cycles(suggestion, suggested_n)
                if extra_cycles > 0:
                    console.print(f"\n[bold cyan]🛠 continuing for {extra_cycles} more cycle(s)…[/]")
                    if final_ruling.feedback:
                        architect_feedback = (
                            f"{user_gate.CODENAME} looked at this themselves (the live-launched "
                            f"program included) and said it's still not right: {final_ruling.feedback}"
                        )
                    max_cycles += extra_cycles
                    continue
                extra = f"\n\nRescue-User's feedback: {final_ruling.feedback}" if final_ruling.feedback else ""
            else:
                extra = ""
            break
        if plan is None or architect_feedback is not None:
            is_redesign = architect_feedback is not None
            # Only ever tried on the FIRST pass, never a redesign -- if the
            # single-asset-step plan already failed once, Architect's real
            # judgment (not a repeat of the identical step) is what's
            # actually needed next, same as the normal escalation path.
            bypass_plan = None if is_redesign else _pure_asset_plan(done_spec)
            if bypass_plan is not None:
                console.print(f"\n[dim]⚡ {spec.CODENAME}'s Definition of Done names a single "
                               f"generated asset as the entire deliverable -- skipping "
                               f"{architect.CODENAME}, routing straight to the asset-generation "
                               f"step.[/]")
                plan = bypass_plan
            else:
                console.print(f"\n[bold cyan]🛠 {architect.CODENAME} "
                              f"{'revising' if architect_feedback else 'designing'}…[/]")
                # Regression: diagnosed live -- without this reset, the status
                # footer blended Mark2-Architect's redesign time INTO
                # BleedingEdge-Coder's next attempt (the only reset was after a
                # verdict failure, not before a redesign), making a slow
                # redesign look like part of an even slower coder attempt --
                # exactly the "one ever-growing figure" problem run_stats_reset
                # exists to prevent, just at a coarser granularity than needed.
                run_stats_reset()
                await _ensure_role(config, "architect")
                architect_model, _ = _role_model(config, "architect")
                plan = await architect.design(
                    task, findings, done_spec, codebase_ctx, root, feedback=architect_feedback,
                    model=architect_model, max_tokens=config["max_tokens"], images=images,
                )
            architect_feedback = None
            coder_attempts_this_plan = 0
            play_verification_failures = 0
            asset_retry_feedback = None
            # A redesign is a new approach -- re-split it into fresh steps and
            # start BleedingEdge-Coder over from the first one (see
            # architect.parse_steps; falls back to a single step when the
            # plan isn't "STEP n:"-formatted).
            steps = architect.parse_steps(plan, max_steps=_steps_cap(config))
            # Regression this fixes: diagnosed live -- a user-authored task
            # already laid out as several independently-complete "FIX 1
            # (...)" / "FIX 2 (...)" blocks (each with its own exact code)
            # still collapsed to ONE step whenever Mark2-Architect's own
            # plan failed to reproduce that structure as "STEP n:" markers
            # (e.g. it just said "apply the fixes exactly as given").
            # BleedingEdge-Coder then faced the ENTIRE multi-part task in a
            # single step -- precisely the "big task at once" a 9B model
            # chokes on. The task itself is at least as reliable a step
            # boundary as the architect's paraphrase of it, so when the
            # plan gives only one step but the raw task clearly has ≥2 of
            # its own STEP/FIX/PART markers (see architect._STEP_RE),
            # re-derive steps from the task directly instead.
            if len(steps) <= 1 and len(list(architect._STEP_RE.finditer(task))) >= 2:
                steps = architect.parse_steps(task, max_steps=_steps_cap(config))
            # Ensure the REMAINING global cycle budget can actually cover this
            # plan: a plan with N steps needs at least N cycles just to attempt
            # each step once, plus a little room for the (routine, often
            # legitimate) single retry Hulkbuster-Tester triggers on some
            # steps. Diagnosed live -- a 9-step plan against a flat
            # DEFAULT_MAX_CYCLES=10 ran out of budget after only 7 steps
            # because 3 of them needed one retry each; steps 8/9 were never
            # even attempted, through no fault of their own. Only ever grows
            # max_cycles, never shrinks it, and only kicks in for genuinely
            # multi-step plans -- a single-step plan (the common fallback
            # when Mark2-Architect's own plan has no "STEP n:" structure)
            # keeps today's behavior, and an explicitly configured max_cycles
            # is still honored exactly as before for it.
            if len(steps) > 1:
                min_cycles_needed = (cycle - 1) + len(steps) + max(1, len(steps) // 3)
                if min_cycles_needed > max_cycles:
                    max_cycles = min_cycles_needed
            step_index = 0
            task_text = _coder_task_text(task, plan, steps[step_index], step_index, len(steps), known_issues,
                                          focused=_coder_overridden(config))
            if is_redesign:
                # Regression this directly fixes: diagnosed live -- a
                # redesigned plan explicitly said "change disk.r to
                # disk._r", but BleedingEdge-Coder's very next tool call
                # was edit_file(old_string="disk._r", new_string="disk.r")
                # -- the OPPOSITE direction, reproducing an EARLIER cycle's
                # own (already-disproven) fix direction instead of following
                # the fresh instruction it had just been given. The
                # conversation still held that earlier cycle's real tool
                # calls going the other way, and the model anchored on
                # that familiar pattern over the explicit new one. A
                # redesign means the previous approach was WRONG -- carry
                # forward the task/plan/known_issues (already explicit in
                # task_text), not a transcript of disproven attempts that
                # can actively mislead the next one. Mutate in place
                # (not reassign) since the caller holds this exact list.
                conversation.clear()

        run_stats_reset()
        # Per the user's explicit request: a step is not ALWAYS code --
        # Mark2-Architect can mark one as needing generated game art
        # instead (see architect.parse_asset_marker/its own _SYSTEM
        # section). Checked fresh every cycle (not cached), so a step
        # that gets re-attempted after a CHALLENGE is re-routed exactly
        # the same way each time -- this role is never part of the fixed
        # pipeline, only invoked when a step actually calls for it.
        brief = architect.parse_asset_marker(steps[step_index])
        generated_asset_path: Path | None = None
        if brief is not None:
            # A TIMEOUT is not a content problem -- there's nothing in the
            # BRIEF to "fix", the job was just too slow for the budget, so
            # appending a "fix this specific problem" instruction below
            # would be actively misleading prompt text for this case.
            previous_timed_out = bool(asset_retry_feedback and "timed out after" in asset_retry_feedback)
            if asset_retry_feedback and not previous_timed_out:
                # Steer the RETRY -- see asset_retry_feedback's own
                # declaration for why a plain re-roll of the identical
                # brief isn't good enough (diffusion generation has no
                # memory of what Hulkbuster-Tester just rejected and why).
                brief = (f"{brief}. IMPORTANT: a previous attempt at this exact brief was rejected "
                         f"-- fix this specific problem this time: {asset_retry_feedback}")
            asset_base_url = _role_base_url(config, "artist")
            if not asset_base_url:
                # Degrade honestly -- same posture as every other sub-
                # agent's own-failure handling -- rather than crashing on
                # a None base_url, or silently skipping the step. Spelled
                # out as an actual next step (not just "not configured"),
                # since this is the single most common first-run gap: a
                # fresh jarvis-code checkout has no reason to already have
                # sd-server built/configured -- see cli.agent._missing_
                # binary_hint for the matching message when it IS
                # configured but the binary itself can't be found.
                answer = (f"(no \"artist\" entry configured in --model-config -- cannot generate "
                           f"this image asset: {brief!r}. Please install sd-server "
                           f"(https://github.com/leejet/stable-diffusion.cpp) and add an \"artist\" "
                           f"entry pointing at it -- see the README's 'Generated game art' section "
                           f"for a worked example.)")
                console.print(f"  [bold red]{answer}[/]")
            else:
                await _ensure_role(config, "artist")
                console.print(f"\n[bold cyan]🎨 {artist.CODENAME} generating step "
                              f"{step_index + 1}/{len(steps)}… (cycle {cycle}/{max_cycles})[/]")
                answer = await artist.generate(
                    brief, root, base_url=asset_base_url,
                    generation_params=_role_generation_params(config, "artist"),
                    native_alpha=_role_native_alpha(config, "artist"),
                )
                if not answer.startswith("("):
                    # Fold the produced path into known_issues (reused as a
                    # general "things the next step needs to know" channel,
                    # not just confirmed problems) so a LATER code step --
                    # e.g. "load assets/knight.png and blit it" -- knows the
                    # real filename Mark42-Artist actually chose (see
                    # cli.artist._slugify).
                    note = f"{artist.CODENAME} produced: {answer}"
                    if note not in known_issues:
                        known_issues.append(note)
                        known_issues = known_issues[-MAX_KNOWN_ISSUES:]
                    # Give Hulkbuster-Tester the actual pixels, not just a
                    # filename -- see tester.review's own docstring for the
                    # live-diagnosed gap this closes (a blurry/incoherent
                    # generated image otherwise passed on file-existence
                    # alone, since _capture_pygame_screenshot never fires
                    # for a changed .png, only a changed .py script).
                    generated_asset_path = root / answer
            conversation.append({"role": "assistant", "content": f"[asset generation step] {answer}"})
        else:
            coder_model = await _ensure_role(config, "coder")
            console.print(f"\n[bold cyan]⚔ {coder.CODENAME} implementing step {step_index + 1}/{len(steps)}… "
                          f"(cycle {cycle}/{max_cycles})[/]")
            answer = await coder.implement(
                task_text, codebase_ctx, root, language, conversation,
                model=coder_model, max_tokens=config["max_tokens"], max_rounds=config["max_rounds"],
                context_budget=coder_context_budget, confirm_edit=confirm_edit, images=pending_images,
                protected_files=protected_files,
            )
            pending_images = None  # only ever attached to the first coder turn of a fresh conversation
        # See _correct_false_no_changes_banner's own docstring (second
        # regression): fix a misleading "no files were modified" banner
        # in `answer` BEFORE Hulkbuster-Tester or Rescue-User ever see it
        # this cycle -- a cheap extra snapshot diff against before_
        # snapshot, independent of (and before) tester.review()'s own.
        answer = _correct_false_no_changes_banner(
            answer, tester._diff_snapshots(before_snapshot, tester.snapshot(root)))
        coder_attempts_this_plan += 1
        is_final_step = step_index == len(steps) - 1

        await _ensure_role(config, "tester")
        tester_model, _ = _role_model(config, "tester")
        # Ensured here (not just later at the normal User turn) because
        # tester.review() itself may need the "user" model/server resident
        # RIGHT NOW to actually play the final-step program (see
        # _role_interactive_play/cli.user_gate.play_and_report) -- a no-op
        # unless a project has opted in.
        #
        # Guarded to real, final CODE steps only -- diagnosed live: this
        # used to run unconditionally, so an ASSET-generation step (no
        # program to play at all -- it produces an image/video file, not
        # something with keys/mouse input) still paid the full cost of
        # unloading the coder's context and spawning the "user" role's own
        # external server (e.g. UI-TARS), every single cycle, even when
        # that step's answer already made play-verification moot (a zero-
        # file-changed timeout, say) -- pure waste, tester.review()'s own
        # play_required computation already ANDs interactive_play with
        # user_play_model/base_url, so passing None here for a step that
        # was never going to use it is a no-op for correctness, not a
        # behavior change for any step that DOES qualify.
        user_model: str | None = None
        user_base_url: str | None = None
        if is_final_step and brief is None and _role_interactive_play(config, "user"):
            await _ensure_role(config, "user")
            user_model, _ = _role_model(config, "user")
            # Falls back to LM Studio's own fixed local endpoint when "user"
            # has no dedicated "base_url" of its own -- i.e. it's a normal
            # LM-Studio-managed model (swapped in via _ensure_role just
            # above, same as every other role), not a separate externally-
            # managed server like UI-TARS was. play_and_report's own
            # generated harness is a STANDALONE subprocess with no access
            # to this process's agent.LMSTUDIO_URL global, so it needs this
            # URL spelled out explicitly regardless of which case applies.
            user_base_url = _role_base_url(config, "user") or coding_agent._DEFAULT_LMSTUDIO_URL
        decision_role = _decision_role(config)
        # tester.review() prints its own "reviewing…" announcement.
        verdict = await tester.review(
            task, answer, root, before_snapshot, conversation,
            model=tester_model, max_tokens=config["max_tokens"], done_spec=done_spec,
            step_desc=steps[step_index], is_final_step=is_final_step, images=images,
            generated_asset_path=generated_asset_path,
            interactive_play=_role_interactive_play(config, "user"),
            user_play_model=user_model, user_play_base_url=user_base_url,
            play_verification_failures=play_verification_failures,
            decision_model=decision_role[0] if decision_role else None,
            decision_base_url=decision_role[1] if decision_role else None,
        )
        # Track regardless of PASS/CHALLENGE -- review()'s own post-cap
        # fallthrough (see MAX_PLAY_VERIFICATION_RETRIES) can still PASS
        # while play_verification_failed is True, and that still needs to
        # count toward the streak for consistency with coder_attempts_
        # this_plan's own always-incremented style.
        if verdict.play_verification_failed:
            play_verification_failures += 1

        if verdict.verdict == "PASS" and not is_final_step:
            # This step is done but the plan has more -- advance to the
            # next one WITHOUT involving Rescue-User yet (same as today,
            # the human only ever signs off on the FINAL result).
            console.print(f"\n[green]🧪 {tester.CODENAME}:[/] step {step_index + 1}/{len(steps)} done -- "
                           f"{verdict.detail}")
            step_index += 1
            coder_attempts_this_plan = 0
            play_verification_failures = 0
            asset_retry_feedback = None
            task_text = _coder_task_text(task, plan, steps[step_index], step_index, len(steps), known_issues,
                                          focused=_coder_overridden(config))
            if _coder_overridden(config):
                # Regression this directly fixes: diagnosed live -- with a
                # separate, weaker coder model, each PRIOR step's full
                # tool-call history (every sed/read_file call, every
                # BLOCKED guard it tripped) stayed in `conversation` and
                # was resent on EVERY later step too, since conversation
                # is otherwise only cleared on a redesign (see above) --
                # not between steps of the SAME plan. That stale history
                # alone pushed the per-turn prompt size up and ate into
                # the cumulative-read budget before the step even started,
                # for a model that already struggles to stay productive
                # within a much smaller context. Each step is independent
                # by construction (one scoped fix -- see architect._SYSTEM
                # and _split_bundled_step), so starting fresh costs
                # nothing but a few repeated reads of the target file.
                conversation.clear()
            run_stats_reset()
            continue

        if verdict.verdict != "PASS":
            known_issues.append(verdict.detail)
            known_issues = known_issues[-MAX_KNOWN_ISSUES:]
            if brief is not None:
                # Give the RETRY of THIS SAME asset step something concrete
                # to act on -- see asset_retry_feedback's own declaration
                # above for the regression this fixes. Read in the asset-
                # generation branch, next time this step_index comes
                # around (same step -- cleared only on PASS/redesign).
                asset_retry_feedback = verdict.detail
            print_labeled_markdown(f"\n[bold red]🧪 {tester.CODENAME} challenges:[/]", verdict.detail)
            if coder_attempts_this_plan >= CODER_ATTEMPTS_PER_PLAN:
                architect_redesigns_this_findings += 1
                if architect_redesigns_this_findings > ARCHITECT_REDESIGNS_PER_FINDINGS:
                    await _ensure_role(config, "gatherer")
                    gatherer_model, _ = _role_model(config, "gatherer")
                    console.print(f"\n[bold cyan]🔰 {scout.CODENAME} "
                                  f"re-gathering -- the squad kept getting stuck…[/]")
                    findings = await scout.gather(
                        task,
                        f"{tester.CODENAME} still challenges the implementation after repeated "
                        f"redesigns: {verdict.detail}",
                        model=gatherer_model, max_tokens=config["max_tokens"], root=root,
                    )
                    # Fresh findings may change what "done" should even mean --
                    # re-derive the Definition of Done alongside them (NOT on
                    # every redesign in between; see spec.define's docstring).
                    await _ensure_role(config, "spec")
                    spec_model, _ = _role_model(config, "spec")
                    console.print(f"\n[bold cyan]📋 {spec.CODENAME} revising the Definition of Done…[/]")
                    done_spec = await spec.define(task, findings, codebase_ctx, root,
                                                   model=spec_model, max_tokens=config["max_tokens"], images=images)
                    architect_redesigns_this_findings = 0
                architect_feedback = (
                    f"{tester.CODENAME} still challenges the implementation after "
                    f"{coder_attempts_this_plan} attempt(s): {verdict.detail}"
                )
            elif verdict.foundational_violation and cycle < max_cycles:
                deleted = _delete_files_for_restart(root, verdict.changed_files)
                if deleted:
                    console.print(f"  [dim]🗑 deleted {', '.join(deleted)} -- foundational "
                                   f"violation, restarting this step from scratch[/]")
                task_text = _foundational_restart_task_text(
                    task, plan, steps[step_index], step_index, len(steps), verdict.detail, deleted)
                conversation.clear()  # same reasoning as the redesign path's own conversation.clear()
            elif verdict.is_runtime_error and verdict.test_output:
                task_text = _runtime_error_task_text(task, verdict.test_output)
            else:
                task_text = _feedback_task_text(tester.CODENAME, verdict.detail)
            run_stats_reset()
            continue

        print_labeled_markdown(f"\n[green]🧪 {tester.CODENAME}:[/]", verdict.detail)
        await _ensure_role(config, "user")
        user_model, _ = _role_model(config, "user")
        if generated_asset_path is not None:
            # Surfaced again HERE, not just once in Mark42-Artist's own
            # earlier "saved ..." line (easy to miss, scrolled past by
            # Hulkbuster-Tester's own review in between)
            # -- per the user's explicit request, right where they're
            # about to be asked to look at and sign off on it, so the
            # path to actually open (e.g. via @mention + "open it") is
            # immediately at hand rather than requiring a scroll back.
            console.print(f"  [dim]📄 generated asset: {answer}[/]")
        console.print(f"\n[bold green]🛡 {user_gate.CODENAME} reviewing…[/]")
        ruling = await (
            user_gate.review_interactive(task, answer, verdict, root, vlm_model=vlm_model, done_spec=done_spec,
                                          play_report=verdict.play_report, play_required=verdict.play_required)
            if interactive else
            user_gate.review_headless(task, answer, verdict, model=user_model,
                                       max_tokens=config["max_tokens"], done_spec=done_spec,
                                       root=root, images=images, play_report=verdict.play_report,
                                       play_required=verdict.play_required,
                                       decision_model=decision_role[0] if decision_role else None,
                                       decision_base_url=decision_role[1] if decision_role else None)
        )
        if ruling.approved:
            user_gate._stop_launched_viewer()
            return _final_answer_for_approval(answer, verdict)

        print_labeled_markdown(f"[bold yellow]🛡 {user_gate.CODENAME} requests changes:[/]", ruling.feedback)
        known_issues.append(ruling.feedback)
        known_issues = known_issues[-MAX_KNOWN_ISSUES:]
        if ruling.foundational_violation and cycle < max_cycles:
            deleted = _delete_files_for_restart(root, verdict.changed_files)
            if deleted:
                console.print(f"  [dim]🗑 deleted {', '.join(deleted)} -- foundational "
                               f"violation, restarting this step from scratch[/]")
            task_text = _foundational_restart_task_text(
                task, plan, steps[step_index], step_index, len(steps), ruling.feedback, deleted)
            conversation.clear()
        else:
            task_text = _feedback_task_text("the user", ruling.feedback)
        run_stats_reset()
        # A user rejection feeds back as the next cycle's coder attempt,
        # same as a tester challenge would -- it counts toward the same
        # CODER_ATTEMPTS_PER_PLAN budget (already incremented above), so a
        # user who keeps rejecting the same plan still escalates to
        # Mark2-Architect rather than looping on BleedingEdge-Coder forever.

    console.print(
        f"\n[bold red]⚠ the squad could not converge[/] on a solution "
        f"{tester.CODENAME} and {user_gate.CODENAME} both accept, after {max_cycles} cycle(s)."
    )
    user_gate._stop_launched_viewer()
    return (
        f"⚠️ **Not actually completed -- {tester.CODENAME} and/or the user never fully signed off, "
        f"after {max_cycles} cycle(s).**\n\nLast attempt's answer:\n{answer}{extra}"
    )
