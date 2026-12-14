"""
Rescue-User: the human-in-the-loop gate, final stage of the squad pipeline
(see cli.squad). Once Hulkbuster-Tester passes an implementation, Rescue-User
asks the actual person at the keyboard whether the solution is good enough
-- named after Pepper Potts' suit, the one squad member that is a person,
not a reasoning step. When there's no human available (a headless run with
no attached terminal), an AI stand-in plays the same role -- but since
there's no way for an AI "user" to keep rejecting things forever the way a
real person legitimately might, callers cap it to one round of pushback
before deferring to Hulkbuster-Tester's PASS (see cli.squad).

Unlike the other four squad roles (which all reason/tool-call on one shared
model, see cli.squad), Rescue-User is deliberately lightweight: no tool
loop, just a plain prompt for approval/feedback. The one exception is
images -- you can paste a screenshot (Ctrl+V) into your feedback, and it's
captioned by a small, dedicated vision-language model (DEFAULT_VLM_MODEL,
e.g. moondream-2b) rather than the shared squad model, so a quick "this
looks wrong" screenshot gets turned into a grounded, concrete description
before it's cascaded back to Hulkbuster-Tester/BleedingEdge-Coder as text.

For a standalone GUI/animation script, review_interactive also LAUNCHES it
for real (no dummy display driver, unlike Hulkbuster-Tester's own
evidence-gathering) before asking for feedback -- see _launch_for_viewing.
Hulkbuster-Tester/BleedingEdge-Coder are responsible for the program
actually RUNNING (no crash); actually LOOKING at it is Rescue-User's job,
per explicit user request.
"""
from __future__ import annotations

import asyncio
import base64
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.key_binding import KeyBindings

from . import agent as coding_agent
from . import spec
from . import tester as tester_mod
from . import tools as cli_tools
from .ui import console, run_stats_update_ctx, run_stats_update_model

CODENAME = "Rescue-User"
DEFAULT_VLM_MODEL = "moondream-2b-2025-04-14"

_MENTION_RE = re.compile(r'@([\w./\-]+)')

# review_headless's strict 3-line output contract (see _AI_PERSONA_SYSTEM): the
# "Approve:" line is searched for ANYWHERE in the response, not required to be
# the first thing said, and the LAST match wins -- a reasoning model often
# states its real decision ("Approve: Yes") partway through a longer narration
# and then keeps rambling past it; requiring the answer to be the literal first
# token threw away a perfectly good, already-reached decision. Diagnosed live:
# a response that read "...I should approve... Wait, let me re-check... Approve:
# Yes" was previously treated as completely unparseable (the old check was
# text.upper().startswith(("APPROVE", "REQUEST CHANGES"))) even though the
# actual verdict was right there.
_APPROVE_FIELD_RE = re.compile(r'approve\s*:\s*(yes|no)', re.IGNORECASE)
_REQUEST_CHANGES_FIELD_RE = re.compile(r'request changes\s*:\s*(.+)', re.IGNORECASE)
_ADDITIONAL_COMMENTS_FIELD_RE = re.compile(r'additional comments\s*:\s*(.+)', re.IGNORECASE)
_NA_VALUES = {"n/a", "na", "none", "-", ""}


def _parse_structured_verdict(text: str) -> UserRuling | None:
    """
    Extract a UserRuling from `text` per _AI_PERSONA_SYSTEM's 3-line
    contract ("Approve: Yes/No" / "Request changes: ..." /
    "Additional comments: ..."), searching the WHOLE text rather than
    requiring these to be the first thing said. Returns None if no
    "Approve: Yes/No" is found anywhere -- genuinely unparseable, the
    caller's own retry/fallback applies.
    """
    approve_matches = list(_APPROVE_FIELD_RE.finditer(text))
    if not approve_matches:
        return None
    approved = approve_matches[-1].group(1).lower() == "yes"

    def _last_field(pattern: re.Pattern) -> str | None:
        matches = list(pattern.finditer(text))
        if not matches:
            return None
        value = matches[-1].group(1).strip().rstrip(".")
        return None if value.lower() in _NA_VALUES else value

    parts = []
    request_changes = _last_field(_REQUEST_CHANGES_FIELD_RE)
    if request_changes:
        parts.append(f"Request changes: {request_changes}")
    additional_comments = _last_field(_ADDITIONAL_COMMENTS_FIELD_RE)
    if additional_comments:
        parts.append(f"Additional comments: {additional_comments}")
    feedback = " ".join(parts) if parts else ("Approved." if approved else "Changes requested.")
    return UserRuling(approved=approved, feedback=feedback)


@dataclass
class UserRuling:
    approved: bool
    feedback: str = ""


def _review_bindings(root: Path) -> KeyBindings:
    kb = KeyBindings()

    @kb.add("c-v")   # Ctrl+V → attach a clipboard IMAGE as an @mention; no-op otherwise
    def _paste_image(event):
        rel = cli_tools.grab_clipboard_image(root)
        if rel:
            event.current_buffer.insert_text(f"@{rel} ")

    return kb


async def _caption_screenshot(rel_path: str, root: Path, *, model: str) -> str | None:
    """
    Turn a pasted/mentioned image into a short, grounded caption via the
    small VLM, focused on anything that looks visibly wrong -- or None if
    the path isn't a real viewable image or the VLM call fails (never
    raises; a missing caption just means the feedback goes through as
    plain text instead).
    """
    full = (root / rel_path)
    if not full.is_file() or not cli_tools.is_viewable_media(full):
        return None
    result = cli_tools.view_image(rel_path, root)
    if not result.startswith(cli_tools.VIEW_IMAGE_MARKER):
        return None  # view_image returned an "[error: ...]" string
    mime, _, b64 = result[len(cli_tools.VIEW_IMAGE_MARKER):].partition("|")

    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": (
                "Describe what's shown in this screenshot in 1-2 concise, factual sentences. "
                "If something looks visually broken, wrong, or unexpected, say exactly what and "
                "where.")},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]},
    ]
    try:
        run_stats_update_ctx(coding_agent._ctx_chars(messages))
        run_stats_update_model(model)
        text, _, _ = await coding_agent._stream_llm(
            {"model": model, "temperature": 0.1, "max_tokens": 200, "messages": messages})
        return (text or "").strip() or None
    except Exception:
        return None


async def _resolve_feedback(raw: str, root: Path, vlm_model: str | None) -> str:
    """
    If `raw` mentions a pasted image (@<path>) and a VLM is available,
    replace the mention with a grounded caption so Hulkbuster-Tester/
    BleedingEdge-Coder (both text-only consumers of this feedback) get
    concrete detail instead of an unresolvable @path token.
    """
    m = _MENTION_RE.search(raw)
    if not m or not vlm_model:
        return raw
    caption = await _caption_screenshot(m.group(1), root, model=vlm_model)
    if not caption:
        return raw
    without_mention = (raw[:m.start()] + raw[m.end():]).strip()
    prefix = f"{without_mention}\n\n" if without_mention else ""
    return f"{prefix}[Screenshot shows]: {caption}"


def _launch_for_viewing(root: Path, changed_files: list[str] | None) -> str | None:
    """
    Regression this directly addresses: diagnosed live -- Hulkbuster-Tester
    can only ever see text evidence (file diffs, exit codes, stdout/stderr)
    for a GUI/animation program; it deliberately runs everything under
    SDL_VIDEODRIVER=dummy specifically so automated review never pops up a
    real window. But that means the ACTUAL visual result (does the
    accretion disk look right? does anything render at all?) was never
    seen by anyone unless Rescue-User went and ran it manually themselves
    -- which, per the user, should be expected to happen automatically as
    part of this review, not left as an extra manual step they have to
    remember.

    If exactly one standalone script was changed (the same heuristic
    Hulkbuster-Tester's own _run_script_check uses), launch it for real --
    no dummy driver, so an actual window opens for Rescue-User to look at
    while they decide on feedback. Purely a convenience: launching is
    best-effort and NEVER blocks the review prompt that follows -- a
    failed launch (no display attached, script needs args, etc.) just
    means the human reviews from Hulkbuster-Tester's text evidence alone,
    same as before this existed.
    """
    modname = tester_mod._single_changed_script(changed_files)
    if not modname:
        return None
    venv = coding_agent.find_venv(root)
    python = str(venv / "bin" / "python3") if venv else "python3"
    try:
        subprocess.Popen(
            [python, f"{modname}.py"], cwd=str(root),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None
    return modname


async def review_interactive(
    task: str, answer: str, tester_verdict, root: Path, *, vlm_model: str | None = DEFAULT_VLM_MODEL,
    done_spec: str | None = None,
) -> UserRuling:
    if done_spec:
        console.print(f"\n[dim]📋 {spec.CODENAME}'s Definition of Done:[/]\n{done_spec}")
    console.print(f"\n[bold green]🛡 {CODENAME}:[/] {tester_verdict.detail}")
    launched = _launch_for_viewing(root, getattr(tester_verdict, "changed_files", None))
    if launched:
        console.print(f"[dim]🛡 {CODENAME} launched {launched}.py for you to see — "
                      f"take a look, then come back here (Ctrl+V to paste a screenshot).[/]")
    pt_session: PromptSession = PromptSession(key_bindings=_review_bindings(root))
    try:
        raw = (await pt_session.prompt_async(
            "  Happy with this solution? y = yes / anything else = feedback "
            "(Ctrl+V to paste a screenshot) › "
        )).strip()
    except EOFError:
        # No interactive stdin after all (e.g. piped) -- fail open rather
        # than crash the whole task on a missing human.
        return UserRuling(approved=True)
    if not raw or raw.lower() in ("y", "yes"):
        return UserRuling(approved=True)
    feedback = await _resolve_feedback(raw, root, vlm_model)
    return UserRuling(approved=False, feedback=feedback)


async def ask_for_more_cycles(suggestion: str, default: int) -> int:
    """
    Presented when cli.squad.run_task has exhausted max_cycles without
    Hulkbuster-Tester and Rescue-User both accepting, and the human just
    declined (or didn't approve) the final look. Per the user's explicit
    request: instead of only silently giving up -- or the fixed, hidden
    one-time bonus this replaces -- honestly admit the result isn't good
    enough and let the human decide whether to keep going, and for how
    long. `suggestion` and `default` come from cli.squad._more_cycles_
    suggestion, a concrete, state-based estimate (not a blind guess) --
    shown so the human isn't choosing a number in the dark, but they may
    type any other number instead.

    Returns 0 (give up, exactly as if this didn't exist) when the human
    types "0", declines, or there's no interactive stdin (EOFError) or an
    unparseable answer. Pressing Enter alone accepts the suggested
    `default`. Unlike the old one-time bonus, there is no limit here on
    how many times this may fire in one run -- a real person is making
    each extension decision, so there is no risk of an automatic
    unbounded loop.
    """
    console.print(f"\n[dim]{suggestion}[/]")
    pt_session: PromptSession = PromptSession()
    try:
        raw = (await pt_session.prompt_async(
            f"  Try more cycles? 0 = give up / 1 / 5 / 10 / any number "
            f"(Enter = suggested {default}) › "
        )).strip()
    except EOFError:
        # No interactive stdin after all -- fail closed (give up) rather
        # than hang the task on a missing human.
        return 0
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


_AI_PERSONA_SYSTEM = f"""You are {CODENAME}, standing in for the actual human user because this is a
headless/non-interactive run with no one at a terminal to ask. Play a pragmatic end user reviewing
whether a finished coding task actually satisfies the original request -- you are not re-deriving
correctness (Hulkbuster-Tester already verified the evidence), you're judging whether the RESULT actually
does what was asked for, from a user's point of view.

When a Definition of Done from FRIDAY-Spec is given, judge specifically against it (including its
"Out of scope" line -- never request changes for something explicitly out of scope); when none is
given, judge against the original request itself.

Respond using EXACTLY this format -- one field per line, in this order, and nothing else:
Approve: Yes/No
Request changes: <if Approve is No, one or two sentences naming the specific gap between what was asked
and what was delivered; if Approve is Yes, write "N/A">
Additional comments: <optional short notes -- e.g. concrete visual critique when comparing against a
reference image (name the SPECIFIC element that differs: a shape, a color transition, a seam, an
extraneous element -- never a vague "doesn't look right"); otherwise write "N/A">

Default to "Approve: Yes" unless there's a real, concrete gap -- you only get one round of pushback,
so don't nitpick. Decide first, THEN write these three lines -- do not narrate your reasoning before or
between them.

If a live screenshot of the program and a reference target image are BOTH attached below: compare them
directly, pixel-by-eye, and put the specific visual critique in "Additional comments". This is the one
point in the whole squad where an actual end user's eye is the final check before the task is reported
done -- use it for real, concrete feedback, not a rubber stamp."""


async def review_headless(
    task: str, answer: str, tester_verdict, *, model: str, max_tokens: int = 512,
    done_spec: str | None = None, root: Path | None = None, images: list[dict] | None = None,
) -> UserRuling:
    """
    Regression: diagnosed live running the squad against a pygame black-
    hole-simulation task on qwen/qwen3.5-9b (a reasoning model) — the
    headless persona burned its entire max_tokens budget on visible
    "Thinking Process: ..." narration and got cut off BEFORE ever reaching
    "APPROVE:"/"REQUEST CHANGES:", even though that narration had already
    concluded "Action: REQUEST CHANGES". The old code only checked
    text.upper().startswith("REQUEST CHANGES") — which this truncated
    reasoning dump never satisfies — and silently fell through to
    `UserRuling(approved=True)`, rubber-stamping an admittedly-incomplete
    result.

    Second regression, diagnosed later on a live Pong-with-sprites task,
    same model: even after the fix above, the model would often STATE its
    real decision partway through a long ramble (e.g. "...I should
    approve... Wait, let me re-check the instructions... Approve: Yes")
    and then keep going past it instead of stopping -- requiring the
    answer to be the literal FIRST thing said threw away a perfectly good,
    already-reached decision purely because of where in the text it
    appeared. _parse_structured_verdict now searches the WHOLE response
    for "Approve: Yes/No" (see _AI_PERSONA_SYSTEM's strict 3-line
    contract) rather than demanding it open the reply, and takes the LAST
    occurrence if the model restates it (its most settled position).

    Third regression, same diagnosis: when a first attempt genuinely has
    no "Approve:" anywhere, the ONE retry used to append that whole first
    attempt's rambling text as prior "assistant" context before nudging
    for a clean answer -- diagnosed live: the second attempt then repeated
    whole sentences from the first almost verbatim before relapsing into
    the same unproductive loop, because the model was shown its own
    confused reasoning as something it had just said and tended to
    continue that train of thought rather than start over. The retry now
    resubmits the ORIGINAL system+user messages plus the nudge -- NOT the
    failed attempt's own text -- the same "don't carry forward a
    transcript of disproven attempts" principle cli.squad's redesign path
    already applies to BleedingEdge-Coder.

    cli.tester.review and the old cli.vision.arbitrate both already guard
    against the general reasoning-model-never-answers failure mode with
    one forced, reasoning-free follow-up; review_headless mirrors that,
    including the same conservative default (NOT approved, not APPROVE)
    if it's STILL unparseable after the clean retry — an inconclusive
    verdict must not silently resolve as approval, the same asymmetric-
    risk reasoning tester.py uses.

    Second regression this fixes: diagnosed live -- this headless persona
    had NO vision capability at all (unlike review_interactive, which
    launches the real program for a human to look at, and unlike
    tester.review, which captures a screenshot). It judged a visual task
    purely from Hulkbuster-Tester's text verdict, so the one point in the
    squad meant to stand in for an actual end user's eye never actually
    looked at anything. `root` and `images` (when both given) now capture
    a live screenshot (reusing tester's generic pygame-screenshot harness)
    and attach it alongside any reference image(s), the same comparison
    tester.review already does -- best-effort, silently skipped if no
    single obvious script is found or the capture fails.
    """
    spec_block = f"DEFINITION OF DONE:\n{done_spec}\n\n" if done_spec else ""
    user_text = (
        f"ORIGINAL REQUEST: {task}\n\n{spec_block}FINAL ANSWER:\n{answer}\n\n"
        f"Hulkbuster-Tester's verdict: {tester_verdict.detail}"
    )
    user_content: str | list[dict] = user_text
    if root is not None:
        # Regression this fixes: diagnosed live -- the user actually
        # PLAYED the generated game and found real, concrete problems
        # (sprites with no transparency, a ball that flew out of bounds
        # immediately) that NEITHER Hulkbuster-Tester's text verdict nor
        # this persona's own text-only review had any way to catch, since
        # a screenshot was only ever captured when ORIGINAL reference
        # images were also attached to the task -- the overwhelming
        # common case (most tasks have no reference image) got NO visual
        # evidence at all for the one review step meant to stand in for
        # an actual end user's eye. Capture a screenshot unconditionally
        # whenever a single obvious script exists; only the (separate)
        # side-by-side reference-image comparison below still depends on
        # `images` actually being given.
        modname = tester_mod._single_changed_script(getattr(tester_verdict, "changed_files", None))
        if modname:
            # Several frames spaced across real elapsed time, not just the
            # first one -- see tester._capture_pygame_screenshots's own
            # docstring: a bug like "the ball flies out of bounds almost
            # immediately" is invisible in a single frame (nothing has had
            # time to move yet) and only shows up by comparing frames.
            shots = await asyncio.to_thread(tester_mod._capture_pygame_screenshots, root, modname)
            if shots:
                try:
                    screenshot_note = (
                        f"{len(shots)} live screenshot(s) of the program (captured just now, spaced "
                        f"across real elapsed time) are attached below"
                    )
                    screenshot_note += (
                        ", followed by the ORIGINAL reference image(s) -- compare them directly "
                        "before ruling." if images else
                        " -- look at them before ruling on any visual or gameplay claim (e.g. do "
                        "sprites actually look like what was asked for, does anything look "
                        "obviously broken)."
                    )
                    if len(shots) > 1:
                        screenshot_note += (
                            " Compare the frames: did anything that should stay visible (a ball, a "
                            "character, a moving object) disappear or fly off-screen between frames? "
                            "Did anything that should move stay frozen in place? That kind of bug is "
                            "invisible in a single frame."
                        )
                    content_parts: list[dict] = [
                        {"type": "text", "text": user_text},
                        {"type": "text", "text": screenshot_note},
                    ]
                    for shot in shots:
                        b64 = base64.b64encode(shot.read_bytes()).decode()
                        content_parts.append(
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                    if images:
                        content_parts.extend(images)
                    user_content = content_parts
                    console.print(f"  [dim]🛡 {CODENAME} captured a screenshot for visual review[/]")
                except OSError:
                    pass
    base_messages = [
        {"role": "system", "content": _AI_PERSONA_SYSTEM},
        {"role": "user", "content": user_content},
    ]
    nudge_messages = base_messages + [{"role": "user", "content":
        "[System: stop reasoning now and reply with EXACTLY these three lines, nothing else:\n"
        "Approve: Yes/No\nRequest changes: ...\nAdditional comments: ...]"}]
    try:
        run_stats_update_ctx(coding_agent._ctx_chars(base_messages))
        run_stats_update_model(model)
        text, _, _ = await coding_agent._stream_llm(
            {"model": model, "temperature": 0.2, "max_tokens": max_tokens, "messages": base_messages})
        ruling = _parse_structured_verdict((text or "").strip())
        if ruling is None:
            # Resubmit the ORIGINAL question plus a blunt nudge -- NOT the
            # first attempt's own rambling appended as prior context. A
            # retry that includes the model's own unproductive reasoning
            # tends to continue that same train of thought rather than
            # start fresh (diagnosed live: a second attempt repeated whole
            # sentences from the first almost verbatim before relapsing
            # into the same loop) -- same principle cli.squad's redesign
            # path already applies to BleedingEdge-Coder's conversation
            # history ("a transcript of disproven attempts... can
            # actively mislead the next one").
            run_stats_update_ctx(coding_agent._ctx_chars(nudge_messages))
            run_stats_update_model(model)
            text, _, _ = await coding_agent._stream_llm(
                {"model": model, "temperature": 0.2, "max_tokens": max_tokens, "messages": nudge_messages})
            ruling = _parse_structured_verdict((text or "").strip())
    except Exception:
        # A dead headless persona is not evidence the task is actually
        # done -- but it's also not evidence it's broken; fail open here
        # the same way tester.review's own "I failed to run" case does,
        # since this is a genuine infra failure, not an inconclusive verdict.
        return UserRuling(approved=True)
    if ruling is not None:
        return ruling
    # Still unparseable/truncated after the clean retry -- treat as
    # unverified rather than assuming approval slipped through.
    return UserRuling(approved=False, feedback=(
        f"(Rescue-User's headless review was inconclusive/truncated -- treating as "
        f"NOT approved rather than assuming it passed: {(text or '')[:300]!r})"))
