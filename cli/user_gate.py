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
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import httpx
from prompt_toolkit import PromptSession
from prompt_toolkit.key_binding import KeyBindings

from . import agent as coding_agent
from . import decision
from . import skills
from . import spec
from . import tester as tester_mod
from . import tools as cli_tools
from .ui import console, run_stats_update_ctx, run_stats_update_model, emergency_reset_live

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
    # Reuses cli.tester's own marker/detector rather than duplicating it --
    # same concept, same "FOUNDATIONAL VIOLATION" phrase, on the other
    # review role (see UserRuling.foundational_violation's own comment).
    foundational_violation = not approved and tester_mod._is_foundational_violation(request_changes or "")
    return UserRuling(approved=approved, feedback=feedback, foundational_violation=foundational_violation)


@dataclass
class UserRuling:
    approved: bool
    feedback: str = ""
    # True iff the rejection means the implementation ignores a FOUNDATIONAL
    # instruction from the plan/Definition of Done -- a different approach/
    # structure entirely, not a missing/wrong detail on an otherwise-correct
    # approach (see cli.tester.Verdict.foundational_violation, the same
    # concept on the other review role). Per the user's explicit request:
    # cli.squad deletes the files the coder has touched so far and restarts
    # the step with an explicit "what NOT to do" instruction when this is
    # True, instead of handing back an isolated single-issue patch retry.
    foundational_violation: bool = False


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


# ── Interactive play-testing (Rescue-User actually plays the game) ─────────
#
# Per the user's explicit request: Hulkbuster-Tester/Rescue-User's only
# visual evidence for a pygame program used to be PASSIVE -- multi-frame
# screenshots captured while the game runs entirely on its own (see
# tester_mod._capture_pygame_screenshots). Nothing ever pressed a key or
# moved a mouse. This section adds a real interactive agent: it drives the
# SAME dummy-driver harness technique tester_mod already uses, but instead
# of just watching, it makes one real model inference call per frame
# (Rescue-User's OWN configured model/server -- see cli.squad.
# _role_interactive_play) to decide an action, injects that action into
# pygame's own event queue, and keeps a transcript. The grammar the model
# is prompted in and expected to answer in (`Thought: ...` / `Action:
# <name>(<args>)`) is UI-TARS's own real, documented action space
# (confirmed against ByteDance's own codes/ui_tars/prompt.py source
# before writing this, not guessed) -- a single key press is expressed as
# `hotkey(key='up')` (NOT a dedicated "press" action), clicks/drags use
# `<point>x y</point>` coordinates, and `finished(content='...')` lets the
# model end the session early once it believes it's seen enough. The
# response PARSER deliberately does NOT require the literal "Action:"
# prefix the prompt asks for -- diagnosed live against a real running
# UI-TARS-7B-DPO server: a perfectly valid, correctly-formatted response
# sometimes comes back as just the bare call (e.g. "hotkey(key='up')")
# with no "Thought:"/"Action:" wrapper at all. Matching any of the real,
# known action names directly, anywhere in the text, is both MORE lenient
# (catches this real case) and MORE precise (a whitelist of the actual
# 9 actions, not an unconstrained word-then-parens match that could catch
# unrelated parenthetical text inside a "Thought:" sentence) than
# requiring the prefix.
_PLAY_DEFAULT_MAX_STEPS = 5
_PLAY_DEFAULT_STEP_TIMEOUT = 90  # seconds for the WHOLE subprocess -- several steps' worth of real model inference, not just one


def _build_play_harness(
    script_path: Path, *, max_steps: int, interval: float, base_url: str, model: str,
    task_desc: str, transcript_path: Path, frame_dir: Path, done_spec: str | None = None,
) -> str:
    """
    Pure string builder (no subprocess -- unit-testable on its own) for
    the play-testing harness, mirroring tester_mod._capture_pygame_
    screenshots' exact multi-line construction style. Patches
    `pygame.display.flip`/`update` to, on each throttled call: save the
    current frame, make ONE synchronous blocking HTTP call (stdlib
    `urllib.request` -- this is a brand-new `python -c "..."` subprocess
    with no asyncio loop, and pygame's own main loop is synchronous, so
    there is nothing for an `await` to yield to even if this were made
    async) to `base_url` -- the EXACT, already-complete chat-completions
    URL to POST to (see play_and_report, the only real caller, for how
    it derives this correctly from either a bare server root or a
    role's own already-full "/v1/chat/completions" base_url; this
    builder does no further URL surgery of its own) -- parses the
    `Action: name(args)` line from the response per UI-TARS's own real
    grammar,
    injects it via `pygame.event.post`, and records `{step, action_taken,
    frame_path}` in a running transcript. Any exception from one step's
    HTTP call is swallowed and recorded as "no action this step" rather
    than aborting the remaining steps -- one dropped inference shouldn't
    cost the rest of the play session. After `max_steps` (or an early
    `finished(...)` action), writes the transcript as JSON to
    `transcript_path` and exits.
    """
    # Per the user's explicit request: the play agent's actions should be
    # TARGETED at verifying FRIDAY-Spec's actual Definition of Done, not
    # generic poking around -- when given, this steers which action gets
    # tried toward something that actually exercises a named requirement
    # (a specific control, win/lose condition, or behavior) rather than a
    # bare "try something and see" instruction. The spec-free wording
    # below is kept as the fallback for a caller with no done_spec yet.
    goal_clause = (
        f"The Definition of Done requires: {done_spec[:600]!r}. Choose ONE action that "
        "specifically helps verify one of THESE requirements (a named control, win/lose "
        "condition, or behavior above) rather than poking at random."
        if done_spec else
        "Look at the attached screenshot and decide ONE action to try next that would "
        "exercise the game's controls (e.g. moving a paddle/character, checking a ball "
        "bounces, etc)."
    )
    controls_prompt = (
        "You are play-testing a small 2D game to check it actually works. "
        f"Task it was built for: {task_desc[:400]!r}. "
        f"{goal_clause} Respond in EXACTLY this "
        "format, nothing else:\n"
        "Thought: <one short sentence>\n"
        "Action: <action>\n\n"
        "Available actions (use this EXACT syntax):\n"
        "  hotkey(key='up')  -- also: down, left, right, space, enter, w, a, s, d\n"
        "  click(start_box='(x,y)')  -- x,y are ABSOLUTE PIXEL coordinates in THIS image\n"
        "  drag(start_box='(x1,y1)', end_box='(x2,y2)')\n"
        "  wait()  -- do nothing this step, just observe\n"
        "  finished(content='<one sentence summary>')  -- you've seen enough, stop here"
    )
    return (
        "import sys, runpy, time, json, base64, urllib.request\n"
        "import pygame\n"
        f"_BASE_URL = {base_url!r}\n"
        f"_MODEL = {model!r}\n"
        f"_PROMPT = {controls_prompt!r}\n"
        f"_MAX_STEPS = {max_steps!r}\n"
        f"_INTERVAL = {interval!r}\n"
        f"_TRANSCRIPT_PATH = {str(transcript_path)!r}\n"
        f"_FRAME_DIR = {str(frame_dir)!r}\n"
        "_state = {'step': 0, 'last': None, 'transcript': []}\n"
        "\n"
        "def _ask_and_inject(frame_path, _w, _h):\n"
        "    try:\n"
        "        with open(frame_path, 'rb') as f:\n"
        "            b64 = base64.b64encode(f.read()).decode()\n"
        "        payload = json.dumps({\n"
        "            'model': _MODEL, 'temperature': 0.2, 'max_tokens': 200,\n"
        "            'messages': [{'role': 'user', 'content': [\n"
        "                {'type': 'text', 'text': _PROMPT},\n"
        "                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64}},\n"
        "            ]}],\n"
        "        }).encode()\n"
        "        req = urllib.request.Request(\n"
        "            _BASE_URL, data=payload,\n"
        "            headers={'Content-Type': 'application/json'}, method='POST')\n"
        "        with urllib.request.urlopen(req, timeout=20) as resp:\n"
        "            body = json.loads(resp.read().decode())\n"
        "        text = body['choices'][0]['message']['content']\n"
        "    except Exception as e:\n"
        "        _state['transcript'].append({'step': _state['step'], 'action_taken': f'(no response: {e})', 'frame_path': frame_path})\n"
        "        return False\n"
        "    import re\n"
        "    m = re.search(\n"
        "        r\"\\b(click|left_double|right_single|drag|hotkey|type|scroll|wait|finished)\\((.*)\\)\",\n"
        "        text, re.IGNORECASE | re.DOTALL)\n"
        "    if not m:\n"
        "        _state['transcript'].append({'step': _state['step'], 'action_taken': f'(unparseable response: {text[:200]!r})', 'frame_path': frame_path})\n"
        "        return False\n"
        "    action, args = m.group(1).lower(), m.group(2)\n"
        "    done = False\n"
        "    def _extract_point(s, key):\n"
        "        # UI-TARS-7B-DPO's own REAL action grammar (confirmed live --\n"
        "        # diagnosed live: the ORIGINAL parser here only recognized\n"
        "        # '<point>x y</point>', but the actual deployed model emits\n"
        "        # \"start_box='(x,y)'\" -- never '<point>', so EVERY SINGLE\n"
        "        # click/drag action came back '(unparseable point: ...)',\n"
        "        # silently producing a play session that never clicked\n"
        "        # anything at all while still returning a non-empty report\n"
        "        # that satisfied the mandatory play-verification gate) --\n"
        "        # is 'key=\"(x,y)\"' or a 4-number bounding box\n"
        "        # 'key=\"(x1,y1,x2,y2)\"' (use its center). Try that FIRST\n"
        "        # (the common real case), falling back to the originally-\n"
        "        # assumed '<point>x y</point>' syntax in case a different\n"
        "        # model/prompt variant ever produces it.\n"
        "        #\n"
        "        # Coordinates get rescaled from a 0-1000 normalized space to\n"
        "        # the real (_w, _h) window size -- confirmed live against\n"
        "        # qwen/qwen3-vl-4b: asked to click a button at a known real\n"
        "        # pixel location, it answered with a y value ~30% larger\n"
        "        # than the window's own height, matching (real_y/_h*1000)\n"
        "        # almost exactly, REGARDLESS of the prompt's explicit\n"
        "        # 'ABSOLUTE PIXEL coordinates' instruction -- every click\n"
        "        # this harness ever issued landed at the wrong spot.\n"
        "        bm = re.search(key + r\"\\s*=\\s*'?\\(?\\s*(-?\\d+)\\s*,\\s*(-?\\d+)(?:\\s*,\\s*(-?\\d+)\\s*,\\s*(-?\\d+))?\\)?'?\", s)\n"
        "        if bm:\n"
        "            if bm.group(3) is not None:\n"
        "                x, y = (int(bm.group(1)) + int(bm.group(3))) // 2, (int(bm.group(2)) + int(bm.group(4))) // 2\n"
        "            else:\n"
        "                x, y = int(bm.group(1)), int(bm.group(2))\n"
        "            return round(x / 1000 * _w), round(y / 1000 * _h)\n"
        "        pm = re.search(r\"<point>\\s*(-?\\d+)\\s+(-?\\d+)\\s*</point>\", s)\n"
        "        if pm:\n"
        "            return int(pm.group(1)), int(pm.group(2))\n"
        "        # Bare positional pair with no 'key=' wrapper at all --\n"
        "        # confirmed live, e.g. 'click(499, 978)' instead of\n"
        "        # 'click(start_box=\"(499,978)\")', inconsistently call to\n"
        "        # call. 1st pair -> start_box, 2nd pair (if any) -> end_box.\n"
        "        pairs = re.findall(r\"(-?\\d+)\\s*,\\s*(-?\\d+)\", s)\n"
        "        idx = 0 if key == 'start_box' else 1\n"
        "        if len(pairs) <= idx:\n"
        "            return None\n"
        "        x, y = int(pairs[idx][0]), int(pairs[idx][1])\n"
        "        return round(x / 1000 * _w), round(y / 1000 * _h)\n"
        "    if action == 'hotkey':\n"
        "        km = re.search(r\"key\\s*=\\s*'([^']*)'\", args)\n"
        "        key_name = (km.group(1) if km else '').split()[0] if km and km.group(1) else ''\n"
        "        pg_const = {'up': pygame.K_UP, 'down': pygame.K_DOWN, 'left': pygame.K_LEFT, 'right': pygame.K_RIGHT, 'space': pygame.K_SPACE, 'enter': pygame.K_RETURN, 'return': pygame.K_RETURN, 'esc': pygame.K_ESCAPE, 'escape': pygame.K_ESCAPE, 'w': pygame.K_w, 'a': pygame.K_a, 's': pygame.K_s, 'd': pygame.K_d}.get(key_name)\n"
        "        if pg_const is not None:\n"
        "            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pg_const))\n"
        "            pygame.event.post(pygame.event.Event(pygame.KEYUP, key=pg_const))\n"
        "            _state['transcript'].append({'step': _state['step'], 'action_taken': f'pressed {key_name} key', 'frame_path': frame_path})\n"
        "        else:\n"
        "            _state['transcript'].append({'step': _state['step'], 'action_taken': f'(unrecognized key: {args!r})', 'frame_path': frame_path})\n"
        "    elif action in ('click', 'left_double', 'right_single'):\n"
        "        pt = _extract_point(args, 'start_box')\n"
        "        if pt:\n"
        "            x, y = pt\n"
        "            pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(x, y)))\n"
        "            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(x, y), button=1))\n"
        "            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(x, y), button=1))\n"
        "            _state['transcript'].append({'step': _state['step'], 'action_taken': f'{action} at ({x},{y})', 'frame_path': frame_path})\n"
        "        else:\n"
        "            _state['transcript'].append({'step': _state['step'], 'action_taken': f'(unparseable point: {args!r})', 'frame_path': frame_path})\n"
        "    elif action == 'drag':\n"
        "        p1 = _extract_point(args, 'start_box')\n"
        "        p2 = _extract_point(args, 'end_box')\n"
        "        if p1 and p2:\n"
        "            x1, y1 = p1\n"
        "            x2, y2 = p2\n"
        "            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(x1, y1), button=1))\n"
        "            pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(x2, y2)))\n"
        "            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(x2, y2), button=1))\n"
        "            _state['transcript'].append({'step': _state['step'], 'action_taken': f'dragged ({x1},{y1})->({x2},{y2})', 'frame_path': frame_path})\n"
        "        else:\n"
        "            _state['transcript'].append({'step': _state['step'], 'action_taken': f'(unparseable drag: {args!r})', 'frame_path': frame_path})\n"
        "    elif action == 'wait':\n"
        "        _state['transcript'].append({'step': _state['step'], 'action_taken': 'waited, no action', 'frame_path': frame_path})\n"
        "    elif action == 'finished':\n"
        "        _state['transcript'].append({'step': _state['step'], 'action_taken': f'model ended session: {args!r}', 'frame_path': frame_path})\n"
        "        done = True\n"
        "    else:\n"
        "        _state['transcript'].append({'step': _state['step'], 'action_taken': f'(unknown action: {action}({args}))', 'frame_path': frame_path})\n"
        "    return done\n"
        "\n"
        "def _capture_and_act(*a, **kw):\n"
        "    now = time.monotonic()\n"
        "    if _state['last'] is not None and now - _state['last'] < _INTERVAL:\n"
        "        return\n"
        "    surf = pygame.display.get_surface()\n"
        "    if surf is None:\n"
        "        return\n"
        "    frame_path = _FRAME_DIR + '/frame_' + str(_state['step']) + '.png'\n"
        "    pygame.image.save(surf, frame_path)\n"
        "    _state['last'] = now\n"
        "    _w, _h = surf.get_size()\n"
        "    done = _ask_and_inject(frame_path, _w, _h)\n"
        "    _state['step'] += 1\n"
        "    if done or _state['step'] >= _MAX_STEPS:\n"
        "        with open(_TRANSCRIPT_PATH, 'w') as f:\n"
        "            json.dump(_state['transcript'], f)\n"
        "        sys.exit(0)\n"
        "\n"
        "pygame.display.flip = _capture_and_act\n"
        "pygame.display.update = _capture_and_act\n"
        f"runpy.run_path({str(script_path)!r}, run_name='__main__')\n"
        "with open(_TRANSCRIPT_PATH, 'w') as f:\n"
        "    json.dump(_state['transcript'], f)\n"
    )


async def play_and_report(
    root: Path, modname: str, *, model: str, base_url: str,
    max_steps: int = _PLAY_DEFAULT_MAX_STEPS, interval: float = 0.6,
    timeout: int = _PLAY_DEFAULT_STEP_TIMEOUT, task_desc: str = "", done_spec: str | None = None,
) -> tuple[str | None, Path | None]:
    """
    Actually PLAY `modname`.py (press keys/move the mouse, not just watch
    it run -- see _build_play_harness's own docstring for the technique
    and the real UI-TARS action grammar it's built against) using
    Rescue-User's own configured `model`/`base_url`, and return
    (readable natural-language report of what was tried and observed,
    the LAST captured frame -- the state right after the most recent
    action, for the caller to attach as real pixels). Never raises;
    returns (None, None) on any failure (no venv found, subprocess
    timeout, empty/corrupt transcript, etc) -- same best-effort posture
    as every other sub-agent's own-failure handling in this codebase
    (e.g. scout.gather's except Exception branch). The frame half of the
    tuple is independently best-effort too -- a missing/empty frame file
    just means None there, never an error, even when the text report
    itself came back fine.

    `done_spec` (FRIDAY-Spec's Definition of Done, when given -- see
    cli.tester.review, the only real caller) steers the chosen actions
    toward actually verifying named requirements instead of generic
    poking around; see _build_play_harness's own goal_clause for exactly
    how this changes the prompt.
    """
    # Regression this directly fixes: diagnosed live -- "user"'s own
    # "base_url" is ALSO used by review_headless's shared cli.agent.
    # set_endpoint_override/_stream_llm path (see cli.squad.run_task),
    # which expects the FULL "/v1/chat/completions" URL (the documented
    # convention throughout --model-config -- see --coder-base-url's own
    # help text), NOT the bare server root Mark42-Artist's OWN HTTP code
    # expects -- confirmed live, a coder role configured
    # with a bare base_url hit a literal "404 Not Found" POSTing to that
    # bare root. Accept EITHER shape here: if it already ends in
    # "/chat/completions" (any prefix, e.g. "/v1/chat/completions"), use
    # it as-is; otherwise treat it as a bare root and append
    # "/v1/chat/completions" ourselves. (A naive strip-then-reappend of
    # just the "/chat/completions" suffix would leave a dangling "/v1"
    # and double it back up -- computing the final URL once, instead of
    # stripping and re-deriving it, avoids that.)
    chat_url = (base_url.rstrip("/") if base_url.rstrip("/").endswith("/chat/completions")
                else base_url.rstrip("/") + "/v1/chat/completions")
    script_path = root / f"{modname}.py"
    transcript_path = Path(tempfile.mktemp(suffix=".json"))
    frame_dir = Path(tempfile.mkdtemp())
    harness = _build_play_harness(
        script_path, max_steps=max_steps, interval=interval, base_url=chat_url, model=model,
        task_desc=task_desc, transcript_path=transcript_path, frame_dir=frame_dir, done_spec=done_spec,
    )
    venv = coding_agent.find_venv(root)
    python = str(venv / "bin" / "python3") if venv else "python3"
    try:
        await asyncio.to_thread(
            subprocess.run, [python, "-c", harness], capture_output=True, text=True,
            cwd=str(root), timeout=timeout,
            env={**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"},
        )
    except Exception:
        return None, None
    if not transcript_path.exists():
        return None, None
    try:
        transcript = json.loads(transcript_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None, None
    if not transcript:
        return None, None
    lines = [f"Step {entry['step'] + 1}: {entry['action_taken']}" for entry in transcript]
    # Regression this directly fixes: diagnosed live -- even once actions
    # were actually clicking real coordinates (see _build_play_harness's
    # own regression comment on the start_box parsing fix), this report
    # was STILL just a dry text action log ("click at (125,145)") with no
    # visual evidence attached -- the reviewing model had no way to SEE
    # whether anything on screen actually changed after a click, only to
    # infer it from text. Return the LAST captured frame (the state after
    # the most recent action -- the most relevant single frame for "did
    # this interaction actually do anything") alongside the text report,
    # so the one real caller (cli.tester.review) can attach it as real
    # pixels, the same way it already does for a freshly-generated asset.
    # Best-effort: a missing/empty frame file (including every existing
    # test's fake, non-existent "f0.png"/"f1.png" paths) just means no
    # image this time, never an error.
    last_frame = None
    for entry in reversed(transcript):
        candidate = Path(entry.get("frame_path", ""))
        if candidate.is_file() and candidate.stat().st_size > 0:
            last_frame = candidate
            break
    return "\n".join(lines), last_frame


_BROWSER_PLAY_VIEWPORT = {"width": 1024, "height": 768}

# Set JARVIS_PLAY_HEADFUL=1 to watch the play session in a real browser
# window (with slowed-down mouse movement) instead of invisibly headless --
# useful for building trust in what the play-testing agent actually does,
# or for debugging why it missed something.
def _play_headful() -> bool:
    return os.environ.get("JARVIS_PLAY_HEADFUL", "").strip().lower() in ("1", "true", "yes")

# UI-TARS-7B-DPO's own real action grammar (see _build_play_harness's own
# comment on this -- "start_box='(x,y)'" or a 4-number bounding box,
# never "<point>x y</point>"). Factored out as a plain function (unlike
# the pygame harness's string-embedded copy, which has no choice -- it
# runs inside a freshly spawned, isolated `python -c` subprocess with no
# import of this module) since play_and_report_browser runs Playwright
# directly in-process and can just call it.
#
# `width`/`height`, when given, rescale the extracted point -- diagnosed
# LIVE (not theoretical): asked qwen/qwen3-vl-4b to click a button at a
# known real pixel location on a 1024x768 screenshot, twice. Both times it
# returned coordinates far outside the 768px height (e.g. y=978) that line
# up almost exactly with (real_pixel / image_dimension * 1000) -- i.e. the
# model answers in a 0-1000 normalized space regardless of the prompt's
# explicit "ABSOLUTE PIXEL coordinates" instruction, and nothing here was
# ever converting that back to real pixels. Every click/drag/hover this
# whole interactive-play subsystem has ever issued landed at the wrong
# spot (right-ish x only because 1024px happens to be close to 1000;
# always badly wrong on y) -- this is why play-verification could run
# successfully and still never catch a dead button.
def _extract_point(s: str, key: str, width: int | None = None, height: int | None = None) -> tuple[int, int] | None:
    bm = re.search(key + r"\s*=\s*'?\(?\s*(-?\d+)\s*,\s*(-?\d+)(?:\s*,\s*(-?\d+)\s*,\s*(-?\d+))?\)?'?", s)
    if bm:
        if bm.group(3) is not None:
            x, y = (int(bm.group(1)) + int(bm.group(3))) // 2, (int(bm.group(2)) + int(bm.group(4))) // 2
        else:
            x, y = int(bm.group(1)), int(bm.group(2))
    else:
        pm = re.search(r"<point>\s*(-?\d+)\s+(-?\d+)\s*</point>", s)
        if pm:
            # Different (assumed already-real-pixel) convention -- never
            # actually seen in practice, kept only as a documented fallback.
            return int(pm.group(1)), int(pm.group(2))
        # The model sometimes drops the "key=" wrapper entirely and emits
        # bare positional numbers instead -- confirmed live, e.g.
        # "click(499, 978)" instead of "click(start_box='(499,978)')",
        # inconsistently call to call. Take the Nth (-?\d+, -?\d+) pair in
        # the args for start_box (1st) vs end_box (2nd), when present.
        pairs = re.findall(r"(-?\d+)\s*,\s*(-?\d+)", s)
        idx = 0 if key == "start_box" else 1
        if len(pairs) <= idx:
            return None
        x, y = int(pairs[idx][0]), int(pairs[idx][1])
    if width is not None and height is not None:
        return round(x / 1000 * width), round(y / 1000 * height)
    return x, y


_BROWSER_ACTION_RE = re.compile(
    # Greedy (not "(.*?)"): a non-greedy match stops at the FIRST ")", which
    # truncates a two-point action like drag(start_box='(x1,y1)', end_box=
    # '(x2,y2)') right after start_box's own closing paren -- end_box was
    # never even visible to the regex, so every drag action has always
    # silently failed. Greedy backtracks to the LAST ")" instead.
    r"\b(click|hover|left_double|right_single|drag|hotkey|wait|finished)\((.*)\)", re.IGNORECASE | re.DOTALL)

# Same key-name convention as _build_play_harness's pygame mapping, adapted
# to Playwright's own key names for page.keyboard.press -- many browser
# games (Pong/Breakout/etc.) are keyboard-controlled, and the browser
# harness had no way to press a key at all until this was added.
_BROWSER_KEY_MAP = {
    "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
    "space": "Space", "enter": "Enter", "return": "Enter", "esc": "Escape", "escape": "Escape",
    "w": "KeyW", "a": "KeyA", "s": "KeyS", "d": "KeyD",
}


def _browser_play_prompt(task_desc: str, done_spec: str | None) -> str:
    """Same wording/goal-targeting as _build_play_harness's own
    controls_prompt, adapted for a page in a real browser tab rather than
    a pygame window. Keeps a `hotkey` action (many browser games --
    Pong/Breakout/etc -- are keyboard-controlled, same as pygame) and adds
    a `hover` action on top, since hover-triggered UI -- e.g. "highlight
    playable matches on hover" -- is common on the web and has no pygame
    equivalent worth keeping in that other prompt."""
    goal_clause = (
        f"The Definition of Done requires: {done_spec[:600]!r}. Choose ONE action that "
        "specifically helps verify one of THESE requirements (a named control, win/lose "
        "condition, or behavior above) rather than poking at random."
        if done_spec else
        "Look at the attached screenshot and decide ONE action to try next that would "
        "exercise the page's controls (e.g. clicking a button, hovering an element, etc)."
    )
    return (
        "You are play-testing a small web app/game in a real browser tab to check it "
        f"actually works. Task it was built for: {task_desc[:400]!r}. {goal_clause} Respond "
        "in EXACTLY this format, nothing else:\n"
        "Thought: <one short sentence>\n"
        "Action: <action>\n\n"
        "Available actions (use this EXACT syntax):\n"
        "  hotkey(key='up')  -- also: down, left, right, space, enter, w, a, s, d\n"
        "  click(start_box='(x,y)')  -- x,y are ABSOLUTE PIXEL coordinates in THIS image\n"
        "  hover(start_box='(x,y)')\n"
        "  drag(start_box='(x1,y1)', end_box='(x2,y2)')\n"
        "  wait()  -- do nothing this step, just observe\n"
        "  finished(content='<one sentence summary>')  -- you've seen enough, stop here"
    )


async def play_and_report_browser(
    root: Path, html_rel_path: str, *, model: str, base_url: str,
    max_steps: int = _PLAY_DEFAULT_MAX_STEPS, interval: float = 0.6,
    timeout: int = _PLAY_DEFAULT_STEP_TIMEOUT, task_desc: str = "", done_spec: str | None = None,
) -> tuple[str | None, Path | None]:
    """
    Browser-project equivalent of play_and_report: actually PLAYS
    `html_rel_path` (click/hover, not just load it -- see cli.tester.
    _check_html_page/_capture_html_screenshots for the passive-only
    checks this complements) in a real headless Chromium (Playwright),
    using Rescue-User's own configured `model`/`base_url` -- the EXACT
    same VLM, prompt convention, and UI-TARS action grammar as the pygame
    version (see _browser_play_prompt/_extract_point), just with a
    Playwright page.screenshot()/page.mouse.click() backend instead of a
    patched pygame.display.flip and a synthetic pygame.event.post. Runs
    directly in-process with Playwright's async API (no subprocess
    needed -- unlike the pygame harness, there's no synchronous main loop
    or special display-driver env var to isolate here).

    Returns (readable natural-language report of what was tried and
    observed, the LAST captured frame), same contract as play_and_report.
    Never raises; (None, None) on any failure (Playwright/its browser not
    installed, page fails to load, timeout, etc).
    """
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        return None, None
    chat_url = (base_url.rstrip("/") if base_url.rstrip("/").endswith("/chat/completions")
                else base_url.rstrip("/") + "/v1/chat/completions")
    page_path = root / html_rel_path
    if not page_path.is_file():
        return None, None
    frame_dir = Path(tempfile.mkdtemp())
    prompt = _browser_play_prompt(task_desc, done_spec)
    transcript: list[dict] = []

    async def ask_vlm(frame_path: Path) -> str | None:
        try:
            b64 = base64.b64encode(frame_path.read_bytes()).decode()
            payload = {
                "model": model, "temperature": 0.2, "max_tokens": 200,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                ]}],
            }
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.post(chat_url, json=payload)
                resp.raise_for_status()
                body = resp.json()
            return body["choices"][0]["message"]["content"]
        except Exception:
            return None

    last_frame: Path | None = None
    try:
        async with asyncio.timeout(timeout):
            async with async_playwright() as pw:
                headful = _play_headful()
                browser = await pw.chromium.launch(headless=not headful,
                                                    slow_mo=250 if headful else 0)
                try:
                    page = await browser.new_page(viewport=_BROWSER_PLAY_VIEWPORT)
                    await page.goto(page_path.as_uri())
                    await page.wait_for_timeout(300)
                    for step in range(max_steps):
                        frame_path = frame_dir / f"frame_{step}.png"
                        await page.screenshot(path=str(frame_path))
                        if frame_path.is_file() and frame_path.stat().st_size > 0:
                            last_frame = frame_path
                        text = await ask_vlm(frame_path)
                        if text is None:
                            transcript.append({"step": step, "action_taken": "(no response)"})
                            continue
                        m = _BROWSER_ACTION_RE.search(text)
                        if not m:
                            transcript.append({"step": step,
                                                "action_taken": f"(unparseable response: {text[:200]!r})"})
                            continue
                        action, args = m.group(1).lower(), m.group(2)
                        done = False
                        if action == "hotkey":
                            km = re.search(r"key\s*=\s*'([^']*)'", args)
                            key_name = (km.group(1).split()[0] if km and km.group(1) else "")
                            pw_key = _BROWSER_KEY_MAP.get(key_name)
                            if pw_key is not None:
                                await page.keyboard.press(pw_key)
                                transcript.append({"step": step, "action_taken": f"pressed {key_name} key"})
                            else:
                                transcript.append({"step": step,
                                                    "action_taken": f"(unrecognized key: {args!r})"})
                        elif action in ("click", "left_double", "right_single"):
                            pt = _extract_point(args, "start_box",
                                                 _BROWSER_PLAY_VIEWPORT["width"], _BROWSER_PLAY_VIEWPORT["height"])
                            if pt:
                                await page.mouse.click(pt[0], pt[1])
                                transcript.append({"step": step, "action_taken": f"{action} at {pt}"})
                            else:
                                transcript.append({"step": step,
                                                    "action_taken": f"(unparseable point: {args!r})"})
                        elif action == "hover":
                            pt = _extract_point(args, "start_box",
                                                 _BROWSER_PLAY_VIEWPORT["width"], _BROWSER_PLAY_VIEWPORT["height"])
                            if pt:
                                await page.mouse.move(pt[0], pt[1])
                                transcript.append({"step": step, "action_taken": f"hover at {pt}"})
                            else:
                                transcript.append({"step": step,
                                                    "action_taken": f"(unparseable point: {args!r})"})
                        elif action == "drag":
                            p1 = _extract_point(args, "start_box",
                                                 _BROWSER_PLAY_VIEWPORT["width"], _BROWSER_PLAY_VIEWPORT["height"])
                            p2 = _extract_point(args, "end_box",
                                                 _BROWSER_PLAY_VIEWPORT["width"], _BROWSER_PLAY_VIEWPORT["height"])
                            if p1 and p2:
                                await page.mouse.move(*p1)
                                await page.mouse.down()
                                await page.mouse.move(*p2)
                                await page.mouse.up()
                                transcript.append({"step": step,
                                                    "action_taken": f"dragged {p1}->{p2}"})
                            else:
                                transcript.append({"step": step,
                                                    "action_taken": f"(unparseable drag: {args!r})"})
                        elif action == "wait":
                            transcript.append({"step": step, "action_taken": "waited, no action"})
                        elif action == "finished":
                            transcript.append({"step": step,
                                                "action_taken": f"model ended session: {args!r}"})
                            done = True
                        else:
                            transcript.append({"step": step,
                                                "action_taken": f"(unknown action: {action}({args}))"})
                        if done:
                            break
                        await page.wait_for_timeout(int(interval * 1000))
                finally:
                    await browser.close()
    except Exception:
        return None, None
    if not transcript:
        return None, None
    lines = [f"Step {entry['step'] + 1}: {entry['action_taken']}" for entry in transcript]
    return "\n".join(lines), last_frame


# Regression this directly fixes: diagnosed live -- a task that fails
# Hulkbuster-Tester/Rescue-User's review repeatedly (e.g. stuck on the same
# vision check for the full --max-cycles budget, with a "Try more cycles?"
# prompt each time it exhausts them) calls review_interactive, and
# therefore _launch_for_viewing, ONCE PER CYCLE -- each call opening a
# BRAND NEW real game-window process with zero tracking of the previous
# one, so every still-running window from an earlier cycle was silently
# orphaned. With no process group of its own (the default), each orphan
# stayed in jarvis-code's own session and was swept up by whatever signal
# eventually ended that session (closing the terminal, Ctrl+C, or the
# session's own exit) -- an ABRUPT kill rather than a clean one, which is
# exactly when macOS's malloc runtime prints its own "Python(PID)
# MallocStackLogging: can't turn off malloc stack logging because it was
# not enabled" notice (a cosmetic libmalloc teardown artifact of a process
# dying off a signal mid-run, not an actual crash or memory bug in
# anything jarvis-code itself does -- confirmed live: it bypasses normal
# stdout/stderr redirection entirely, since this Popen already redirects
# both to DEVNULL, so suppressing those streams further would not help).
# Tracking the handle and cleanly terminating the PREVIOUS window before
# opening a new one removes the actual leak (bounds the squad to at most
# one live launched window, not one-per-cycle) and the specific trigger
# condition for that notice (a controlled terminate()+wait() instead of
# an uncontrolled signal sweep).
_launched_viewer_proc: "subprocess.Popen | None" = None


def _stop_launched_viewer() -> None:
    """Cleanly terminate the window _launch_for_viewing previously opened,
    if it's still running -- best-effort, never raises. Called both right
    before opening a NEW window (see _launch_for_viewing) and from
    cli.squad once the run concludes, so nothing outlives jarvis-code's
    own process by accident."""
    global _launched_viewer_proc
    proc, _launched_viewer_proc = _launched_viewer_proc, None
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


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

    Any PREVIOUSLY launched window (from an earlier review round -- a
    retried cycle, or a redesign) is cleanly stopped first (see
    _stop_launched_viewer) -- at most ONE live launched window at a time,
    never one per cycle.
    """
    modname = tester_mod._single_changed_script(changed_files)
    if not modname:
        return None
    _stop_launched_viewer()
    venv = coding_agent.find_venv(root)
    python = str(venv / "bin" / "python3") if venv else "python3"
    global _launched_viewer_proc
    try:
        _launched_viewer_proc = subprocess.Popen(
            [python, f"{modname}.py"], cwd=str(root),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception:
        return None
    return modname


async def review_interactive(
    task: str, answer: str, tester_verdict, root: Path, *, vlm_model: str | None = DEFAULT_VLM_MODEL,
    done_spec: str | None = None, play_report: str | None = None, play_required: bool = False,
) -> UserRuling:
    if done_spec:
        console.print(f"\n[dim]📋 {spec.CODENAME}'s Definition of Done:[/]\n{done_spec}")
    console.print(f"\n[bold green]🛡 {CODENAME}:[/] {tester_verdict.detail}")
    if play_report:
        # Rescue-User's own configured model already actually PLAYED this
        # (see play_and_report) earlier in this SAME cycle -- show the
        # human what it found instead of silently discarding it just
        # because a real person is also available this round.
        console.print(f"\n[dim]🎮 {CODENAME} already played this and found:[/]\n{play_report}")
    elif play_required:
        # Unlike review_headless (see its own docstring), a real human
        # about to look at the actual window is a STRONGER verification
        # source than the automated agent succeeding -- don't auto-reject
        # in front of them, just make sure they know the automated check
        # didn't produce anything this round, so they weigh their own look
        # accordingly rather than assuming it silently passed.
        console.print(f"\n[dim]⚠ {CODENAME}: automated play-verification did not complete this "
                       f"cycle -- the evidence above reflects passive observation only; look extra "
                       f"carefully.[/]")
    launched = _launch_for_viewing(root, getattr(tester_verdict, "changed_files", None))
    if launched:
        console.print(f"[dim]🛡 {CODENAME} launched {launched}.py for you to see — "
                      f"take a look, then come back here (Ctrl+V to paste a screenshot).[/]")
    # Regression this guards against: diagnosed live -- if the Tester/Coder's
    # own streaming Rich Live view (cli.ui.StreamPrinter) was ever left open
    # across into this turn (e.g. an earlier round's printer.finish() got
    # skipped on some non-exception path), it keeps the cursor hidden and
    # stdout routed through its own capture -- so THIS prompt_toolkit
    # Application renders invisibly/corrupted, and the terminal looks like it
    # "didn't return" after the user answers, even though input is still
    # being read underneath. Force-closing any such leftover view before
    # starting a NEW terminal-owning Application here is a cheap no-op in the
    # normal case and a real fix in the broken one.
    emergency_reset_live()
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
    await _offer_to_save_skill(feedback, task, pt_session)
    return UserRuling(approved=False, feedback=feedback)


async def _offer_to_save_skill(feedback: str, task: str, pt_session: PromptSession) -> None:
    """
    Squad-side Consolidation, gated on a REAL human correction only --
    never on Hulkbuster-Tester's own CHALLENGE verdict (that verdict has
    repeatedly been wrong in practice; auto-learning from it would bake
    the same unreliable judgment into a persistent, cross-session skill).
    This only runs right after a real person at this terminal rejected a
    result and typed feedback explaining why -- the one signal in the
    squad pipeline as trustworthy as the assistant's own user-correction
    trigger (see cli.skills.propose_skill_update).

    Defaults to skipping (an empty name, just pressing Enter) rather than
    asking a separate yes/no first -- one prompt instead of two, and
    silence costs the user nothing.
    """
    try:
        skill_name = (await pt_session.prompt_async(
            "  Save this as a learned skill for the squad (e.g. 'paddle-collision'), "
            "or Enter to skip › "
        )).strip()
    except EOFError:
        return
    if not skill_name:
        return
    triggers = skill_name.replace("-", ", ")
    description = feedback[:150] + ("…" if len(feedback) > 150 else "")
    # Skills must be written as a bullet list, not prose (see
    # skills._is_bulleted) -- feedback is free-form human text, possibly
    # multi-line (_resolve_feedback can append a caption on its own line),
    # so turn each non-empty line into its own bullet rather than assuming
    # it's already a single short line.
    feedback_bullets = "\n".join(f"- {line}" for line in feedback.strip().splitlines() if line.strip())
    body = f"## Lesson\n{feedback_bullets}\n- (from a human review of: {task[:200]})"
    propose_result = skills.propose_skill_update(
        skill_name, description, triggers, "squad:scout, squad:tester",
        body, f"Human rejected a squad result during interactive review: {feedback}",
    )
    if propose_result.startswith("[not saved"):
        console.print(f"[dim]💾 {propose_result}[/]")
        return
    draft_path = skills.SKILLS_ROOT / "drafts" / f"{skill_name}.md"
    console.print(f"[dim]💾 Draft skill:[/]\n{draft_path.read_text()}")
    try:
        confirm = (await pt_session.prompt_async(
            f"  Make '{skill_name}' live for future tasks? y = yes / anything else = discard › "
        )).strip().lower()
    except EOFError:
        confirm = ""
    if confirm in ("y", "yes"):
        console.print(f"[dim]💾 {skills.approve_skill_draft(skill_name)}[/]")
    else:
        draft_path.unlink(missing_ok=True)
        console.print("[dim]💾 Discarded.[/]")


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
    emergency_reset_live()  # see the matching call/comment in review_interactive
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

If you notice multiple distinct problems, name ONLY the single most important/blocking one in
"Request changes" -- do not bundle several issues into one report. A small local coder model given
several problems at once tends to get confused or hallucinate a fix touching the wrong thing.

Default to "Approve: Yes" unless there's a real, concrete gap -- you only get one round of pushback,
so don't nitpick. Decide first, THEN write these three lines -- do not narrate your reasoning before or
between them.

If "Request changes" is because the delivered result ignores a FOUNDATIONAL requirement -- a completely
different approach, structure, or mechanic than what was asked for, not a missing/wrong detail on an
otherwise-correct result -- start "Request changes" with the exact phrase "FOUNDATIONAL VIOLATION" (still
one line). This changes what happens next: the existing implementation gets deleted and rebuilt from
scratch, instead of being asked to patch one detail. Reserve this for a genuine wrong-foundation case.

If a live screenshot of the program and a reference target image are BOTH attached below: compare them
directly, pixel-by-eye, and put the specific visual critique in "Additional comments". This is the one
point in the whole squad where an actual end user's eye is the final check before the task is reported
done -- use it for real, concrete feedback, not a rubber stamp."""

# See review_headless's own docstring, fourth regression: how many extra
# "stop reasoning, just answer" nudges to give a stalled/unparseable
# response before giving up and defaulting to NOT approved. Bounded and
# small, same family as every other escalation knob in this module/
# cli.squad (e.g. CODER_ATTEMPTS_PER_PLAN) -- a flaky review call gets a
# few independent chances, not an unbounded retry loop.
_HEADLESS_NUDGE_RETRIES = 2


async def review_headless(
    task: str, answer: str, tester_verdict, *, model: str, max_tokens: int = 512,
    done_spec: str | None = None, root: Path | None = None, images: list[dict] | None = None,
    play_report: str | None = None, play_required: bool = False,
    decision_model: str | None = None, decision_base_url: str | None = None,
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

    Fourth regression, diagnosed live running the squad against a
    synthetic bug-fix challenge, same model: the ONE nudge retry above
    still wasn't always enough -- this persona would repeatedly fall into
    an unproductive self-doubt loop ("Wait, I should check... Wait, one
    more check...") while judging an ALREADY-correct, ALREADY-passing
    result, tripping _stream_llm's stall detector again even with a
    generous max_tokens (so token budget wasn't the limiter). Every
    failure here is expensive upstream: a false NOT-approved sends
    cli.squad.run_task back to re-invoke BleedingEdge-Coder against code
    that was never actually broken, which then tends to produce its own
    confused, self-contradictory final-answer text -- burning a whole
    squad cycle on pure review-call flakiness, not a real finding. The
    nudge retry is now attempted up to _HEADLESS_NUDGE_RETRIES times, each
    at temperature=0.0 (greedy) rather than 0.2 -- less room to branch
    into a fresh "wait, let me reconsider" tangent -- giving the stall
    detector several independent chances to land on the plain three-line
    format before this falls back to the conservative default below.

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

    `play_required` (see cli.tester.Verdict.play_required, threaded
    straight through from cli.squad) is a HARD gate, deterministic and
    checked BEFORE any prompt is built or LLM called: per the user's
    explicit request, when interactive play-verification was configured
    for this project, this fully-unattended persona must never approve a
    step it has zero real confirmation was actually exercised by real
    input. This only ever does real work once cli.tester.review's own
    MAX_PLAY_VERIFICATION_RETRIES streak is exhausted and it falls
    through to a normal judgment WITHOUT a play_report -- while that
    streak is still active, tester.review's own CHALLENGE already stops
    this function from ever being reached with play_required True and no
    play_report at all. Unlike review_interactive (see its own
    docstring), there is no real human here to independently verify
    instead, so this is a hard rejection, not just a warning.

    `decision_model`/`decision_base_url` (see cli.squad._decision_role,
    the same optional fast classifier cli.tester.review also consults --
    both default to None, so every existing caller is unaffected) are
    used at the SAME two kinds of moment as there: giving a rejection
    that carries no "FOUNDATIONAL VIOLATION" marker a second, independent
    classification pass, and giving an unparseable/truncated response a
    real classification instead of the conservative not-approved default.
    """
    if play_required and not play_report:
        return UserRuling(
            approved=False,
            feedback=("Automated interactive play-verification was configured but did not "
                       "actually run/succeed this cycle -- cannot confirm the Definition of Done "
                       "was genuinely exercised by real input, not just observed passively."),
        )
    spec_block = f"DEFINITION OF DONE:\n{done_spec}\n\n" if done_spec else ""
    play_block = (
        f"\n\nYou (this same model) already ACTUALLY PLAYED the program earlier in this "
        f"same cycle (pressed keys/moved the mouse, not just watched it run) and reported:\n"
        f"{play_report}"
    ) if play_report else ""
    user_text = (
        f"ORIGINAL REQUEST: {task}\n\n{spec_block}FINAL ANSWER:\n{answer}\n\n"
        f"Hulkbuster-Tester's verdict: {tester_verdict.detail}{play_block}"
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
        text, _, stall_reason = await coding_agent._stream_llm(
            {"model": model, "temperature": 0.2, "max_tokens": max_tokens, "messages": base_messages})
        # A detected stall (exact-phrase repetition, or content-free
        # rambling -- see cli.agent._stream_llm's own stall_reason) means
        # whatever text came back is a degenerated/truncated fragment, not
        # a real answer -- even when _parse_structured_verdict manages to
        # salvage an "Approve: Yes/No" from somewhere inside it. Diagnosed
        # live: UI-TARS-7B-DPO repeated the identical "<image of a cartoon
        # robot mascot...> Approve: Yes" block ~50 times verbatim, burning
        # the entire max_tokens budget before being cut off mid-word --
        # the salvaged "Approve: Yes" buried in that garbage is not a
        # verdict worth trusting, same posture cli.tester.review and
        # cli.spec.define already apply to their own stall_reason.
        ruling = None if stall_reason is not None else _parse_structured_verdict((text or "").strip())
        # Fourth regression, diagnosed live running the squad against the
        # synthetic cart.py challenge on qwen/qwen3.5-9b: even with
        # max_tokens raised to a generous 8192 (so token budget wasn't the
        # limiter), this persona would repeatedly fall into an
        # unproductive self-doubt loop ("Wait, I should check... Wait,
        # one more check... Wait, is there a risk...") while judging an
        # ALREADY-correct, ALREADY-passing result -- tripping
        # _stream_llm's own stall detector before ever reaching
        # "Approve:". A single nudge retry wasn't always enough to break
        # the pattern, and every failure here is expensive upstream: a
        # false "NOT approved" sends cli.squad.run_task back to re-invoke
        # BleedingEdge-Coder against code that was never actually broken,
        # which then tends to produce its own confused, self-contradictory
        # final-answer text -- burning a whole squad cycle on pure review-
        # call flakiness, not a real finding. Retry the nudge up to
        # _HEADLESS_NUDGE_RETRIES times, forcing temperature to 0.0 on
        # each attempt (deterministic, greedy decoding) rather than 0.2 --
        # less room to branch into a fresh "wait, let me reconsider"
        # tangent -- giving the stall detector multiple independent
        # chances to land on the plain three-line format before this
        # falls back to the conservative NOT-approved default.
        for _ in range(_HEADLESS_NUDGE_RETRIES):
            if ruling is not None:
                break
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
            text, _, stall_reason = await coding_agent._stream_llm(
                {"model": model, "temperature": 0.0, "max_tokens": max_tokens, "messages": nudge_messages})
            ruling = None if stall_reason is not None else _parse_structured_verdict((text or "").strip())
    except Exception as e:
        # Regression, diagnosed live on a Pong run: this used to fail OPEN
        # (approved=True) on ANY exception here, reasoning that a dead
        # headless persona is "not evidence the task is broken." But this
        # is the LAST gate before the squad declares the whole task done
        # -- failing open here means a transient infra blip (the external
        # UI-TARS server returning a "Compute error" 500) silently
        # rubber-stamps the task with ZERO actual verification, which is
        # exactly backwards from the "not evidence it's broken" reasoning:
        # it's also not evidence it's FINE. A real bug (both spaceship
        # paddles on the same side) slipped through exactly this gap.
        # cli.agent._stream_llm now retries a few times before raising
        # (see its own regression comment), so reaching here at all means
        # that already failed. Match the conservative default used a few
        # lines below for the unparseable-response case -- NOT approved,
        # rather than assuming approval slipped through.
        return UserRuling(approved=False, feedback=(
            f"(Rescue-User's headless review could not actually run ({e}) -- treating as NOT "
            f"approved rather than assuming it passed; this is not confirmation of a bug, only "
            f"that verification failed to run.)"))
    if ruling is not None:
        if decision_model and decision_base_url and not ruling.approved and not ruling.foundational_violation:
            # The marker-based heuristic found nothing in "Request
            # changes" -- give Intern-Decision (see this function's own
            # docstring) an independent second look before settling for
            # an ordinary rejection. Best-effort: a None result (not
            # configured, or the call failed) leaves `ruling` untouched.
            kind = await decision.classify(
                f"{user_text}\n\nRejection reason: {ruling.feedback}\n\n"
                f"{decision.FOUNDATIONAL_VIOLATION_CRITERIA}",
                ["ORDINARY ISSUE", "FOUNDATIONAL VIOLATION"],
                model=decision_model, base_url=decision_base_url,
            )
            if kind == "FOUNDATIONAL VIOLATION":
                console.print(f"  [dim]🛡 {decision.CODENAME} independently classified this "
                               f"rejection as a foundational violation.[/]")
                ruling.foundational_violation = True
        return ruling
    if decision_model and decision_base_url:
        # Still unparseable/truncated after the clean retry -- before
        # defaulting to NOT approved (the asymmetric-risk-safe side),
        # give Intern-Decision one fast, independent classification
        # attempt on the SAME evidence this function already assembled.
        fallback = await decision.classify(
            user_text, ["APPROVE", "REJECT"], model=decision_model, base_url=decision_base_url)
        if fallback is not None:
            console.print(f"  [dim]🛡 {CODENAME}'s own review was inconclusive -- "
                           f"{decision.CODENAME} classified the evidence as {fallback}.[/]")
            return UserRuling(
                approved=(fallback == "APPROVE"),
                feedback=("Approved." if fallback == "APPROVE" else (
                    f"({CODENAME}'s own response was inconclusive/truncated; {decision.CODENAME} "
                    f"classified the evidence as REJECT. Original response: {(text or '')[:200]!r})")))
    # Still unparseable/truncated after the clean retry -- treat as
    # unverified rather than assuming approval slipped through.
    return UserRuling(approved=False, feedback=(
        f"(Rescue-User's headless review was inconclusive/truncated -- treating as "
        f"NOT approved rather than assuming it passed: {(text or '')[:300]!r})"))
