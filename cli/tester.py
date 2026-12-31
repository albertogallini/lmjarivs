"""
Hulkbuster-Tester: adversarial QA subagent, fourth stage of the squad pipeline
(see cli.squad). Does not trust BleedingEdge-Coder's own narration -- only
the ACTUAL resulting state: real file diffs (hashed before/after), real
test output if a suite is discoverable, and -- since every squad member
now shares one multimodal Qwen model -- it can actually look at a produced
image (view_image) or search the web/GitHub for a reference before ruling
on a dispute that file diffs and test output alone can't settle.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import agent as coding_agent
from . import decision
from . import skills
from . import spec
from . import tools as cli_tools
from .ui import console, run_stats_update_ctx, run_stats_update_model

CODENAME = "Hulkbuster-Tester"

MAX_TEST_OUTPUT = 3000
_NOISE_DIRS = {".venv", "venv", "__pycache__", ".git", "node_modules", ".pytest_cache"}

# Regression this directly supports: diagnosed during the Mark42-Artist
# integration -- snapshot() originally hashed ONLY .py files, so a
# successful asset-generation step's newly-created assets/knight.png
# (see cli.artist.generate) was INVISIBLE to it, which then fed
# review()'s own "no files changed on disk for this step" deterministic
# pre-check (right below) -- that
# check would CHALLENGE every single successful asset step as if nothing
# had happened, since no .py file was ever touched. Tracking these
# extensions too makes snapshot() (and hence that pre-check) correct for
# BOTH step kinds without the squad needing a second, parallel
# "did an asset file appear" check of its own.
_ASSET_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".mov", ".webm"}

# Diagnosed live: a browser-based deliverable (HTML5 Canvas/SVG game, no
# .py entrypoint at all) got snapshot()'s "file actually changed on disk"
# ground-truth check silently skipped on every cycle -- the real file
# being edited every step (index.html) was invisible to it, so review()'s
# "no files changed for this step" deterministic pre-check never applied,
# and the evidence shown to the LLM judge said "files actually changed on
# disk: none" even on a cycle that genuinely rewrote the page. Combined
# with play_and_report's own pygame-only reach (see cli.user_gate), NEITHER
# of Hulkbuster-Tester's two ground-truth mechanisms covered this project
# type at all -- a real missing feature (no win-state UI) and a dead
# button (an onclick handler that silently did nothing) both passed
# review with nobody having verified anything beyond the coder's own
# prose. Tracked like _ASSET_EXTS, not merged into it: these are editable
# web SOURCE files (hashed for genuine diffing), not generated binary
# assets (hashed just to detect "did a new one appear").
_WEB_SOURCE_EXTS = {".html", ".js", ".css", ".svg"}

# Diagnosed live during a Breakout-game squad challenge (fresh, non-git
# project dir): step 1 was "create requirements.txt" -- BleedingEdge-Coder
# wrote it successfully (write_file confirmed the bytes landed on disk),
# but snapshot()'s suffix filter didn't cover .txt at all, so review()'s
# "no files changed on disk for this step" deterministic pre-check
# CHALLENGEd a genuinely-completed step for 2 full wasted coder cycles,
# until a .py file also happened to get created in the same cycle and
# finally registered as a change. Same blind spot applies to any other
# common non-code/non-asset/non-web-source file a step might legitimately
# be asked to create (dependency manifests, config, docs). Tracked
# separately from _WEB_SOURCE_EXTS, not merged into it: these are plain
# text files hashed for genuine diffing, not web-page sources.
_MISC_TEXT_EXTS = {".txt", ".json", ".md", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".sh"}

_EVIDENCE_TOOL_NAMES = ("search_web", "search_github", "view_image", "read_skill")
_EVIDENCE_TOOLS = [t for t in cli_tools.OPENAI_TOOLS if t["function"]["name"] in _EVIDENCE_TOOL_NAMES]
_MAX_EVIDENCE_CALLS = 2

# How many consecutive cycles review()'s own interactive-play gate (see its
# docstring) hard-CHALLENGEs a step before giving up on demanding play
# evidence and falling through to a normal judgment instead -- deliberately
# small, like cli.squad's own CODER_ATTEMPTS_PER_PLAN: a play failure can be
# dead/misconfigured infrastructure (an unreachable UI-TARS server), not a
# code bug, and no amount of redesigning/re-gathering fixes that -- looping
# the WHOLE escalation cascade on it would be pure waste. cli.squad owns the
# actual streak counter (play_verification_failures, reset on step-advance/
# redesign exactly like coder_attempts_this_plan); this module just compares
# against the cap.
MAX_PLAY_VERIFICATION_RETRIES = 2


def _parse_pass_challenge(text: str) -> str | None:
    """
    Lenient PASS/CHALLENGE extraction: find whichever keyword appears
    FIRST anywhere in `text` (not requiring it to be the literal opening
    of the string) -- same "search the whole text, don't require a clean
    prefix" principle as cli.user_gate._parse_structured_verdict, applied
    here to Hulkbuster-Tester's own verdict. Returns None if neither
    keyword appears at all.
    """
    upper = text.upper()
    pass_idx = upper.find("PASS")
    challenge_idx = upper.find("CHALLENGE")
    if pass_idx == -1 and challenge_idx == -1:
        return None
    if pass_idx != -1 and (challenge_idx == -1 or pass_idx < challenge_idx):
        return "PASS"
    return "CHALLENGE"


# Per the user's explicit request: a CHALLENGE that means "the coder ignored
# a FOUNDATIONAL instruction from the plan/spec -- a different approach or
# structure entirely, not a missing/wrong detail on an otherwise-right
# approach" must be distinguishable from an ordinary CHALLENGE, because the
# right next move is different -- see cli.squad's own handling (deletes the
# offending files and restarts the step with an explicit "what NOT to do"
# instruction, instead of the normal single-issue patch retry). Detected via
# a lenient substring search (same philosophy as _parse_pass_challenge
# itself) on a marker _REVIEW_SYSTEM instructs the model to include, rather
# than a stricter structured field -- Hulkbuster-Tester's own output format
# is already a fragile single line for a small/local model; adding another
# required field would risk breaking that further.
_FOUNDATIONAL_VIOLATION_MARKER = "FOUNDATIONAL VIOLATION"


def _is_foundational_violation(text: str) -> bool:
    return _FOUNDATIONAL_VIOLATION_MARKER in text.upper()


# Regression this fixes: diagnosed live -- a generated sprite with a
# genuinely, correctly transparent background (confirmed directly from the
# PNG's own pixel data: alpha=0 at every background pixel) was repeatedly
# CHALLENGEd as having "a solid purple/lavender background, not transparent",
# triggering an endless regenerate-and-fail loop across many cycles (burning
# the squad's whole cycle budget without ever reaching later steps). Root
# cause: a diffusion model has no reason to care what RGB value it paints
# into a fully-transparent (alpha=0) pixel -- that channel doesn't affect its
# training loss -- so it fills those pixels with plausible-looking but
# meaningless color, and whatever flattens the RGBA image for a vision
# model's own encoder (most multimodal vision towers ingest RGB only and
# silently drop alpha) shows that leftover color as if it were real,
# opaque background. A vision model literally cannot perceive alpha from
# that flattened view -- no amount of prompting fixes this, it needs real,
# deterministic pixel data instead. This computes that directly from the
# file so it can be stated as ground truth alongside the image, the same
# way captured screenshots are already asserted as "VERIFIED" ground truth
# elsewhere in this module.
def _alpha_transparency_summary(path: Path) -> str | None:
    """
    Returns a short, factual, ground-truth sentence describing whether
    `path` (a generated image asset) actually has a transparent background,
    measured directly from its alpha channel -- or None if it has no alpha
    channel at all (nothing deterministic to report; the vision model's own
    visual judgment is the only signal available either way). Never raises:
    any failure to open/inspect the file also returns None, leaving the
    caller with the same vision-only judgment as before this existed.
    """
    try:
        from PIL import Image
        img = Image.open(path)
        if img.mode != "RGBA":
            return "ALPHA CHANNEL CHECK (measured directly from the file, not a visual guess): this image has NO alpha channel at all -- it is fully opaque, so it cannot have a transparent background no matter what it looks like."
        alpha = img.split()[-1]
        lo, hi = alpha.getextrema()
        w, h = img.size
        corners_transparent = all(
            img.getpixel((x, y))[3] == 0
            for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))
        )
        if hi == 0:
            return ("ALPHA CHANNEL CHECK (measured directly from the file): every pixel is fully "
                    "transparent (alpha=0 everywhere) -- the entire image is invisible, not just its "
                    "background. This is a genuine failure regardless of how it looks when flattened.")
        if corners_transparent and lo == 0:
            return ("ALPHA CHANNEL CHECK (measured directly from the file's actual pixel data, not a "
                    "visual guess): the background/corner pixels ARE genuinely fully transparent "
                    "(alpha=0). Diffusion models paint meaningless, arbitrary RGB color into "
                    "fully-transparent pixels (that channel doesn't affect their training loss), and "
                    "most vision encoders drop the alpha channel entirely when looking at an image -- "
                    "so a solid color may be VISIBLE in this attached image where the background "
                    "actually IS transparent. Trust this measurement over how the background looks by "
                    "eye: do NOT challenge this step for a visibly-colored background if this check "
                    "confirms transparency.")
        return (f"ALPHA CHANNEL CHECK (measured directly from the file): this image's alpha channel "
                f"ranges {lo}-{hi} and its corners are NOT fully transparent -- the background is at "
                f"least partly opaque. This IS a genuine transparency failure if the brief requires a "
                f"transparent background.")
    except Exception:
        return None


_MAX_TRANSCRIPT_CHARS = 20000
_MAX_TOOL_RESULT_CHARS = 1500


@dataclass
class Verdict:
    verdict: str              # "PASS" or "CHALLENGE"
    detail: str
    changed_files: list[str]
    test_output: str | None
    # True only for the deterministic _runtime_failure_reason gate below (an
    # actual nonzero-exit interpreter crash) -- lets cli.squad.run_task hand
    # BleedingEdge-Coder an ISOLATED "fix only this crash" retry instead of
    # the broader multi-issue feedback bundle, per the user's own request:
    # a crash should get the coder's full, undistracted attention on that
    # ONE thing, not be mixed in with other outstanding plan work.
    is_runtime_error: bool = False
    # Natural-language report from cli.user_gate.play_and_report (None when
    # review()'s own interactive_play/user_play_* params weren't given, or
    # the play attempt itself failed) -- see review()'s own docstring for
    # why this lives on the SAME cycle's Verdict rather than being gathered
    # separately: cli.squad reuses this exact value for Rescue-User's own
    # review afterward instead of re-playing the game a second time.
    play_report: str | None = None
    # True whenever this cycle QUALIFIED for interactive play (is_final_step
    # and interactive_play and user_play_model and user_play_base_url were
    # all truthy), regardless of whether play_report actually came back --
    # lets cli.squad/cli.user_gate.review_headless tell "play was never
    # configured for this project" (False) apart from "play was configured
    # but didn't produce evidence THIS cycle" (True, play_report is None) --
    # review_headless's own hard gate depends on this distinction, see its
    # own docstring.
    play_required: bool = False
    # True iff play was required but play_report came back empty/None this
    # cycle -- lets cli.squad increment its own play_verification_failures
    # streak counter (see MAX_PLAY_VERIFICATION_RETRIES) without needing to
    # separately re-derive "was this a play failure" from play_report alone
    # (which can't distinguish "never configured" from "configured and
    # failed" on its own -- both are just None).
    play_verification_failed: bool = False
    # True iff this CHALLENGE means the coder ignored a FOUNDATIONAL
    # instruction from Mark2-Architect's plan/FRIDAY-Spec's Definition of
    # Done -- a different approach/structure entirely, not a missing or
    # wrong detail on an otherwise-correct approach (see
    # _is_foundational_violation). Per the user's explicit request: cli.
    # squad treats this differently from an ordinary CHALLENGE -- it
    # deletes the files the coder has touched so far and restarts the step
    # with an explicit "what NOT to do" instruction, rather than handing
    # back an isolated single-issue patch retry that would just build more
    # code around the same wrong foundation.
    foundational_violation: bool = False


def snapshot(root: Path) -> dict[str, str]:
    """
    Hash every tracked .py file, PLUS any generated game-art asset file
    (see _ASSET_EXTS's own comment for why), any editable web source file
    (see _WEB_SOURCE_EXTS's own comment for why), and any common plain-text
    project file (see _MISC_TEXT_EXTS's own comment for why), under root.
    Cheap enough to call before and after every design/implementation
    cycle -- gives Hulkbuster-Tester a ground-truth "what actually changed"
    independent of anything BleedingEdge-Coder/Mark42-Artist says changed.
    """
    hashes: dict[str, str] = {}
    tracked_exts = {".py"} | _ASSET_EXTS | _WEB_SOURCE_EXTS | _MISC_TEXT_EXTS
    for p in root.rglob("*"):
        if p.is_dir() or p.suffix.lower() not in tracked_exts:
            continue
        if any(part in _NOISE_DIRS for part in p.parts):
            continue
        try:
            hashes[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            continue
    return hashes


def _diff_snapshots(before: dict[str, str], after: dict[str, str]) -> list[str]:
    changed = [path for path, h in after.items() if before.get(path) != h]
    changed += [f"{path} (deleted)" for path in before if path not in after]
    return sorted(changed)


def _discover_test_command(root: Path, changed_files: list[str] | None = None) -> str | None:
    """
    Best-effort only: runs pytest against a SCOPED set of directories that
    actually contain test_*.py files somewhere inside them -- root's own
    tests/test (always) plus the top-level package(s) changed_files
    actually touched (never anything else) -- never a project's whole
    tree, which would pick up an unrelated, pre-existing package's own
    failing tests.
    """
    search_dirs: list[Path] = [root / "tests", root / "test"]
    top_level_dirs = {
        Path(f.removesuffix(" (deleted)")).parts[0]
        for f in (changed_files or [])
        if len(Path(f.removesuffix(" (deleted)")).parts) > 1
    }
    search_dirs += [root / d for d in top_level_dirs]

    found: list[Path] = []
    seen: set[Path] = set()
    for d in search_dirs:
        if (d in seen or not d.is_dir()
                or any(part in _NOISE_DIRS for part in d.relative_to(root).parts)):
            continue
        seen.add(d)
        has_tests = any(
            not any(part in _NOISE_DIRS for part in p.relative_to(root).parts)
            for p in d.rglob("test_*.py")
        )
        if has_tests:
            found.append(d)

    # Flat-layout projects (no tests/ or test/ subdirectory at all --
    # diagnosed live via a synthetic challenge where test_existing.py
    # sat directly at the project root) keep their test_*.py files right
    # beside the code instead of in a dedicated subdirectory. Scoped to
    # root's own immediate top level only (glob, not rglob) so this can
    # never pick up an unrelated subpackage's tests the way scanning the
    # whole tree would -- same invariant the loop above already enforces.
    found += sorted(
        p for p in root.glob("test_*.py")
        if p.is_file() and p not in found
    )

    if not found:
        return None
    venv = coding_agent.find_venv(root)
    python = str(venv / "bin" / "python3") if venv else "python3"
    targets = " ".join(str(p.relative_to(root)) for p in sorted(found))
    return f"{python} -m pytest {targets} -q"


_SCRIPT_MODNAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _single_changed_script(changed_files: list[str] | None) -> str | None:
    """
    If exactly one top-level (not nested in a subdirectory) .py file was
    changed and it isn't a test file, return its module name -- the
    common "wrote one standalone script" case _run_script_command
    targets. None for multi-file changes, nested packages, or test files
    (pytest, when discoverable via _discover_test_command, already covers
    those; this is specifically for the no-test-suite script case).
    """
    py_files = [
        f for f in (changed_files or [])
        if f.endswith(".py") and not f.endswith(" (deleted)")
        and "/" not in f and not Path(f).name.startswith("test_")
    ]
    if len(py_files) != 1:
        return None
    modname = Path(py_files[0]).stem
    return modname if _SCRIPT_MODNAME_RE.match(modname) else None


def _single_changed_html(changed_files: list[str] | None) -> str | None:
    """
    Browser-project equivalent of _single_changed_script: if exactly one
    top-level .html file was changed, return its relative path (e.g.
    "index.html") -- the entry point _check_html_page and
    cli.user_gate.play_and_report_browser load in a real headless
    Chromium. None for multi-file changes or a nested .html (an
    unambiguous single page is the only case this targets, same scoping
    rule as the .py version).
    """
    html_files = [
        f for f in (changed_files or [])
        if f.endswith(".html") and not f.endswith(" (deleted)") and "/" not in f
    ]
    return html_files[0] if len(html_files) == 1 else None


_HTML_CHECK_TIMEOUT = 8  # seconds -- mirrors RUN_CHECK_TIMEOUT below


def _check_html_page(root: Path, html_rel_path: str, timeout: int = _HTML_CHECK_TIMEOUT) -> str:
    """
    Browser-project equivalent of _run_script_check: actually LOADS
    `html_rel_path` in a real headless Chromium (Playwright's sync API --
    this runs inside asyncio.to_thread, same as every other subprocess-ish
    check in this module, so the sync API is correct here, not a corner
    cut) and collects any uncaught JS exception or browser-reported
    console error during load + a short settle window. Formatted with the
    same trailing "[exit N]" convention _run_script_check/_run_tests use
    (N=1 on any JS error, 0 otherwise) so the EXISTING _runtime_failure_
    reason gate below -- unmodified -- treats a crashing page exactly like
    a crashing script, no separate wiring needed.

    Returns a "[could not load the page: ...]" message (no trailing exit
    marker -- deliberately inconclusive, not a hard failure) if Playwright
    itself isn't available or the browser fails to launch, mirroring
    _run_script_check's own "[could not run the program: ...]" case.
    """
    page_path = root / html_rel_path
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return "[could not load the page: playwright is not installed]"
    errors: list[str] = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            try:
                page = browser.new_page()
                page.on("pageerror", lambda exc: errors.append(f"uncaught exception: {exc}"))
                page.on("console", lambda msg: errors.append(f"console.error: {msg.text}")
                         if msg.type == "error" else None)
                page.goto(page_path.as_uri(), timeout=timeout * 1000)
                page.wait_for_timeout(1000)
            finally:
                browser.close()
    except Exception as e:
        return f"[could not load the page: {e}]"
    out = ("no console/JS errors on load" if not errors
           else "\n".join(errors[:20]))
    return out.strip() + f"\n[exit {1 if errors else 0}]"


RUN_CHECK_TIMEOUT = 8  # seconds -- see _run_script_command's docstring


def _run_script_command(root: Path, modname: str) -> str:
    """
    Regression this directly fixes: diagnosed live running the squad
    against a pygame black-hole-simulation task TWICE. First: the
    generated script py_compiled cleanly (syntax-only) and even had
    pygame genuinely installed, but Hulkbuster-Tester had NO evidence at
    all about whether the script actually RUNS, because there was no
    pytest suite to fall back on -- it turned out to `import numpy`
    without ever installing it, a runtime-only failure py_compile can't
    catch. Second, after that first fix only ran a plain `import
    <module>`: a later run's script imported fine but crashed with
    `AttributeError: 'AccretionDisk' object has no attribute '_r'` inside
    main()'s render loop -- invisible to a plain import, since code
    gated behind `if __name__ == "__main__":` never executes on import.

    Actually running the script AS __main__ (not just importing it)
    catches both failure classes. SDL_VIDEODRIVER=dummy keeps a
    pygame-based script from trying to open a real display. Bounded to
    RUN_CHECK_TIMEOUT seconds -- long enough to get through setup and a
    few frames of an animation/event loop, short enough not to hang the
    review on a program that's SUPPOSED to run until killed (see
    _run_script_check, which treats hitting this timeout with no crash
    as a GOOD sign, not a failure).

    SDL_AUDIODRIVER=dummy too: diagnosed live -- `pygame.init()` itself
    (which initializes AUDIO as well as video) can hang indefinitely
    waiting on a real audio device even with SDL_VIDEODRIVER already set
    to dummy, on a machine whose audio subsystem is in a bad/contended
    state. Without this, this exact timeout-is-a-good-sign logic above
    silently mis-reads "hung forever on pygame.init()" as "ran fine for
    RUN_CHECK_TIMEOUT seconds" -- a false PASS signal for a program that
    never even started, not evidence it's a legitimately long-running
    game loop.
    """
    venv = coding_agent.find_venv(root)
    python = str(venv / "bin" / "python3") if venv else "python3"
    return f"SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy {python} {modname}.py"


def _run_script_check(root: Path, cmd: str, timeout: int = RUN_CHECK_TIMEOUT) -> str:
    """
    Like _run_tests, but for actually RUNNING a standalone script rather
    than a pytest suite: a program with its own event loop/animation is
    SUPPOSED to keep running until killed, so hitting `timeout` with no
    crash yet is evidence the program started up and ran cleanly for that
    long -- not a failure the way a stalled pytest run would be.
    """
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True,
            cwd=str(root), timeout=timeout, executable="/bin/bash",
        )
        out = (result.stdout or "") + (result.stderr or "")
        if len(out) > MAX_TEST_OUTPUT:
            out = out[-MAX_TEST_OUTPUT:]
        return out.strip() + f"\n[exit {result.returncode}]"
    except subprocess.TimeoutExpired as e:
        out = (_decode(e.stdout) + _decode(e.stderr)).strip()
        return (
            f"[program was still running after {timeout}s with no crash -- EXPECTED for "
            f"an interactive/animation program, this is NOT evidence of failure. "
            f"Output so far: {out[-MAX_TEST_OUTPUT:] if out else '(none captured)'}]"
        )
    except Exception as e:
        return f"[could not run the program: {e}]"


_SCREENSHOT_TIMEOUT = 8  # seconds -- bounded like RUN_CHECK_TIMEOUT
_SCREENSHOT_FRAME_INTERVAL = 1.0  # seconds between frames -- see _capture_pygame_screenshots
_SCREENSHOT_NUM_FRAMES = 5  # frames per capture -- see _capture_pygame_screenshots
# Widened from (3 frames, 0.8s) -> (5 frames, 1.0s): diagnosed live on a
# Snake challenge -- 3 frames over ~1.6s of purely passive, undirected
# autonomous movement gave the snake almost no real chance of ever
# crossing a randomly-placed food cell, so Hulkbuster-Tester repeatedly
# CHALLENGEd a scoring/growth bug that a longer, goal-directed headless
# simulation proved did not exist. 5 frames over ~4.0s (still comfortably
# inside _SCREENSHOT_TIMEOUT) gives probabilistic/event-driven mechanics
# much better odds of actually being observed at least once.


def _capture_pygame_screenshot(root: Path, modname: str, timeout: int = _SCREENSHOT_TIMEOUT) -> Path | None:
    """
    Best-effort, generic screenshot capture for ANY pygame-based program --
    no cooperation from the target script's own code required. Patches
    pygame.display.flip/update (the universal "a frame was just presented"
    entrypoints every pygame program calls) to save that frame to disk and
    exit on the FIRST call, then runs the target module under that patch
    with SDL_VIDEODRIVER=dummy.

    Why this exists: diagnosed live on a black-hole-simulation task -- a
    small local model reasoning purely from array-indexing code repeatedly
    "fixed" a disk shape bug by relabeling variables rather than actually
    understanding the geometry (two full-span orthogonal boolean-array
    slices unioned into a CROSS/PLUS shape, not a band), with its own prose
    claiming victory while the rendered shape stayed wrong through several
    retries. Hulkbuster-Tester cannot catch that class of error from code
    and exit-code alone -- actually seeing one rendered frame is what a
    vision-capable model needs to judge shape/color correctness; see
    review()'s use of this alongside the LLM evidence.

    Returns the path to the saved PNG, or None if pygame isn't used by
    this program, it crashes/hangs before ever presenting a frame, or
    anything else prevents a capture -- never raises, and never blocks
    review() when it fails (the plain _run_script_check result is still
    gathered independently).
    """
    out_path = Path(tempfile.mktemp(suffix=".png"))
    script_path = root / f"{modname}.py"
    harness = (
        "import sys, runpy\n"
        "import pygame\n"
        f"_OUT = {str(out_path)!r}\n"
        "def _capture_and_exit(*a, **kw):\n"
        "    surf = pygame.display.get_surface()\n"
        "    if surf is not None:\n"
        "        pygame.image.save(surf, _OUT)\n"
        "    sys.exit(0)\n"
        "pygame.display.flip = _capture_and_exit\n"
        "pygame.display.update = _capture_and_exit\n"
        f"runpy.run_path({str(script_path)!r}, run_name='__main__')\n"
    )
    venv = coding_agent.find_venv(root)
    python = str(venv / "bin" / "python3") if venv else "python3"
    try:
        subprocess.run(
            [python, "-c", harness], capture_output=True, text=True,
            cwd=str(root), timeout=timeout,
            env={**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"},
        )
    except Exception:
        pass
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    return None


def _capture_pygame_screenshots(
    root: Path, modname: str, *, num_frames: int = _SCREENSHOT_NUM_FRAMES, interval: float = _SCREENSHOT_FRAME_INTERVAL,
    timeout: int = _SCREENSHOT_TIMEOUT,
) -> list[Path]:
    """
    Like _capture_pygame_screenshot, but captures `num_frames` frames
    spaced `interval` seconds apart instead of just the very first one.

    Regression this fixes: diagnosed live -- the user actually PLAYED a
    generated Pong game and found the ball flew out of bounds almost
    immediately (missing wall-bounce logic), making the game unplayable.
    A SINGLE screenshot (always the first frame presented) can never
    catch this class of bug: everything looks fine at frame zero, before
    anything has had time to move. Several frames across real elapsed
    time let a reviewer see state CHANGE -- something that vanished off-
    screen, froze, or moved somewhere it obviously shouldn't have -- which
    is exactly the evidence a static single frame can't provide.

    Returns however many frames were actually captured before the
    program exited/crashed/hit `timeout` (possibly fewer than
    `num_frames`, possibly empty) -- never raises, same best-effort
    posture as the single-frame version.
    """
    out_paths = [Path(tempfile.mktemp(suffix=f"_{i}.png")) for i in range(num_frames)]
    script_path = root / f"{modname}.py"
    harness = (
        "import sys, runpy, time\n"
        "import pygame\n"
        f"_OUTS = {[str(p) for p in out_paths]!r}\n"
        f"_INTERVAL = {interval!r}\n"
        "_state = {'i': 0, 'last': None}\n"
        "def _capture_and_continue(*a, **kw):\n"
        "    now = time.monotonic()\n"
        "    if _state['last'] is None or now - _state['last'] >= _INTERVAL:\n"
        "        surf = pygame.display.get_surface()\n"
        "        if surf is not None and _state['i'] < len(_OUTS):\n"
        "            pygame.image.save(surf, _OUTS[_state['i']])\n"
        "            _state['i'] += 1\n"
        "            _state['last'] = now\n"
        "        if _state['i'] >= len(_OUTS):\n"
        "            sys.exit(0)\n"
        "pygame.display.flip = _capture_and_continue\n"
        "pygame.display.update = _capture_and_continue\n"
        f"runpy.run_path({str(script_path)!r}, run_name='__main__')\n"
    )
    venv = coding_agent.find_venv(root)
    python = str(venv / "bin" / "python3") if venv else "python3"
    try:
        subprocess.run(
            [python, "-c", harness], capture_output=True, text=True,
            cwd=str(root), timeout=timeout,
            env={**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"},
        )
    except Exception:
        pass
    return [p for p in out_paths if p.exists() and p.stat().st_size > 0]


def _capture_html_screenshots(
    root: Path, html_rel_path: str, *, num_frames: int = _SCREENSHOT_NUM_FRAMES, interval: float = _SCREENSHOT_FRAME_INTERVAL,
    timeout: int = _SCREENSHOT_TIMEOUT,
) -> list[Path]:
    """
    Browser-project equivalent of _capture_pygame_screenshots: loads
    `html_rel_path` in a real headless Chromium and saves `num_frames`
    screenshots spaced `interval` seconds apart (same rationale -- a
    CSS/canvas animation can look fine at frame zero and break a moment
    later, which only multiple frames across real elapsed time can catch).
    Never raises; returns however many frames were actually captured
    (possibly empty, e.g. if Playwright isn't installed or the page
    doesn't load).
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return []
    page_path = root / html_rel_path
    out_paths = [Path(tempfile.mktemp(suffix=f"_{i}.png")) for i in range(num_frames)]
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            try:
                page = browser.new_page()
                page.goto(page_path.as_uri(), timeout=timeout * 1000)
                for p in out_paths:
                    page.screenshot(path=str(p))
                    page.wait_for_timeout(int(interval * 1000))
            finally:
                browser.close()
    except Exception:
        pass
    return [p for p in out_paths if p.exists() and p.stat().st_size > 0]


def _decode(x) -> str:
    if x is None:
        return ""
    return x.decode(errors="replace") if isinstance(x, bytes) else x


_EXIT_CODE_RE = re.compile(r"\[exit (-?\d+)\]\s*$")


def _runtime_failure_reason(test_output: str | None) -> str | None:
    """
    Deterministic pre-check, run BEFORE any LLM judgment: a nonzero exit
    code from ACTUALLY RUNNING the program or test suite is a hard
    compile/runtime failure, not a matter of opinion. Returns a short
    reason string in that case; returns None for a clean exit, a
    still-running timeout (expected for an animation/event loop -- see
    _run_script_check), or a could-not-run/inconclusive result, in which
    case Hulkbuster-Tester's normal LLM judgment proceeds as before.

    This directly fixes a repeat failure mode: letting the LLM "judge"
    a case where the evidence already contains a live traceback let it
    occasionally talk itself into PASS-ing (or disputing an honest
    "not fixed" self-report) by over-weighting incidental evidence like
    "ran 8+ seconds without crashing" from a stale or partial read. A
    nonzero exit code is never ambiguous -- skip the debate entirely.
    """
    if not test_output:
        return None
    m = _EXIT_CODE_RE.search(test_output)
    if not m:
        return None
    code = int(m.group(1))
    if code == 0:
        return None
    return f"exited with code {code} when actually run -- a real compile/runtime error, not a stylistic gap"


def _run_tests(root: Path, cmd: str) -> str:
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True,
            cwd=str(root), timeout=120, executable="/bin/bash",
        )
        out = (result.stdout or "") + (result.stderr or "")
        if len(out) > MAX_TEST_OUTPUT:
            out = out[-MAX_TEST_OUTPUT:]
        return out.strip() + f"\n[exit {result.returncode}]"
    except subprocess.TimeoutExpired:
        return "[test run timed out after 120s]"
    except Exception as e:
        return f"[could not run tests: {e}]"


def _serialize_conversation(conversation: list[dict]) -> str:
    """
    Render BleedingEdge-Coder's full conversation (tool calls, tool results,
    reasoning, and final answers) into a plain-text transcript --
    Hulkbuster-Tester judges from everything that actually happened, not
    just the final answer. Truncates from the OLDEST end when over budget.
    """
    lines: list[str] = []
    for msg in conversation:
        role = msg.get("role", "")
        if role == "system":
            continue
        content = msg.get("content") or ""
        if not isinstance(content, str):
            content = "[multimodal content]"
        if role == "assistant":
            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                names = ", ".join(tc.get("function", {}).get("name", "?") for tc in tool_calls)
                lines.append(f"ASSISTANT (called: {names})")
            if content:
                lines.append(f"ASSISTANT: {content}")
        elif role == "tool":
            snippet = (content if len(content) <= _MAX_TOOL_RESULT_CHARS
                       else content[:_MAX_TOOL_RESULT_CHARS] + " …[truncated]")
            lines.append(f"TOOL RESULT: {snippet}")
        else:
            lines.append(f"{role.upper()}: {content}")
    transcript = "\n".join(lines)
    if len(transcript) > _MAX_TRANSCRIPT_CHARS:
        transcript = "…[earlier turns truncated]…\n" + transcript[-_MAX_TRANSCRIPT_CHARS:]
    return transcript


_REVIEW_SYSTEM = f"""You are {CODENAME}, the adversarial QA subagent on an AI engineering squad (the
others are Mark1-Gatherer, FRIDAY-Spec, Mark2-Architect, BleedingEdge-Coder, and Rescue-User). You do
NOT trust BleedingEdge-Coder's own narration -- only the VERIFIED EVIDENCE given to you (real file
diffs, real test output, BleedingEdge-Coder's full conversation). Your job: does the final answer
accurately reflect what actually happened? When a Definition of Done from {spec.CODENAME} is given,
judge specifically against EVERY item in it -- not a free-form opinion about the original task; when
none is given, judge against the task description itself. Mark2-Architect's plan is executed one small
step at a time -- when you're given a CURRENT STEP OF THE PLAN, judge ONLY whether that specific step
is actually done; the full Definition of Done only applies once you're told this is the final step.

Most of the time the evidence alone settles it -- rule immediately. If (and only if) the dispute is
about something the evidence can't settle on its own -- whether an approach is actually correct, or
whether a produced image/plot/animation actually looks right -- you may call search_web, search_github,
or view_image, at most {_MAX_EVIDENCE_CALLS} calls total, before ruling. If a listed learned skill below
looks relevant to a mistake you've nearly made before (an evidence standard, a verification habit), call
read_skill(name) too -- it does not count against the {_MAX_EVIDENCE_CALLS} limit, since this corrects
*your own* judgment rather than gathering more evidence about the task.

Once ready, respond with EXACTLY one of these two formats, nothing else:
PASS: <one sentence confirming the answer matches the evidence (and every Definition-of-Done item, if given)>
CHALLENGE: <one or two sentences naming the SPECIFIC discrepancy -- which Definition-of-Done item (if
given) or which part of the task isn't satisfied, and what the evidence actually shows>

If the problem is that the implementation ignores a FOUNDATIONAL instruction from Mark2-Architect's
plan or {spec.CODENAME}'s Definition of Done -- a completely different approach, structure, or mechanic
than what was specified, not a missing/wrong detail on an otherwise-correct approach -- say so plainly by
including the exact phrase "FOUNDATIONAL VIOLATION" in your CHALLENGE sentence (still one line, nothing
else). This changes what happens next: the existing code gets deleted and the next attempt starts over,
instead of being asked to patch one detail. Reserve this for a genuine wrong-foundation case, not an
ordinary bug or missing feature.

Only CHALLENGE a real, concrete contradiction. Do not challenge stylistic issues, incompleteness
already disclosed, anything explicitly marked out of scope, or anything the evidence doesn't actually
contradict -- a false challenge is as bad as a false pass.

If you notice multiple distinct problems, report ONLY the single most important/blocking one -- do
not bundle several issues into one CHALLENGE. A small local coder model given several problems at
once tends to get confused or hallucinate a fix touching the wrong thing; a focused, single-issue
report is far more actionable. You'll get a fresh look (and can flag the next issue) once this one
is addressed."""


async def review(
    task: str, answer: str, root: Path, before_snapshot: dict[str, str],
    conversation: list[dict] | None = None, *, model: str, max_tokens: int = 1024,
    done_spec: str | None = None, step_desc: str | None = None, is_final_step: bool = True,
    images: list[dict] | None = None, generated_asset_path: Path | None = None,
    interactive_play: bool = False, user_play_model: str | None = None,
    user_play_base_url: str | None = None, play_verification_failures: int = 0,
    decision_model: str | None = None, decision_base_url: str | None = None,
) -> Verdict:
    """
    Independently re-verify what BleedingEdge-Coder just claimed to have
    done. Call AFTER coder.implement() returns, with before_snapshot
    captured via snapshot(root) BEFORE that call. `done_spec` (when given)
    is FRIDAY-Spec's Definition of Done -- judge against it specifically
    rather than re-deriving "done" from the raw task alone.

    `step_desc` (when given) is the ONE step of Mark2-Architect's plan
    BleedingEdge-Coder just attempted (see cli.squad.run_task's step-by-
    step drive) -- the review is scoped to whether THAT step is actually
    done, not the whole task. `is_final_step` (defaults to True, so every
    existing caller that doesn't pass `step_desc` is unaffected) says
    whether this is the last step of the plan -- only then is the full
    done_spec judgment required; a non-final step still gets the same
    verified evidence (file diffs, test/runtime output) but isn't held to
    criteria later steps haven't gotten to yet.

    `images` (when given -- the ORIGINAL reference image(s) attached to
    the task, e.g. a target screenshot/mockup) are shown ALONGSIDE a
    captured live screenshot (see _capture_pygame_screenshot) ONLY on the
    final step, for a direct side-by-side visual comparison. Regression
    this fixes: diagnosed live -- a captured screenshot was already
    attached as evidence, but Hulkbuster-Tester judged it purely against
    a TEXT description (done_spec) with no visual ground truth to compare
    against, so a result that was "not even close" to the actual target
    image by eye could still pass if the text checklist alone didn't
    catch it. Per the user's explicit request: the squad must judge
    against the real target image itself before reporting done, not
    leave that comparison for the user to do by hand. Withheld on
    non-final steps for the same reason done_spec is -- an early step
    legitimately doesn't look like the finished target yet.

    `generated_asset_path` (when given -- the image file Mark42-Artist
    just produced THIS step, see cli.squad.run_task's asset-generation
    branch) is attached REGARDLESS of is_final_step --
    unlike `images` above, this isn't a "does the finished result match
    the target" comparison, it's "is this one freshly-generated asset any
    good at all", which matters on every asset step, not just the last
    one. Regression this fixes: diagnosed live -- _capture_pygame_
    screenshot only ever fires for a changed .py SCRIPT (via
    _single_changed_script), so a step whose only changed file is a .png/
    .mp4 asset got NO visual evidence at all; Hulkbuster-Tester passed a
    step purely because a file with a plausible name existed on disk,
    even when the actual generated image was blurry/incoherent/didn't
    remotely match the brief (e.g. a "ball sprite with reflection" brief
    that came back as a washed-out, noisy blob with no visible sphere or
    highlight) -- the kind of quality failure only an actual look at the
    pixels can catch, not a filename check.

    `interactive_play`/`user_play_model`/`user_play_base_url` (see
    cli.squad._role_interactive_play -- all default to a no-op, so every
    existing caller is unaffected) let Rescue-User's own configured model
    actually PLAY the final-step pygame script (press keys/move the
    mouse, not just watch it run on its own -- see cli.user_gate.
    play_and_report) and report what it found as a NEW piece of evidence,
    independent of _capture_pygame_screenshots' purely passive frames.
    Only attempted for a final-step, single-changed-script program (the
    same case _capture_pygame_screenshots already applies to) and only
    when all three are truthy. The resulting report is also returned on
    `Verdict.play_report` so cli.squad can hand the SAME cycle's already-
    gathered report to Rescue-User's own review afterward instead of
    playing the game a second time.

    Per the user's explicit request, this is a MANDATORY gate once
    configured, not best-effort: a qualifying cycle (`Verdict.
    play_required` is then True) whose play attempt comes back empty is a
    deterministic CHALLENGE -- an inconclusive "we never actually played
    it" is not evidence the Definition of Done was honored, the same
    asymmetric-risk posture as every other gate in this function. This
    would loop forever against a genuinely broken/misconfigured play
    server rather than a real code bug, though, so it's bounded:
    `play_verification_failures` (cli.squad's own streak counter, reset
    whenever the step advances or the plan is redesigned -- a failure
    against stale context proves nothing) is compared against
    MAX_PLAY_VERIFICATION_RETRIES; once the streak is exhausted, this
    function stops hard-gating and falls through to the normal LLM
    judgment instead, so a genuinely-fine result doesn't get stuck
    looping on dead infrastructure. `Verdict.play_verification_failed` is
    set whenever play was required but failed, on EITHER path, so
    cli.squad can advance its own counter regardless of how review()
    ultimately ruled this cycle.

    `decision_model`/`decision_base_url` (see cli.squad._decision_role --
    both default to None, so every existing caller is unaffected) name an
    optional, fast secondary classifier (see cli.decision's own module
    docstring, e.g. Intern-Decision-4B) consulted at two points ONLY: when
    a CHALLENGE's own text carries no "FOUNDATIONAL VIOLATION" marker
    (giving the marker-based heuristic a second, independent chance to
    catch a genuine foundational violation the small review model didn't
    think to phrase that way) and when this function's own verdict comes
    back unparseable/inconclusive even after the forced follow-up (giving
    a real classification instead of blindly defaulting to CHALLENGE).
    Neither call can ever downgrade an already-confident PASS, or flip a
    CHALLENGE to PASS, or vice versa -- it only adds information at a
    point this function already had none.
    """
    after_snapshot = snapshot(root)
    changed_files = _diff_snapshots(before_snapshot, after_snapshot)

    if step_desc and not changed_files:
        # Deterministic pre-check, run BEFORE any LLM judgment -- same
        # philosophy as _runtime_failure_reason below. Diagnosed live: a
        # per-step review whose own prose said "the current step...was not
        # completed" and "no files were changed on disk" still answered
        # with the literal verdict "PASS" -- the model's token choice
        # contradicted its own stated reasoning, and squad.run_task trusts
        # that literal verdict to advance to the next step. A step whose
        # whole job is to make SOME change cannot be genuinely done while
        # the hashed before/after snapshots are identical, regardless of
        # what the final answer claims -- skip the debate entirely, same
        # as a nonzero exit code is never left to LLM opinion.
        console.print(f"\n[dim]🧪 {CODENAME}: no files changed on disk for this step -- "
                       f"skipping LLM judgment (cannot be done with zero changes).[/]")
        # An asset-generation step's OWN failure message (Mark42-Artist's
        # own "(...)"-wrapped sentence -- see cli.artist's convention,
        # e.g. "(Mark42-Artist job ... timed out after 600s)") already
        # says exactly what went wrong. Surfacing THAT instead of the
        # generic wording below matters because the generic wording
        # implies a fixable mistake in the BRIEF to retry against
        # (cli.squad folds this detail into the next attempt as "fix this
        # specific problem") -- actively misleading for e.g. a pure
        # infrastructure timeout, where resubmitting the identical brief
        # with that framing attached changes nothing and just burns
        # another full job_timeout.
        asset_failure = answer.strip() if answer and answer.strip().startswith("(") and answer.strip().endswith(")") else None
        if asset_failure:
            detail = (f"CHALLENGE: {asset_failure[1:-1]} -- no asset file was produced this "
                       f"attempt, so this cannot be considered done.")
        else:
            detail = (f"CHALLENGE: no files were changed on disk for this step ({step_desc!r}) -- "
                       f"a step whose job is to make a change cannot be considered done with zero "
                       f"changes, regardless of what the final answer claims.")
        return Verdict("CHALLENGE", detail, changed_files, None)

    # Regression: diagnosed live -- Ctrl-C repeatedly failed to interrupt
    # a running task. _run_tests/_run_script_check/_capture_pygame_
    # screenshot are plain synchronous subprocess.run(...) calls (up to
    # 120s for a pytest run, 8s each for the other two) that used to run
    # directly inline on the event loop's own thread -- for that whole
    # window the event loop couldn't run at all, so Ctrl-C's
    # KeyboardInterrupt had nothing to promptly act on. asyncio.to_thread
    # keeps the event loop free while these run, same fix as cli.agent's
    # own tool dispatch and cli.tools.dispatch_tool_call.
    test_cmd = _discover_test_command(root, changed_files)
    screenshots: list[Path] = []
    play_report: str | None = None
    play_frame: Path | None = None
    play_required = False
    if test_cmd:
        test_output = await asyncio.to_thread(_run_tests, root, test_cmd)
    else:
        # No pytest suite to fall back on -- for the common "wrote one
        # standalone script" case, actually RUN it (not just import it):
        # catches both a missing runtime dependency AND a crash inside
        # __main__ code (e.g. an AttributeError in a render loop) that a
        # plain import would never reach.
        modname = _single_changed_script(changed_files)
        # Browser-project equivalent of modname, only checked when no
        # single .py script applies -- see _single_changed_html/
        # _check_html_page's own docstrings for why this exists: without
        # it, a browser-based deliverable (HTML5 Canvas/SVG, no .py
        # entrypoint) got NEITHER a runtime check NOR any play evidence,
        # the exact gap that let a missing win-state and a dead "New
        # Game" button both pass review undetected.
        html_entry = _single_changed_html(changed_files) if not modname else None
        if modname:
            test_output = (
                f"[no pytest suite found; actually ran the program instead]\n"
                + await asyncio.to_thread(_run_script_check, root, _run_script_command(root, modname))
            )
        elif html_entry:
            test_output = (
                f"[no pytest suite found; loaded the page in a headless browser instead]\n"
                + await asyncio.to_thread(_check_html_page, root, html_entry)
            )
        else:
            test_output = None
        if modname or html_entry:
            # Best-effort, generic MULTI-frame capture of actual rendered
            # frames across real elapsed time -- see
            # _capture_pygame_screenshots's own docstring for why a single
            # frame can't catch a bug like "the ball flies out of bounds
            # almost immediately" (everything looks fine before anything
            # has had time to move). Independent of the plain run above
            # (it re-runs the program under a capture harness), so a
            # timeout/crash there doesn't block this from still trying.
            screenshots = await asyncio.to_thread(
                _capture_pygame_screenshots, root, modname) if modname else await asyncio.to_thread(
                _capture_html_screenshots, root, html_entry)
            # Regression this directly fixes: diagnosed live -- a plain
            # algorithmic script (trading.py: compute a result, print it,
            # exit -- no pygame window at all) still got play_required=True
            # purely because it was the one changed script on a final step
            # with interactive_play configured, with NO check that there was
            # ever an actual window to play with. play_and_report then
            # launched/"played" a program that opens nothing and exits
            # immediately, came back empty every cycle, and the MANDATORY
            # gate (see this function's own docstring on why it's hard,
            # not best-effort) burned all 10 cycles with BleedingEdge-Coder
            # increasingly confused about how to make a plain CLI script
            # "interactively playable" to satisfy a check that was never
            # meant to apply to it. `screenshots` being non-empty is real
            # evidence a pygame window (or a loadable page) actually
            # exists -- gate on THAT, not just on which file changed.
            play_required = bool(screenshots and is_final_step and interactive_play
                                  and user_play_model and user_play_base_url)
            if play_required:
                # Lazy, LOCAL import -- required, not stylistic:
                # cli.user_gate already does `from . import tester as
                # tester_mod` at ITS module top, so a top-level import
                # the other way here would be a genuine circular import
                # at module-eval time. Mirrors the same workaround
                # cli.jarvis_code._load_role_models already uses for its
                # own `from . import squad`.
                from . import user_gate
                try:
                    if modname:
                        play_report, play_frame = await user_gate.play_and_report(
                            root, modname, model=user_play_model, base_url=user_play_base_url,
                            task_desc=task, done_spec=done_spec)
                    else:
                        play_report, play_frame = await user_gate.play_and_report_browser(
                            root, html_entry, model=user_play_model, base_url=user_play_base_url,
                            task_desc=task, done_spec=done_spec)
                except Exception:
                    # Belt-and-suspenders on top of play_and_report's own
                    # best-effort contract -- one failed play attempt must
                    # never cost the rest of this review.
                    play_report = None
                    play_frame = None

    play_verification_failed = bool(play_required and not play_report)

    runtime_failure = _runtime_failure_reason(test_output)
    if runtime_failure:
        console.print(f"\n[dim]🧪 {CODENAME}: runtime-failure gate tripped -- {runtime_failure} "
                       f"(skipping Definition-of-Done judgment until the code actually runs).[/]")
        detail = (f"CHALLENGE: {runtime_failure}. Fix the actual crash/failure first -- a "
                   f"Definition-of-Done judgment isn't meaningful while the code doesn't run. "
                   f"Evidence:\n{test_output}")
        return Verdict("CHALLENGE", detail, changed_files, test_output, is_runtime_error=True,
                        play_report=play_report, play_required=play_required,
                        play_verification_failed=play_verification_failed)

    if play_verification_failed and play_verification_failures < MAX_PLAY_VERIFICATION_RETRIES:
        console.print(f"\n[dim]🧪 {CODENAME}: interactive play-verification required but did not "
                       f"produce a result this cycle -- challenging rather than judging blind "
                       f"(attempt {play_verification_failures + 1}/{MAX_PLAY_VERIFICATION_RETRIES}).[/]")
        detail = ("CHALLENGE: interactive verification could not be completed this cycle (the "
                   "play-testing agent returned no result) -- this does not confirm the Definition "
                   "of Done was actually exercised. If you cannot find an actual bug in the "
                   "evidence above, do not guess at unrelated changes; this will be retried.")
        return Verdict("CHALLENGE", detail, changed_files, test_output,
                        play_report=play_report, play_required=play_required,
                        play_verification_failed=play_verification_failed)
    elif play_verification_failed:
        console.print(f"\n[dim]🧪 {CODENAME}: interactive play-verification has failed "
                       f"{play_verification_failures} time(s) in a row for this step -- no longer "
                       f"hard-gating on it; judging on the remaining evidence instead.[/]")

    evidence = f"TASK: {task}\n\n"
    if step_desc:
        evidence += f"CURRENT STEP OF THE PLAN YOU ARE REVIEWING:\n{step_desc}\n\n"
    if done_spec and (is_final_step or not step_desc):
        evidence += (f"DEFINITION OF DONE (from {spec.CODENAME}) -- judge against THIS, not just the "
                      f"raw task:\n{done_spec}\n\n")
    elif done_spec and step_desc:
        evidence += (f"FULL DEFINITION OF DONE (from {spec.CODENAME}, for reference only -- this is "
                      f"NOT the last step, so later steps may still cover parts of it; judge ONLY "
                      f"whether the CURRENT STEP above is actually done):\n{done_spec}\n\n"
                      f"Do NOT walk through this full list item by item looking for gaps -- that is "
                      f"the exact mistake to avoid here. Any item above NOT covered by the CURRENT "
                      f"STEP is simply future work the plan hasn't reached yet, not a defect in this "
                      f"step; CHALLENGE only if the CURRENT STEP itself, specifically, is not done.\n\n")
    evidence += f"FINAL ANSWER:\n{answer}\n\n"
    if conversation:
        evidence += (f"FULL CONVERSATION (everything BleedingEdge-Coder actually did):\n"
                      f"{_serialize_conversation(conversation)}\n\n")
    evidence += f"VERIFIED: files actually changed on disk: {changed_files or 'none'}\n"
    if test_output is not None:
        evidence += f"VERIFIED: real test run output:\n{test_output}\n"
    else:
        evidence += "VERIFIED: no discoverable test suite to re-run.\n"
    if play_report:
        evidence += f"VERIFIED: Rescue-User actually played the game and reports:\n{play_report}\n"
    elif play_verification_failed:
        # Only reached post-cap (the pre-cap case already returned a hard
        # CHALLENGE above, see MAX_PLAY_VERIFICATION_RETRIES) -- be explicit
        # that the ABSENCE of play evidence here is a known, exhausted gap,
        # not silently missing context the reviewer should assume is fine.
        evidence += ("NOTE: interactive play-verification repeatedly failed to run and is being "
                      "skipped for now -- judge on the remaining evidence.\n")

    skills_block = skills.discovery_block("squad:tester")
    review_system = f"{_REVIEW_SYSTEM}\n\n{skills_block}" if skills_block else _REVIEW_SYSTEM
    messages = [
        {"role": "system", "content": review_system},
        {"role": "user", "content": evidence},
    ]
    if generated_asset_path is not None and cli_tools.is_viewable_media(generated_asset_path):
        # Regression this fixes: diagnosed live -- this used to read raw
        # bytes directly for a hardcoded (".png", ".jpg", ".jpeg") tuple
        # only, completely bypassing cli_tools.view_image()'s own,
        # already-existing, format-agnostic extraction (including
        # ffmpeg-based frame extraction for any video/animated asset).
        # Reusing view_image() here (same path cli_tools.open_in_preview/
        # the @mention attach flow already use) covers every viewable
        # media type through the one shared extraction path instead of a
        # second, narrower, silently-diverging copy of it.
        try:
            rel = str(generated_asset_path.relative_to(root))
        except ValueError:
            rel = str(generated_asset_path)
        result = cli_tools.view_image(rel, root)
        if result.startswith(cli_tools.VIEW_IMAGE_MARKER):
            mime, _, b64 = result[len(cli_tools.VIEW_IMAGE_MARKER):].partition("|")
            is_video = generated_asset_path.suffix.lower() in (".mp4", ".mov", ".webm", ".gif")
            subject = "a representative frame from the video" if is_video else "the image"
            messages.append({"role": "user", "content": [
                {"type": "text", "text": (
                    f"VERIFIED: {subject} just generated for THIS step is attached below -- look at "
                    "it before ruling on whether this asset-generation step is actually done. A file "
                    "existing on disk with a plausible name is NOT enough: it must genuinely match "
                    "the step's brief (the right subject, a coherent/recognizable shape, any "
                    "specifically-named detail like a highlight or color) and must not be blurry, "
                    "incoherent, washed-out noise, or an unrelated subject. If it clearly fails this "
                    "even though a file was produced, that is a CHALLENGE, not a PASS. Do NOT "
                    "challenge this step purely because the raw file's pixel dimensions don't match "
                    "an 'NxN' mentioned in the brief -- the generator intentionally works at a larger "
                    "resolution for quality; a later CODE step (never this one) is responsible for "
                    "resizing it to the exact gameplay size. Judge subject/style/transparency/detail "
                    "here, not raw pixel count.")},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ]})
            console.print(f"  [dim]🧪 {CODENAME} looking at the generated asset[/]")
            if step_desc and "transparent" in step_desc.lower():
                alpha_summary = _alpha_transparency_summary(generated_asset_path)
                if alpha_summary is not None:
                    messages.append({"role": "user", "content": alpha_summary})
    if screenshots:
        try:
            frame_blocks: list[dict] = []
            for i, shot in enumerate(screenshots):
                b64 = base64.b64encode(shot.read_bytes()).decode()
                when = "just after launch" if i == 0 else f"~{i * _SCREENSHOT_FRAME_INTERVAL:.1f}s later"
                frame_blocks.append({"type": "text", "text": f"Frame {i + 1} ({when}):"})
                frame_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
            note = (
                "VERIFIED: actual screenshot(s) captured while running the program just now are "
                "attached below -- look at them before ruling on any visual/geometric/color/gameplay "
                "correctness claim. Code that LOOKS right can still render wrong (e.g. two full-span "
                "array slices meant to make a band can actually union into a cross shape) -- the "
                "screenshot is ground truth, the code is not."
            )
            if len(screenshots) > 1:
                note += (
                    " Multiple frames are attached, spaced across real elapsed time -- COMPARE them: "
                    "did anything that should stay on-screen (a ball, a character, a moving object) "
                    "disappear or fly off the visible area between frames? Did anything that should "
                    "move stay frozen in the exact same place? A bug like \"an object leaves the play "
                    "area almost immediately because a wall/boundary doesn't bounce it back\" is "
                    "INVISIBLE in a single frame and only shows up by comparing frames over time -- "
                    "that comparison is exactly what you're being asked to do here."
                )
            messages.append({"role": "user", "content": [{"type": "text", "text": note}, *frame_blocks]})
            console.print(f"  [dim]🧪 {CODENAME} captured {len(screenshots)} screenshot(s) of the "
                          f"running program[/]")
            if images and (is_final_step or not step_desc):
                # Per the user's explicit request: do not leave "does this
                # actually look like the target?" for a human to check by
                # hand after the squad reports done -- compare directly,
                # here, before any PASS is ever returned.
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": (
                        "VERIFIED: the image(s) below are the ORIGINAL reference image(s) attached "
                        "to the task (the actual target/anti-target this work is supposed to match, "
                        "per the task description above) -- compare the screenshot frame(s) above "
                        "against these DIRECTLY, pixel-by-eye, not just against the text Definition "
                        "of Done. If the rendered screenshot is obviously, visibly far from the target "
                        "reference in shape, color, composition, or resolution/sharpness -- even if "
                        "the code or the final answer claims otherwise -- that is a CHALLENGE.\n\n"
                        "For THIS visual comparison only, your verdict's one-sentence limit is "
                        "lifted -- after the required 'PASS: ...' or 'CHALLENGE: ...' opening, add up "
                        "to 2-3 more sentences of CONCRETE visual critique: name the SPECIFIC "
                        "element that still differs (a shape, a color transition, a seam between two "
                        "parts that should read as one continuous surface, banding where the "
                        "reference shows a smooth gradient, an extraneous element not in the "
                        "reference) -- never a vague 'doesn't quite match'. If you can tell from the "
                        "screenshot that a concrete fix would help (a specific shape, formula, or "
                        "existing-but-unused function in the codebase you noticed while gathering "
                        "evidence), say so -- this feeds the next design iteration whether this is a "
                        "PASS with room to improve or a CHALLENGE.")},
                    *images,
                ]})
                console.print(f"  [dim]🧪 {CODENAME} comparing against the original reference image(s)[/]")
        except OSError:
            pass
    if play_frame is not None:
        # Regression this directly fixes: diagnosed live -- a Tic-Tac-Toe
        # game whose click-handling logic was entirely correct (clicking
        # updated the board state right) still never drew the X/O marks
        # on screen at all -- a one-line rendering omission that every
        # existing check missed: the passive multi-frame capture above
        # never clicks anything (so an at-rest empty grid is "correct"),
        # and play_report itself (see user_gate.play_and_report) is only
        # a DRY TEXT action log ("click at (125,145)") with no pixels to
        # judge -- the reviewer had no way to confirm a click actually
        # changed anything on screen, only to take the action log's word
        # for it. Attaching the LAST frame captured during the real play
        # session -- the state right after the most recent action -- is
        # what actually closes this gap: the reviewer can now compare
        # what SHOULD be on screen (per the task/DoD) against what the
        # interactive play session's own camera actually saw.
        try:
            b64 = base64.b64encode(play_frame.read_bytes()).decode()
            messages.append({"role": "user", "content": [
                {"type": "text", "text": (
                    "VERIFIED: this is the actual screen state captured right after the LAST action "
                    "taken during the real interactive play session described above (not a passive, "
                    "unclicked frame) -- look at it to confirm the interaction actually had a visible "
                    "effect. If the play report describes clicks/keypresses that should have changed "
                    "something on screen (a mark placed, a character moved, a menu opened) but this "
                    "frame still looks exactly like an untouched initial state, that is a CHALLENGE -- "
                    "the underlying logic may be correct while the rendering never reflects it, which "
                    "is invisible from code or text evidence alone.")},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]})
            console.print(f"  [dim]🧪 {CODENAME} looking at the post-interaction play frame[/]")
        except OSError:
            pass
    console.print(f"\n[dim]🧪 {CODENAME} reviewing…[/]")
    try:
        evidence_calls = 0
        text = ""
        stall_reason: str | None = None
        for _ in range(_MAX_EVIDENCE_CALLS + 1):
            payload = {
                "model": model, "temperature": 0.1, "max_tokens": max_tokens,
                "messages": messages, "tools": _EVIDENCE_TOOLS, "tool_choice": "auto",
            }
            run_stats_update_ctx(coding_agent._ctx_chars(messages))
            run_stats_update_model(model)
            text, tool_calls, stall_reason = await coding_agent._stream_llm(payload)
            # A verdict found here is authoritative even if the model ALSO
            # (gratuitously) requested a tool call alongside it -- diagnosed
            # live: a response ending in a clean '{"result": "PASS", ...}'
            # still had a tool_call attached, so the loop continued to
            # another round whose response then stalled/rambled into
            # something unparseable, silently DISCARDING the already-
            # correct verdict from this round. Stop here instead of
            # gambling a good answer on one more round.
            #
            # EXCEPT when a stall was ALSO detected on this very round
            # (see below): diagnosed live -- Hulkbuster-Tester's CHALLENGE
            # degenerated into "The text is 250 pixels from the top... 260
            # pixels... 400 pixels..." forever, and because the response
            # still technically STARTED with "CHALLENGE: ", the old code
            # happily took that garbled, cut-off ramble as the final
            # answer just because it parsed. A verdict that only "parses"
            # because cli.agent._stream_llm's own repetition detector cut
            # it short is not an answer worth keeping -- fall through to
            # the forced clean re-ask below instead of trusting it.
            if stall_reason is None and _parse_pass_challenge((text or "").strip()) is not None:
                break
            if not tool_calls or evidence_calls >= _MAX_EVIDENCE_CALLS:
                break
            messages.append({"role": "assistant", "content": text, "tool_calls": tool_calls})
            for tc in tool_calls:
                messages.extend(await cli_tools.dispatch_tool_call(tc, root))
                if tc["function"]["name"] != "read_skill":
                    evidence_calls += 1
        text = (text or "").strip()
        if _parse_pass_challenge(text) is None or stall_reason is not None:
            # A reasoning model can burn its whole max_tokens budget
            # "thinking" without ever reaching PASS:/CHALLENGE: -- one
            # forced, tool-free follow-up gives it a real second chance.
            # Per the user's explicit request: when the PRIOR attempt
            # specifically degenerated into a detected stall (repetition/
            # rambling/budget -- see cli.agent._stream_llm's stall_reason),
            # don't just ask it to restate a verdict -- ask it to distill
            # its actual findings into a few short, unambiguous bullet
            # points first, THEN the verdict, so what gets passed forward
            # to the next step is a clean summary rather than a truncated
            # fragment of the runaway text.
            if stall_reason is not None:
                nudge = (
                    "[System: your previous response degenerated into repetitive/unproductive "
                    "text and was cut short. Stop that line of reasoning. Summarize your ACTUAL "
                    "findings so far as 2-4 short, unambiguous bullet points -- one concrete "
                    "observation each, no repeated phrasing -- then give your final verdict based "
                    "on those bullet points, in the required format: exactly 'PASS: ...' or "
                    "'CHALLENGE: ...', nothing else.]"
                )
            else:
                nudge = ("[System: stop now and give your verdict in the required format: exactly "
                          "'PASS: ...' or 'CHALLENGE: ...', nothing else.]")
            messages.append({"role": "user", "content": nudge})
            run_stats_update_ctx(coding_agent._ctx_chars(messages))
            run_stats_update_model(model)
            text, _, _ = await coding_agent._stream_llm(
                {"model": model, "temperature": 0.1, "max_tokens": max_tokens, "messages": messages})
            text = (text or "").strip()
    except Exception as e:
        # Regression, diagnosed live on a Pong run: this used to ALWAYS
        # fail open to PASS, even on the final step -- a transient infra
        # error (the external play-testing server returning a "Compute
        # error" 500) during the FINAL review silently rubber-stamped the
        # whole task as done, with zero actual verification ever having
        # run. A real bug (both spaceship paddles rendered on the same
        # side) slipped through exactly this gap: cli.agent._stream_llm
        # now retries a few times before giving up (see its own
        # regression comment), so reaching here at all means that already
        # failed. For a non-final step the old lenient PASS is still
        # right -- blocking a cheap intermediate asset-generation step on
        # a flaky review call isn't worth it. For the FINAL step, a
        # failed-to-even-run review is NOT evidence the task is done --
        # CHALLENGE instead, so this naturally re-enters the squad's
        # existing coder_attempts_this_plan -> redesign -> max_cycles
        # bounds (same safety net every other CHALLENGE already uses)
        # rather than silently approving.
        if is_final_step:
            return Verdict(
                "CHALLENGE",
                f"CHALLENGE: {CODENAME} could not actually run this review ({e}) -- this is NOT "
                f"confirmation the task is done, only that verification failed to run. If you "
                f"cannot find an actual bug in the evidence above, do not guess at unrelated "
                f"changes; this will be retried.",
                changed_files, test_output, play_report=play_report, play_required=play_required,
                play_verification_failed=play_verification_failed)
        return Verdict("PASS", f"({CODENAME} itself failed to run: {e} -- not held against the answer)",
                        changed_files, test_output, play_report=play_report, play_required=play_required,
                        play_verification_failed=play_verification_failed)

    # Regression: diagnosed live -- gemma-4-e4b sometimes wraps its verdict in
    # a JSON object instead of the required plain "PASS: .../CHALLENGE: ..."
    # text (e.g. '{ "verdict": "PASS: ...matching the expected visual output
    # shown in the provided screenshot." }'), even after the forced
    # plain-text follow-up above already failed once. _parse_pass_challenge's
    # lenient substring search (also applied earlier, inside the evidence
    # loop itself) recovers a real PASS/CHALLENGE instead of discarding it as
    # "inconclusive" and burning an extra coder cycle re-doing work that was
    # already correctly verified from a real screenshot.
    verdict_kind = _parse_pass_challenge(text)
    if verdict_kind is not None:
        foundational = verdict_kind == "CHALLENGE" and _is_foundational_violation(text)
        if verdict_kind == "CHALLENGE" and not foundational and decision_model and decision_base_url:
            # The marker-based heuristic above found nothing -- give
            # Intern-Decision (see this function's own docstring) an
            # independent second look before concluding this is an
            # ordinary issue. Best-effort: None (not configured, or the
            # call failed) leaves `foundational` exactly as already
            # determined above.
            kind = await decision.classify(
                f"{evidence}\n\nCHALLENGE just raised: {text}\n\n"
                f"{decision.FOUNDATIONAL_VIOLATION_CRITERIA}",
                ["ORDINARY ISSUE", "FOUNDATIONAL VIOLATION"],
                model=decision_model, base_url=decision_base_url,
            )
            if kind == "FOUNDATIONAL VIOLATION":
                console.print(f"  [dim]🧪 {decision.CODENAME} independently classified this "
                               f"CHALLENGE as a foundational violation.[/]")
                foundational = True
        return Verdict(verdict_kind, text, changed_files, test_output, play_report=play_report,
                        play_required=play_required, play_verification_failed=play_verification_failed,
                        foundational_violation=foundational)
    # Still unparseable after the forced follow-up -- an inconclusive
    # verdict is NOT evidence the task is actually done. Before defaulting
    # to CHALLENGE (unverified, the asymmetric-risk-safe side), give
    # Intern-Decision one fast, independent classification attempt on the
    # SAME evidence this function already gathered -- a real answer here
    # beats a blind conservative guess.
    if decision_model and decision_base_url:
        fallback = await decision.classify(
            evidence, ["PASS", "CHALLENGE"], model=decision_model, base_url=decision_base_url)
        if fallback is not None:
            console.print(f"  [dim]🧪 {CODENAME}'s own verdict was inconclusive -- "
                           f"{decision.CODENAME} classified the evidence as {fallback}.[/]")
            return Verdict(
                fallback,
                f"{fallback}: ({CODENAME}'s own response was inconclusive/truncated; "
                f"{decision.CODENAME} classified the evidence directly. Original response: {text[:200]!r})",
                changed_files, test_output, play_report=play_report, play_required=play_required,
                play_verification_failed=play_verification_failed)
    return Verdict("CHALLENGE",
                    f"({CODENAME}'s response was inconclusive/truncated -- treating as unverified "
                    f"rather than assuming it passed: {text[:300]!r})",
                    changed_files, test_output, play_report=play_report, play_required=play_required,
                    play_verification_failed=play_verification_failed)
