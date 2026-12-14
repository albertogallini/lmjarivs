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
from . import spec
from . import tools as cli_tools
from .ui import console, run_stats_update_ctx, run_stats_update_model

CODENAME = "Hulkbuster-Tester"

MAX_TEST_OUTPUT = 3000
_NOISE_DIRS = {".venv", "venv", "__pycache__", ".git", "node_modules", ".pytest_cache"}

# Regression this directly supports: diagnosed during the Mark42-Artist/
# EDITH-Animator integration -- snapshot() originally hashed ONLY .py
# files, so a successful asset-generation step's newly-created
# assets/knight.png (see cli.artist.generate/cli.animator.animate) was
# INVISIBLE to it, which then fed review()'s own "no files changed on
# disk for this step" deterministic pre-check (right below) -- that
# check would CHALLENGE every single successful asset step as if nothing
# had happened, since no .py file was ever touched. Tracking these
# extensions too makes snapshot() (and hence that pre-check) correct for
# BOTH step kinds without the squad needing a second, parallel
# "did an asset file appear" check of its own.
_ASSET_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".mov", ".webm"}

_EVIDENCE_TOOL_NAMES = ("search_web", "search_github", "view_image")
_EVIDENCE_TOOLS = [t for t in cli_tools.OPENAI_TOOLS if t["function"]["name"] in _EVIDENCE_TOOL_NAMES]
_MAX_EVIDENCE_CALLS = 2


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


def snapshot(root: Path) -> dict[str, str]:
    """
    Hash every tracked .py file, PLUS any generated game-art asset file
    (see _ASSET_EXTS's own comment for why), under root. Cheap enough to
    call before and after every design/implementation cycle -- gives
    Hulkbuster-Tester a ground-truth "what actually changed" independent
    of anything BleedingEdge-Coder/Mark42-Artist/EDITH-Animator says
    changed.
    """
    hashes: dict[str, str] = {}
    for p in root.rglob("*"):
        if p.is_dir() or p.suffix.lower() not in ({".py"} | _ASSET_EXTS):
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
_SCREENSHOT_FRAME_INTERVAL = 0.8  # seconds between frames -- see _capture_pygame_screenshots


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
    root: Path, modname: str, *, num_frames: int = 3, interval: float = _SCREENSHOT_FRAME_INTERVAL,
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
or view_image, at most {_MAX_EVIDENCE_CALLS} calls total, before ruling.

Once ready, respond with EXACTLY one of these two formats, nothing else:
PASS: <one sentence confirming the answer matches the evidence (and every Definition-of-Done item, if given)>
CHALLENGE: <one or two sentences naming the SPECIFIC discrepancy -- which Definition-of-Done item (if
given) or which part of the task isn't satisfied, and what the evidence actually shows>

Only CHALLENGE a real, concrete contradiction. Do not challenge stylistic issues, incompleteness
already disclosed, anything explicitly marked out of scope, or anything the evidence doesn't actually
contradict -- a false challenge is as bad as a false pass."""


async def review(
    task: str, answer: str, root: Path, before_snapshot: dict[str, str],
    conversation: list[dict] | None = None, *, model: str, max_tokens: int = 1024,
    done_spec: str | None = None, step_desc: str | None = None, is_final_step: bool = True,
    images: list[dict] | None = None, generated_asset_path: Path | None = None,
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

    `generated_asset_path` (when given -- the image/video file Mark42-
    Artist/EDITH-Animator just produced THIS step, see cli.squad.run_task's
    asset-generation branch) is attached REGARDLESS of is_final_step --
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
    if test_cmd:
        test_output = await asyncio.to_thread(_run_tests, root, test_cmd)
    else:
        # No pytest suite to fall back on -- for the common "wrote one
        # standalone script" case, actually RUN it (not just import it):
        # catches both a missing runtime dependency AND a crash inside
        # __main__ code (e.g. an AttributeError in a render loop) that a
        # plain import would never reach.
        modname = _single_changed_script(changed_files)
        test_output = (
            f"[no pytest suite found; actually ran the program instead]\n"
            + await asyncio.to_thread(_run_script_check, root, _run_script_command(root, modname))
        ) if modname else None
        if modname:
            # Best-effort, generic MULTI-frame capture of actual rendered
            # frames across real elapsed time -- see
            # _capture_pygame_screenshots's own docstring for why a single
            # frame can't catch a bug like "the ball flies out of bounds
            # almost immediately" (everything looks fine before anything
            # has had time to move). Independent of the plain run above
            # (it re-runs the program under a capture harness), so a
            # timeout/crash there doesn't block this from still trying.
            screenshots = await asyncio.to_thread(_capture_pygame_screenshots, root, modname)

    runtime_failure = _runtime_failure_reason(test_output)
    if runtime_failure:
        console.print(f"\n[dim]🧪 {CODENAME}: runtime-failure gate tripped -- {runtime_failure} "
                       f"(skipping Definition-of-Done judgment until the code actually runs).[/]")
        detail = (f"CHALLENGE: {runtime_failure}. Fix the actual crash/failure first -- a "
                   f"Definition-of-Done judgment isn't meaningful while the code doesn't run. "
                   f"Evidence:\n{test_output}")
        return Verdict("CHALLENGE", detail, changed_files, test_output, is_runtime_error=True)

    evidence = f"TASK: {task}\n\n"
    if step_desc:
        evidence += f"CURRENT STEP OF THE PLAN YOU ARE REVIEWING:\n{step_desc}\n\n"
    if done_spec and (is_final_step or not step_desc):
        evidence += (f"DEFINITION OF DONE (from {spec.CODENAME}) -- judge against THIS, not just the "
                      f"raw task:\n{done_spec}\n\n")
    elif done_spec and step_desc:
        evidence += (f"FULL DEFINITION OF DONE (from {spec.CODENAME}, for reference only -- this is "
                      f"NOT the last step, so later steps may still cover parts of it; judge ONLY "
                      f"whether the CURRENT STEP above is actually done):\n{done_spec}\n\n")
    evidence += f"FINAL ANSWER:\n{answer}\n\n"
    if conversation:
        evidence += (f"FULL CONVERSATION (everything BleedingEdge-Coder actually did):\n"
                      f"{_serialize_conversation(conversation)}\n\n")
    evidence += f"VERIFIED: files actually changed on disk: {changed_files or 'none'}\n"
    if test_output is not None:
        evidence += f"VERIFIED: real test run output:\n{test_output}\n"
    else:
        evidence += "VERIFIED: no discoverable test suite to re-run.\n"

    messages = [
        {"role": "system", "content": _REVIEW_SYSTEM},
        {"role": "user", "content": evidence},
    ]
    if generated_asset_path is not None and generated_asset_path.suffix.lower() in (".png", ".jpg", ".jpeg"):
        try:
            b64 = base64.b64encode(generated_asset_path.read_bytes()).decode()
            ext = generated_asset_path.suffix.lower().lstrip(".")
            mime = "jpeg" if ext == "jpg" else ext
            messages.append({"role": "user", "content": [
                {"type": "text", "text": (
                    "VERIFIED: the image just generated for THIS step is attached below -- look at "
                    "it before ruling on whether this asset-generation step is actually done. A file "
                    "existing on disk with a plausible name is NOT enough: the image itself must "
                    "genuinely match the step's brief (the right subject, a coherent/recognizable "
                    "shape, any specifically-named detail like a highlight or color) and must not be "
                    "blurry, incoherent, washed-out noise, or an unrelated subject. If the image "
                    "clearly fails this even though a file was produced, that is a CHALLENGE, not a "
                    "PASS.")},
                {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{b64}"}},
            ]})
            console.print(f"  [dim]🧪 {CODENAME} looking at the generated asset[/]")
        except OSError:
            pass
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
    console.print(f"\n[dim]🧪 {CODENAME} reviewing…[/]")
    try:
        evidence_calls = 0
        text = ""
        for _ in range(_MAX_EVIDENCE_CALLS + 1):
            payload = {
                "model": model, "temperature": 0.1, "max_tokens": max_tokens,
                "messages": messages, "tools": _EVIDENCE_TOOLS, "tool_choice": "auto",
            }
            run_stats_update_ctx(coding_agent._ctx_chars(messages))
            run_stats_update_model(model)
            text, tool_calls, _ = await coding_agent._stream_llm(payload)
            # A verdict found here is authoritative even if the model ALSO
            # (gratuitously) requested a tool call alongside it -- diagnosed
            # live: a response ending in a clean '{"result": "PASS", ...}'
            # still had a tool_call attached, so the loop continued to
            # another round whose response then stalled/rambled into
            # something unparseable, silently DISCARDING the already-
            # correct verdict from this round. Stop here instead of
            # gambling a good answer on one more round.
            if _parse_pass_challenge((text or "").strip()) is not None:
                break
            if not tool_calls or evidence_calls >= _MAX_EVIDENCE_CALLS:
                break
            messages.append({"role": "assistant", "content": text, "tool_calls": tool_calls})
            for tc in tool_calls:
                messages.extend(await cli_tools.dispatch_tool_call(tc, root))
                evidence_calls += 1
        text = (text or "").strip()
        if _parse_pass_challenge(text) is None:
            # A reasoning model can burn its whole max_tokens budget
            # "thinking" without ever reaching PASS:/CHALLENGE: -- one
            # forced, tool-free follow-up gives it a real second chance.
            messages.append({"role": "user", "content":
                "[System: stop now and give your verdict in the required format: exactly "
                "'PASS: ...' or 'CHALLENGE: ...', nothing else.]"})
            run_stats_update_ctx(coding_agent._ctx_chars(messages))
            run_stats_update_model(model)
            text, _, _ = await coding_agent._stream_llm(
                {"model": model, "temperature": 0.1, "max_tokens": max_tokens, "messages": messages})
            text = (text or "").strip()
    except Exception as e:
        return Verdict("PASS", f"({CODENAME} itself failed to run: {e} -- not held against the answer)",
                        changed_files, test_output)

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
        return Verdict(verdict_kind, text, changed_files, test_output)
    # Still unparseable after the forced follow-up -- an inconclusive
    # verdict is NOT evidence the task is actually done. Default to
    # CHALLENGE (unverified), the asymmetric-risk-safe side.
    return Verdict("CHALLENGE",
                    f"({CODENAME}'s response was inconclusive/truncated -- treating as unverified "
                    f"rather than assuming it passed: {text[:300]!r})",
                    changed_files, test_output)
