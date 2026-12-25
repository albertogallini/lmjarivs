#!/usr/bin/env python3
"""
Jarvis Code — CLI coding agent powered by LM Studio.
Rich rendering · streaming · prompt_toolkit input · clipboard (text + image) · Ctrl-C interrupt.

Every task runs through the Jarvis squad (see cli.squad): Mark1-Gatherer
(information gathering) → FRIDAY-Spec (Definition of Done) → Mark2-Architect
(solution design) → BleedingEdge-Coder (implementation) → Hulkbuster-Tester
(adversarial QA) → Rescue-User (final sign-off, you — or an AI stand-in
when headless).
"""
from __future__ import annotations
import argparse, asyncio, json, os, re, sys, textwrap, time
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.styles import Style
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import Completer, Completion, WordCompleter

from .ui import (console, print_banner, print_startup, print_help, print_labeled_markdown,
                 show_diff, run_stats_start, run_stats_stop, emergency_reset_live)
from .tools import preview_edit, is_viewable_media, grab_clipboard_image

# ── prompt_toolkit style & bindings ──────────────────────────────────────────

PT_STYLE = Style.from_dict({
    "prompt":          "ansicyan bold",
    "prompt.arrow":    "ansicyan",
    "bottom-toolbar":  "bg:#1a1a2e #888888",
})

SLASH_COMMANDS = [
    "/help", "/context", "/clear", "/reset",
    "/model", "/tokens", "/rounds", "/max-cycles", "/copy", "/auto", "/tester",
    "/exit", "/quit",
]

_SLASH_COMPLETER = WordCompleter(SLASH_COMMANDS, pattern=r"^/\S*", sentence=True)
_AT_PREFIX_RE    = re.compile(r'@([\w./\-]*)$')
_MENTION_RE      = re.compile(r'@([\w./\-]+)')


class JarvisCompleter(Completer):
    """Slash-command + @file mention completer."""

    def __init__(self, file_list: list[str]):
        self._files = file_list   # mutable reference — updated on /reset

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor

        # ── @file mention completion ──────────────────────────────────────
        m = _AT_PREFIX_RE.search(text)
        if m:
            prefix = m.group(1)
            lp = prefix.lower()
            ranked = sorted(
                (f for f in self._files if lp in f.lower()),
                key=lambda f: (not Path(f).name.lower().startswith(lp), len(f)),
            )
            for f in ranked[:30]:
                yield Completion(f, start_position=-len(prefix),
                                 display=f, display_meta=Path(f).suffix)
            return

        # ── slash command completion ──────────────────────────────────────
        stripped = text.lstrip()
        if stripped.startswith("/"):
            for cmd in SLASH_COMMANDS:
                if cmd.startswith(stripped):
                    yield Completion(cmd[len(stripped):], display=cmd)


def _make_bindings(root: Path) -> KeyBindings:
    kb = KeyBindings()

    @kb.add("escape", "enter")   # Alt+Enter → newline
    def _newline(event):
        event.current_buffer.insert_text("\n")

    @kb.add("c-v")   # Ctrl+V → attach a clipboard IMAGE as an @mention; no-op otherwise
    def _paste_image(event):
        rel = grab_clipboard_image(root)
        if rel:
            event.current_buffer.insert_text(f"@{rel} ")

    return kb


def _pct_html(pct: int) -> str:
    if pct >= 80:   return f"<ansired><b>{pct}%</b></ansired>"
    if pct >= 50:   return f"<ansiyellow><b>{pct}%</b></ansiyellow>"
    return f"<ansigreen><b>{pct}%</b></ansigreen>"


def _auto_html(auto_accept: bool) -> str:
    return ("<ansibrightgreen><b>⏵⏵ auto-accept</b></ansibrightgreen>" if auto_accept
            else "<i>/auto</i> to auto-accept edits")


def _toolbar(model: str, rounds: int, tokens: int,
             ctx_chars: int, ctx_budget: int, auto_accept: bool = False) -> HTML:
    ctx_tok    = ctx_chars // 4
    budget_tok = ctx_budget // 4
    pct        = int(ctx_tok / budget_tok * 100) if budget_tok else 0
    return HTML(
        f" model: <b>{model}</b>  │  rounds: <b>{rounds}</b>  "
        f"│  max_out: <b>{tokens}</b>  │  "
        f"ctx: <b>{ctx_tok:,}</b>/<b>{budget_tok:,}</b> tok  {_pct_html(pct)}  │  "
        f"{_auto_html(auto_accept)}  │  "
        f"<i>Alt+Enter</i> newline  │  <i>Ctrl+V</i> paste image  │  <i>Ctrl-C</i> interrupt  │  <i>/help</i> commands "
    )


# ── clipboard (text) ──────────────────────────────────────────────────────────

def _copy_to_clipboard(text: str) -> bool:
    try:
        import pyperclip
        pyperclip.copy(text)
        return True
    except Exception:
        pass
    try:                              # macOS fallback
        import subprocess
        p = subprocess.Popen(["pbcopy"], stdin=subprocess.PIPE)
        p.communicate(text.encode())
        return True
    except Exception:
        return False


# ── @mention file cache (keyed by absolute path + mtime) ─────────────────────

_file_cache: dict[tuple[str, float], str] = {}


def _cache_get(full: Path) -> str | None:
    try:
        return _file_cache.get((str(full), full.stat().st_mtime))
    except OSError:
        return None


def _cache_set(full: Path, block: str) -> None:
    try:
        _file_cache[(str(full), full.stat().st_mtime)] = block
    except OSError:
        pass


# ── interactive edit confirmation ─────────────────────────────────────────────

class EditGate:
    """
    Per-session confirmation gate for edit_file/write_file, AND for any
    git-mutating or destructive (rm/rmdir/mv) run_command — the only shapes
    cli.agent ever actually routes through confirm_edit, see
    cli.agent._is_git_mutating_command / _is_destructive_command. Shows a
    real diff (edit_file), a content preview (write_file on a new file), or
    the literal command (run_command) before anything happens. auto_accept
    starts False and flips permanently on for edit_file/write_file for the
    rest of the session either via /auto or by answering "a" at a prompt —
    but never bypasses a destructive/git-mutating run_command, which always
    gets its own explicit prompt (declined by default with no tty attached).
    """

    def __init__(self):
        self.auto_accept = False

    async def __call__(self, name: str, args: dict, root: Path) -> bool:
        if name == "run_command":
            # cli.agent only ever invokes confirm_edit for run_command when
            # the command is git-mutating or destructive (rm/rmdir/mv) — see
            # cli.agent._is_git_mutating_command / _is_destructive_command.
            # Regression this specifically closes: diagnosed live —
            # BleedingEdge-Coder ran `rm` on its own in-progress file after
            # an edit_file safety check blocked it. A bare `self.auto_accept`
            # bypass (as used below for ordinary edits) would still auto-
            # approve that under -y/"always this session", defeating the
            # point for the one case that's actually irreversible — so this
            # always prompts regardless of auto_accept. With no tty
            # (headless), the EOFError path declines by default, same as a
            # human saying no.
            return await self._confirm_command(args.get("command", ""))

        if self.auto_accept:
            return True

        path = args.get("path", "")
        prompt_text = f"Apply this change to {path}?"
        if name == "edit_file":
            preview = preview_edit(
                path, args.get("old_string", ""), args.get("new_string", ""),
                root, args.get("replace_all", False),
            )
            if isinstance(preview, str):
                return True
            old_content, new_content = preview
            console.print()
            show_diff(path, old_content, new_content)
        else:  # write_file
            content = args.get("content", "")
            lines = content.splitlines()
            console.print(f"\n[warn]New file:[/] {path}  [dim]({len(content):,} chars)[/]")
            preview_lines = lines[:20]
            if preview_lines:
                from rich.syntax import Syntax
                console.print(Syntax("\n".join(preview_lines), "python",
                                      theme="monokai", line_numbers=False))
            if len(lines) > 20:
                console.print(f"  [dim]… ({len(lines) - 20} more lines)[/]")

        return await self._prompt(prompt_text)

    async def _confirm_command(self, command: str) -> bool:
        console.print(f"\n[warn]Command:[/] {command}")
        return await self._prompt(f"Run this command: {command}?")

    async def _prompt(self, prompt_text: str) -> bool:
        console.print()
        pt_session: PromptSession = PromptSession()
        try:
            answer = (await pt_session.prompt_async(
                f"  {prompt_text} y = yes / n = no / a = always this session (default: y) › "
            )).strip().lower()
        except EOFError:
            console.print(
                "  [yellow]no interactive input available (non-tty stdin) — "
                "declining; re-run with -y to auto-accept edits in headless mode[/]"
            )
            return False
        if answer in ("a", "always"):
            self.auto_accept = True
            console.print("  [green]auto-accept enabled for the rest of this session[/]")
            return True
        declined = answer in ("n", "no")
        if declined:
            console.print("  [yellow]declined — telling the model[/]")
        return not declined


# ── pre-flight capability check ───────────────────────────────────────────────

def _warn_if_risky(task: str, root: Path, file_list: list[str], model: str) -> None:
    """
    Advisory-only pre-flight check (see cli.agent.assess_task_risk): resolves
    the @mentioned target file (if any) to gather objective facts — line
    count, how many of its functions are named in the task — then prints a
    warning if the task looks high-risk for the currently loaded model.
    Never blocks; just sets expectations before a long run.
    """
    from . import agent as coding_agent

    target_lines = None
    mentioned_fn_count = 0

    for mention in _MENTION_RE.findall(task):
        candidates = [f for f in file_list if f == mention]
        if not candidates:
            candidates = [f for f in file_list if f.endswith("/" + mention)]
        if not candidates:
            candidates = [f for f in file_list if mention.lower() in f.lower()]
        if not candidates:
            continue
        try:
            content = (root / candidates[0]).read_text(errors="replace")
        except OSError:
            continue
        target_lines = content.count("\n") + 1
        def_names = re.findall(r"^def (\w+)", content, re.M)
        mentioned_fn_count = sum(1 for name in def_names if re.search(rf"\b{re.escape(name)}\b", task))
        break   # typical usage names one target file per task

    warning = coding_agent.assess_task_risk(task, model, target_lines, mentioned_fn_count)
    if warning:
        console.print(f"[warn]⚠ {warning}[/]\n")


# ── @mention expansion (text files + images) ──────────────────────────────────

async def _expand_at_mentions(
    text: str,
    root: Path,
    file_list: list[str],
    context_budget: int,
    model: str,
    max_tokens: int,
) -> tuple[str, list[dict]]:
    """
    Find @file references in *text*, read them, optionally compress with
    LLM, and return (message with text file blocks prepended, image content
    blocks for any @mentioned image/gif/video — see is_viewable_media).
    Text blocks are cached by (path, mtime) so repeated @mentions of the
    same unchanged file skip the LLM call; images are re-encoded each time
    (cheap, and a pasted image's mtime is already unique per paste).
    """
    from rich.markup import escape

    from . import agent as coding_agent
    from . import tools as cli_tools

    mentions = _MENTION_RE.findall(text)
    if not mentions:
        return text, []

    seen: set[str] = set()
    blocks: list[str] = []
    images: list[dict] = []
    threshold = context_budget // 2

    for mention in mentions:
        if mention in seen:
            continue
        seen.add(mention)

        # resolve: exact → suffix → substring
        candidates = [f for f in file_list if f == mention]
        if not candidates:
            candidates = [f for f in file_list if f.endswith("/" + mention)]
        if not candidates:
            candidates = [f for f in file_list if mention.lower() in f.lower()]
        if not candidates:
            # Not in the indexed file list — still try it verbatim (covers
            # a just-pasted clipboard image, which list_all_files() never
            # indexed since it was written after the codebase scan).
            if (root / mention).is_file():
                candidates = [mention]
            else:
                console.print(f"  [yellow]@{escape(mention)}: no matching file found[/]")
                continue

        filepath = candidates[0]
        full = root / filepath

        if is_viewable_media(full):
            result = cli_tools.view_image(filepath, root)
            if result.startswith(cli_tools.VIEW_IMAGE_MARKER):
                mime, _, b64 = result[len(cli_tools.VIEW_IMAGE_MARKER):].partition("|")
                images.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                console.print(f"  [dim]@{escape(filepath)}  (image attached)[/]")
            else:
                # Regression this fixes: view_image()'s own error strings are
                # bracketed ("[error: ...]"), e.g. a path outside the project
                # root -- fed straight into an f-string inside Rich markup,
                # Rich parsed "[error: ...]" as an (invalid) style tag and
                # silently dropped it, printing "@path: " with NOTHING after
                # it. Diagnosed live: an @mentioned image outside the project
                # root silently failed to attach with no visible reason why.
                console.print(f"  [yellow]@{escape(filepath)}: {escape(result)}[/]")
            continue

        # cache hit — no disk read or LLM call needed
        cached = _cache_get(full)
        if cached:
            console.print(f"  [dim]@{filepath}  (cached)[/]")
            blocks.append(cached)
            continue

        try:
            content = full.read_text(errors="replace")
        except OSError as e:
            console.print(f"  [yellow]@{escape(filepath)}: {escape(str(e))}[/]")
            continue

        # For Python files with multiple functions, inject a compact function map
        # instead of the full content. This keeps context tiny and forces the
        # model to read one function at a time with sed.
        if full.suffix == ".py":
            lines = content.splitlines()
            def_lines = [(i + 1, l.rstrip()) for i, l in enumerate(lines)
                         if l.startswith("def ") or l.startswith("class ")]
            if len(def_lines) >= 3:
                entries = []
                for idx, (lineno, decl) in enumerate(def_lines):
                    end = def_lines[idx + 1][0] - 1 if idx + 1 < len(def_lines) else len(lines)
                    entries.append(f"  {lineno:4d}-{end:<4d}  {decl}")
                map_text = "\n".join(entries)
                block = (
                    f"[File: {filepath} — {len(lines)} lines, function map]\n"
                    f"Read ONE function at a time: sed -n 'START,ENDp' {filepath}\n"
                    f"NEVER read more than one function per tool call.\n\n"
                    f"{map_text}"
                )
                console.print(f"  [dim]@{filepath}  {len(lines)} lines — function map injected ({len(def_lines)} defs)[/]")
                _cache_set(full, block)
                blocks.append(block)
                continue

        if len(content) > threshold:
            console.print(
                f"  [dim]@{filepath}  {len(content):,} chars — "
                f"exceeds 50 % of context budget, compressing…[/]"
            )
            summary = await coding_agent.compress_file(
                filepath, content, model, max_tokens
            )
            block = f"[File: {filepath} — compressed summary]\n{summary}"
        else:
            console.print(f"  [dim]@{filepath}  {len(content):,} chars — injected[/]")
            block = f"[File: {filepath}]\n```\n{content}\n```"

        _cache_set(full, block)
        blocks.append(block)

    if not blocks:
        return text, images
    return "\n\n".join(blocks) + "\n\n" + text, images


# ── per-role model configuration ───────────────────────────────────────────────

def _load_role_models(args: argparse.Namespace) -> dict:
    """
    Build config["role_models"] (see cli.squad.ROLE_NAMES / _role_model)
    from --model-config (a JSON file: {"<role>": {"model": "...",
    "context": N}, ...}, one entry per cli.squad.ROLE_NAMES role that
    needs a DIFFERENT model than --model) and the --coder-model /
    --coder-model-context shortcut, which -- when given -- overrides just
    the "coder" entry (the single most common override: a separate,
    often smaller/weaker model just for BleedingEdge-Coder, while every
    other role keeps the squad's default vision-capable --model). The
    shortcut wins over the file for "coder" specifically, so --coder-model
    always does what it says regardless of what --model-config also names
    for that role. Returns {} (the no-overrides default) when neither is
    given -- cli.squad's per-role swap helpers are then a complete no-op.
    """
    from . import squad

    role_models: dict = {}
    if args.model_config:
        path = Path(args.model_config)
        try:
            raw = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            console.print(f"[bold red]Error:[/] could not read --model-config {path}: {e}")
            raise SystemExit(1)
        if not isinstance(raw, dict):
            console.print(f"[bold red]Error:[/] --model-config {path} must be a JSON object "
                           f"mapping role name -> {{\"model\": ..., \"context\": ...}} "
                           f"(roles: {', '.join(squad.ROLE_NAMES)})")
            raise SystemExit(1)
        for role, entry in raw.items():
            if role not in squad.ROLE_NAMES:
                console.print(f"[yellow]⚠ --model-config: unknown role {role!r} (expected one of "
                               f"{', '.join(squad.ROLE_NAMES)}) — ignored[/]")
                continue
            if not isinstance(entry, dict) or not entry.get("model"):
                console.print(f"[yellow]⚠ --model-config: role {role!r} needs a "
                               f"{{\"model\": \"...\"}} object — ignored[/]")
                continue
            role_models[role] = {"model": entry["model"], "context": entry.get("context"),
                                  "base_url": entry.get("base_url"),
                                  "start_command": entry.get("start_command"),
                                  "download_url": entry.get("download_url"),
                                  "health_check_url": entry.get("health_check_url"),
                                  "generation_params": entry.get("generation_params"),
                                  "native_alpha": entry.get("native_alpha"),
                                  "interactive_play": entry.get("interactive_play")}

    if args.coder_model:
        role_models["coder"] = {"model": args.coder_model, "context": args.coder_model_context}

    if getattr(args, "coder_base_url", None):
        # A separate, externally-managed inference server just for
        # BleedingEdge-Coder (see agent.set_endpoint_override) -- give it
        # SOME model name even if --coder-model wasn't also passed, so
        # _coder_overridden's "different from config['model']" check and
        # the step-budget/no-full-plan-dump accommodations it gates still
        # apply (a model capable enough to need this setup is still a
        # different model than the squad's default, worth the same
        # small-model-friendly treatment).
        entry = role_models.get("coder", {})
        entry["base_url"] = args.coder_base_url
        entry.setdefault("model", args.coder_model or "coder-external")
        role_models["coder"] = entry

    return role_models


# ── voice assistant mode ───────────────────────────────────────────────────────
#
# Per the user's explicit request: the normal typed REPL prompt stays
# exactly as it always was -- you can still just type a task. Voice is an
# ADDITIONAL capability layered on top, gated entirely by the orb's own
# toggle switch (see cli.voice_orb_window._draw_toggle_switch): clicking
# it ON starts recording a spoken query, clicking it OFF processes it.
# This runs as a background asyncio task alongside the REPL's own prompt
# loop, not instead of it -- `voice_lock` (an asyncio.Lock shared with
# the REPL's own _run_task/_run_with_squad call sites) keeps a voice-
# triggered run and a typed one from ever executing truly concurrently,
# since both ultimately share the same squad/editor state. A voice turn's
# own output goes to a small log file instead of the shared Rich console
# (cli.voice_shell_window tails and displays it in its own collapsible
# panel) specifically so it doesn't interleave with whatever the user is
# busy typing in the actual terminal.

def _start_voice_windows(voice_log_path: Path):
    """Launch the orb + micro-shell windows as separate processes (see
    their own module docstrings for why -- pygame/SDL wants the main
    thread, and this process's main thread is busy with the REPL).
    Returns (orb_proc, shell_proc, state_path, orb_control_path,
    shell_control_path)."""
    import subprocess

    # Both child processes import pygame, which prints its own "Hello
    # from the pygame community" banner at IMPORT time -- diagnosed live,
    # twice: first the two subprocesses leaked it (fixed by redirecting
    # their stdout/stderr below), then ONE MORE copy kept appearing
    # because `from . import voice_orb_window` a few lines down runs
    # THAT module's own top-level `import pygame` right here, in THIS
    # process -- no subprocess redirection can catch something printed
    # in-process. Setting the env var before that import (not just in
    # the subprocesses' own env dict) silences it at the true source
    # regardless of which process ends up importing pygame first.
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    from . import voice_orb_window as orb_mod

    env = {**os.environ, "PYGAME_HIDE_SUPPORT_PROMPT": "1"}

    state_path = voice_log_path.with_suffix(".orbstate.json")
    state_path.write_text(json.dumps({"mode": "idle", "amplitude": 0.0, "quit": False}))
    orb_control_path = Path(str(state_path) + ".control")

    # DIAGNOSTIC: redirected to real log files instead of DEVNULL for now
    # (still suppresses the pygame banner via the env var above) so a
    # silent crash in either window process can actually be seen --
    # DEVNULL was swallowing real tracebacks along with the banner noise.
    orb_err_log = open(voice_log_path.with_suffix(".orb_stderr.log"), "w")
    shell_err_log = open(voice_log_path.with_suffix(".shell_stderr.log"), "w")

    orb_script = Path(__file__).resolve().parent / "voice_orb_window.py"
    orb_proc = subprocess.Popen(
        [sys.executable, str(orb_script), str(state_path)],
        env=env, stdout=orb_err_log, stderr=subprocess.STDOUT,
    )

    shell_control_path = Path(str(voice_log_path) + ".control")
    shell_control_path.write_text(json.dumps({"quit": False}))
    voice_log_path.write_text("")
    shell_script = Path(__file__).resolve().parent / "voice_shell_window.py"
    shell_proc = subprocess.Popen(
        [sys.executable, str(shell_script), str(voice_log_path),
         str(orb_mod.WIN_W), str(orb_mod.WIN_H), str(orb_mod.MARGIN)],
        env=env, stdout=shell_err_log, stderr=subprocess.STDOUT,
    )
    return orb_proc, shell_proc, state_path, orb_control_path, shell_control_path


async def _voice_background_task(config: dict, run_coding_task, root: Path,
                                  assistant_history: list[dict]) -> None:
    import tempfile as _tempfile

    from . import assistant, voice_io

    voice_log_path = Path(_tempfile.gettempdir()) / f"jarvis_voice_log_{os.getpid()}.txt"
    orb_proc, shell_proc, state_path, orb_control_path, shell_control_path = \
        _start_voice_windows(voice_log_path)

    def log(line: str) -> None:
        with open(voice_log_path, "a") as f:
            f.write(line + "\n")

    def set_state(mode: str, amplitude: float = 0.0) -> None:
        state_path.write_text(json.dumps({"mode": mode, "amplitude": amplitude, "quit": False}))

    async def _wait_for_toggle(want_listening: bool, poll_interval: float = 0.08) -> None:
        while True:
            try:
                clicked = bool(json.loads(orb_control_path.read_text()).get("listening"))
            except Exception:
                clicked = False  # orb hasn't created the file yet, or a read raced a write -- keep waiting
            if clicked == want_listening:
                return
            await asyncio.sleep(poll_interval)

    log("Jarvis voice assistant ready -- click the toggle to talk.")
    try:
        while True:
            await _wait_for_toggle(True)

            # Regression this directly fixes: diagnosed live -- any
            # failure in this per-turn body (a too-short/empty recording,
            # a transcription error, a TTS/playback glitch) used to
            # propagate all the way out and crash the WHOLE assistant
            # process, ending the session over one bad turn. Catch
            # broadly here and just report + reset to idle instead.
            try:
                set_state("listening")
                # Played BEFORE the mic actually starts (not overlapping
                # it) so the chime itself is never picked up as speech --
                # a clear, pleasant cue for exactly when the user can
                # start talking, instead of them having to guess.
                await asyncio.to_thread(voice_io.play_wav_bytes, voice_io.synthesize_listen_chime())
                recorder = voice_io.MicRecorder()
                recorder.start()
                log("listening… (auto-stops once you finish talking)")

                def _on_listen_amplitude(a: float, _set=set_state) -> None:
                    _set("listening", a)

                # Per the user's explicit request: a real speaking-agent
                # flow -- one click starts it, then it auto-detects when
                # you've finished (silence after real speech) rather than
                # requiring a second click to mark the end of the
                # utterance. Off-thread since this blocks on reading the
                # mic in real time for the whole utterance.
                wav_path = await asyncio.to_thread(
                    recorder.record_until_silence, _on_listen_amplitude)
                # The orb's own toggle knob only flips on a CLICK it sees
                # itself -- since recording just auto-stopped without one,
                # tell it directly so the switch doesn't keep showing "on"
                # while we've already moved on to thinking/speaking.
                orb_control_path.write_text(json.dumps({"listening": False}))

                set_state("thinking")
                log("transcribing…")
                text = await asyncio.to_thread(voice_io.transcribe, wav_path)
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass

                if not text.strip():
                    log("didn't catch anything -- try again")
                    set_state("idle")
                    continue

                log(f"you said: {text}")
                # No lock here -- run_coding_task (== _run_with_squad) already
                # acquires voice_lock itself on the rare path where this
                # actually delegates to the squad; acquiring it again here
                # too would deadlock (asyncio.Lock isn't reentrant) the
                # instant a voice query is actually a build/fix request.
                reply = await assistant.handle(
                    text, config["model"], config["max_tokens"], run_coding_task, root, log=log,
                    history=assistant_history)
                log(f"Jarvis: {reply}")

                set_state("speaking", 0.0)
                wav = await asyncio.to_thread(
                    voice_io.synthesize_speech, reply, voice_io.detect_voice_id(reply))

                def _on_amplitude(a: float, _set=set_state) -> None:
                    _set("speaking", a)

                await asyncio.to_thread(voice_io.play_wav_bytes, wav, _on_amplitude)
                set_state("idle")
            except Exception as e:
                log(f"⚠ {type(e).__name__}: {e} -- try again")
                set_state("idle")
    except asyncio.CancelledError:
        pass
    finally:
        state_path.write_text(json.dumps({"mode": "idle", "amplitude": 0.0, "quit": True}))
        shell_control_path.write_text(json.dumps({"quit": True}))
        for proc in (orb_proc, shell_proc):
            try:
                proc.wait(timeout=2)
            except Exception:
                proc.terminate()
        for p in (state_path, orb_control_path, shell_control_path, voice_log_path):
            try:
                p.unlink()
            except OSError:
                pass


# ── REPL ──────────────────────────────────────────────────────────────────────

async def repl(args: argparse.Namespace, task_override: str | None):
    from .codebase import scan, detect_language, list_all_files
    from . import squad
    from . import assistant

    root = Path(args.root).resolve()
    if not root.is_dir():
        console.print(f"[bold red]Error:[/] {root} is not a directory")
        raise SystemExit(1)

    os.chdir(root)
    print_banner()

    # --context is a TOKEN count — convert ONCE, here, to the character
    # budget every internal consumer actually operates on (~4 chars/token).
    context_budget_chars = args.context * 4

    with console.status("[dim]Scanning codebase…[/]", spinner="dots"):
        codebase_ctx, _ = scan(root, max_context_chars=context_budget_chars)
        language = detect_language(root)
        file_list = list_all_files(root)

    print_startup(root, language, len(codebase_ctx), context_budget_chars,
                  args.model, args.max_tokens, args.rounds)

    # role_models (see cli.squad.ROLE_NAMES/_role_model) is the general
    # per-role model configuration -- --model-config (a JSON file) and/or
    # the --coder-model/--coder-model-context shortcut. {} (the default)
    # means every role shares --model and cli.squad's per-role swap
    # helpers are a complete no-op.
    role_models = _load_role_models(args)

    # Regression this directly fixes: diagnosed live -- --model <X> silently
    # did nothing whenever LM Studio already had a DIFFERENT model loaded
    # and happily serving requests (e.g. a prior session's qwen3.5-9b still
    # resident). LM Studio's OpenAI-compatible endpoint does not reject a
    # request whose "model" field doesn't match what's actually loaded; it
    # just serves it with whatever IS loaded. agent._ensure_model_loaded
    # already existed to prevent exactly this (and to avoid the pile-up a
    # bare JIT-load would cause, see its own docstring) but was never
    # actually called anywhere -- resolve and load whichever model the
    # FIRST role used (Mark1-Gatherer) actually needs, so a --model-config
    # that gives gatherer its own model doesn't briefly load --model first
    # just to immediately swap it away.
    from . import agent as coding_agent
    initial_model, initial_context = squad._role_model(
        {"model": args.model, "role_models": role_models}, "gatherer")
    if initial_context is None and initial_model == args.model and args.model_context is not None:
        # --model-context is a convenience override of --model's OWN
        # context specifically (see its own help text) -- only applies
        # when gatherer is actually using --model (no role_models entry
        # of its own already decided this).
        initial_context = args.model_context
    if initial_context is not None:
        # Explicit context requested -- normally this would force a fresh
        # reload rather than _ensure_model_loaded's "already loaded, do
        # nothing" path, since that path has no way to tell the already-
        # resident instance was loaded with a DIFFERENT (e.g. the default,
        # much larger) context window than what was just asked for here.
        # BUT check first whether it's already loaded with EXACTLY this
        # context -- regression this fixes: diagnosed live running two
        # jarvis-code processes concurrently (two different project
        # folders, same context override) -- both force-reloaded
        # unconditionally, raced, and ended up with TWO separate instances
        # of the same model loaded at once (`lms ps` showed "qwen/qwen3.5-
        # 9b" AND "qwen/qwen3.5-9b:2"), doubling memory use for nothing.
        # Skipping the reload when it's already correct makes concurrent
        # same-model/same-context sessions race-free.
        coding_agent.set_context_window_floor(initial_context)
        if await coding_agent._loaded_model_context(initial_model) == initial_context:
            model_ready = True
        else:
            with console.status(f"[dim]Loading {initial_model} with a {initial_context}-token "
                                 f"context window…[/]", spinner="dots"):
                model_ready = await coding_agent._reload_model(
                    initial_model, reason="applying its configured context window")
    else:
        with console.status(f"[dim]Ensuring {initial_model} is loaded in LM Studio…[/]", spinner="dots"):
            model_ready = await coding_agent._ensure_model_loaded(initial_model)
    if not model_ready:
        console.print(f"[bold red]⚠ Could not load {initial_model} in LM Studio[/] -- "
                       f"check it's downloaded (`lms ls`) and LM Studio's server is running.")
        raise SystemExit(1)

    config = dict(
        model=args.model, max_tokens=args.max_tokens,
        max_rounds=args.rounds, context_budget=context_budget_chars,
        max_cycles=args.max_cycles, vlm_model=args.vlm_model,
        role_models=role_models,
    )
    conversation: list[dict] = []
    # Separate from `conversation` above (which is cli.squad's own internal
    # cross-step coder state, cleared on every redesign) -- this is the
    # lightweight assistant's own running chat memory, shared by BOTH the
    # typed REPL and voice paths below, so a follow-up like "yes" answering
    # a question Jarvis itself just asked still has that question in context.
    assistant_history: list[dict] = []
    last_response: str = ""
    edit_gate = EditGate()
    if args.yes:
        edit_gate.auto_accept = True
    tester_enabled = not args.no_tester
    # Rescue-User (role 5) is the real person at this terminal when one is
    # actually attached; --headless forces the AI stand-in even with a tty
    # (useful for scripted/CI runs where no one should be prompted).
    interactive = sys.stdin.isatty() and not args.headless

    # Shared double-Ctrl-C-to-quit tracking — a single Ctrl-C interrupts
    # whatever's running and returns to the prompt; a SECOND one within
    # _INTERRUPT_QUIT_WINDOW seconds quits the whole session.
    _INTERRUPT_QUIT_WINDOW = 2.0
    _interrupt_count = 0
    _interrupt_last = 0.0

    def _register_interrupt() -> bool:
        nonlocal _interrupt_count, _interrupt_last
        now = time.monotonic()
        if now - _interrupt_last > _INTERRUPT_QUIT_WINDOW:
            _interrupt_count = 0
        _interrupt_last = now
        _interrupt_count += 1
        return _interrupt_count >= 2

    # Shared between the normal typed REPL and the voice background task
    # (when --voice is given) -- both ultimately drive the same squad/
    # editor state via _run_with_squad, so this keeps a voice-triggered
    # run and a typed one from ever executing truly concurrently. Typing
    # still works instantly either way; a typed task just waits for a
    # voice turn in progress to finish first, same as it would if you'd
    # typed two tasks back to back.
    voice_lock = asyncio.Lock()

    async def _run_with_squad(text_expanded: str, images: list[dict] | None = None) -> str:
        async with voice_lock:
            return await squad.run_task(
                text_expanded, codebase_ctx, root, language, conversation,
                edit_gate, config, images=images or None, interactive=interactive,
                tester_enabled=tester_enabled,
            )

    # ── voice assistant mode ─────────────────────────────────────────────────
    # Per the user's explicit request: this does NOT replace the normal
    # typed prompt below -- it's a background task running alongside it,
    # gated entirely by the orb's own toggle switch. asyncio.run() (see
    # main()) automatically cancels any still-running task like this one
    # when repl() itself returns/raises, which runs its finally block
    # (closing the orb/shell windows) -- no manual cleanup wiring needed
    # here regardless of which of the branches below this function exits
    # through.
    if args.voice:
        asyncio.create_task(_voice_background_task(config, _run_with_squad, root, assistant_history))

    # ── one-shot mode ─────────────────────────────────────────────────────────
    if task_override:
        try:
            _warn_if_risky(task_override, root, file_list, config["model"])
            task_expanded, images = await _expand_at_mentions(
                task_override, root, file_list,
                context_budget_chars, config["model"], config["max_tokens"],
            )
            last_response = await _run_with_squad(task_expanded, images)
        except KeyboardInterrupt:
            console.print("\n[bold yellow]⚡ interrupted[/]")
        except Exception as e:
            console.print(f"\n[bold red]⚠ agent error:[/] {type(e).__name__}: {e}")
        finally:
            emergency_reset_live()
        return

    # ── interactive REPL ──────────────────────────────────────────────────────
    completer = JarvisCompleter(file_list)
    history_path = Path.home() / ".jarvis_code_history"
    session: PromptSession = PromptSession(
        history=FileHistory(str(history_path)),
        auto_suggest=AutoSuggestFromHistory(),
        key_bindings=_make_bindings(root),
        completer=completer,
        complete_while_typing=True,
        style=PT_STYLE,
        bottom_toolbar=lambda: _toolbar(
            config["model"], config["max_rounds"], config["max_tokens"],
            sum(len(str(m.get("content") or "")) for m in conversation),
            context_budget_chars, edit_gate.auto_accept,
        ),
        mouse_support=False,
    )

    async def _run_task(text: str):
        nonlocal last_response

        # Regression: this try block used to start AFTER _warn_if_risky and
        # _expand_at_mentions -- but _expand_at_mentions can itself make an
        # LLM call (summarizing a large @mentioned file), so a Ctrl-C landing
        # in either of those two calls was completely uncaught, propagated
        # all the way out of the REPL loop (nothing wraps the `await
        # _run_task(text)` call site either), and hit main()'s outer
        # `except KeyboardInterrupt: pass` -- silently exiting the whole
        # process on what looked like an ordinary first Ctrl-C, instead of
        # interrupting just this task the way the code below already does
        # for the squad call itself. Widening the try to cover the whole
        # function closes that gap.
        try:
            _warn_if_risky(text, root, file_list, config["model"])

            text, images = await _expand_at_mentions(
                text, root, file_list,
                context_budget_chars, config["model"], config["max_tokens"],
            )

            def _ctx() -> int:
                return sum(len(str(m.get("content") or "")) for m in conversation)

            run_stats_start(
                model=config["model"],
                rounds=config["max_rounds"],
                tokens=config["max_tokens"],
                ctx_chars=_ctx(),
                ctx_budget=context_budget_chars,
            )

            # Per the user's explicit request: route the interactive
            # prompt through the SAME lightweight assistant voice mode
            # uses, rather than always going straight to the full squad
            # pipeline -- diagnosed live, a plain informational question
            # ("can you check my email now?") typed at the prompt burned
            # 75% of the context budget and 50+ seconds on Gatherer/
            # Architect overhead that a simple lookup never needed.
            # delegate_to_coding_squad still reaches the real squad (via
            # _run_with_squad, unchanged) for an actual build/fix request
            # -- this only skips the heavyweight path for everything else.
            # (One-shot mode -- `jarvis-code "task"` -- deliberately keeps
            # going straight to the squad: it's been used all session for
            # driving builds directly, and changing that could surprise
            # existing scripted/CI usage.)
            #
            # Regression this directly fixes: diagnosed live -- after a
            # squad task finished and Rescue-User's own nested
            # PromptSession.prompt_async() "Happy with this solution?"
            # prompt was answered, the main REPL's next prompt rendered
            # broken/invisible. pt_patch_stdout(raw=True) used to exist
            # here to coordinate with a separate persistent bottom-toolbar
            # Application that ran CONCURRENTLY with the agent (see the
            # removed status_app/_refresh_toolbar in this file's initial
            # version) -- that concurrent Application no longer exists (the
            # toolbar is now just this same session's own bottom_toolbar=,
            # only live while THIS prompt itself is on screen), so patching
            # stdout here no longer protects anything real; it only forces
            # the WHOLE squad run -- including Rescue-User's own nested,
            # terminal-owning Application deep inside it -- through an
            # extra redirect layer with nothing left to coordinate with.
            last_response = await assistant.handle(
                text, config["model"], config["max_tokens"], _run_with_squad, root,
                history=assistant_history, images=images)
            print_labeled_markdown(f"\n[bold green]{assistant.CODENAME}:[/]", last_response)
            # Cheap (a capped directory walk, no LLM call) -- refresh after
            # EVERY turn, not just on /reset, so a squad delegation that
            # just generated a new assets/*.png (see cli.squad's
            # Mark42-Artist branch) is immediately @-mentionable without
            # the user needing to know to /reset first. A turn that
            # didn't touch the filesystem at all just re-finds the same
            # list, so this is a no-op in the common case.
            file_list[:] = list_all_files(root)
            completer._files = file_list
        except KeyboardInterrupt:
            if _register_interrupt():
                console.print("\n[dim]bye.[/]")
                raise SystemExit(0)
            console.print("\n[bold yellow]⚡ interrupted[/] [dim](Ctrl-C again to quit)[/]\n")
        except Exception as e:
            console.print(f"\n[bold red]⚠ agent error:[/] {type(e).__name__}: {e}\n")
        finally:
            run_stats_stop()
            emergency_reset_live()

    while True:
        try:
            prompt_tokens = [("class:prompt", "🤖 ❯ ")]
            raw = await session.prompt_async(prompt_tokens)
        except KeyboardInterrupt:
            if _register_interrupt():
                console.print("[dim]bye.[/]")
                break
            console.print("[dim](Ctrl-C again to quit)[/]")
            continue
        except EOFError:
            console.print("[dim]bye.[/]")
            break

        text = raw.strip()
        if not text:
            continue

        # ── shell passthrough ─────────────────────────────────────────────
        if text.startswith("!"):
            from .tools import run_command
            cmd = text[1:].strip()
            console.print(f"[dim]$ {cmd}[/]")
            # run_command blocks synchronously for up to 60s and sat outside
            # any KeyboardInterrupt handling -- same uncaught-Ctrl-C gap as
            # _run_task used to have, just for a shell command instead of an
            # agent task.
            try:
                console.print(run_command(cmd, root, timeout=60))
            except KeyboardInterrupt:
                if _register_interrupt():
                    console.print("\n[dim]bye.[/]")
                    break
                console.print("\n[bold yellow]⚡ interrupted[/] [dim](Ctrl-C again to quit)[/]\n")
            continue

        # ── slash commands ────────────────────────────────────────────────
        low = text.lower().split()

        if low[0] in ("/exit", "/quit"):
            console.print("[dim]bye.[/]")
            break

        if low[0] == "/help":
            print_help()
            continue

        if low[0] == "/clear":
            conversation.clear()
            assistant_history.clear()
            last_response = ""
            console.print("[green]  conversation cleared[/]")
            continue

        if low[0] == "/reset":
            with console.status("[dim]re-scanning…[/]", spinner="dots"):
                codebase_ctx, _ = scan(root, max_context_chars=context_budget_chars)
                language = detect_language(root)
                file_list[:] = list_all_files(root)
                completer._files = file_list
            conversation.clear()
            assistant_history.clear()
            last_response = ""
            console.print(
                f"[green]  re-scanned  ({len(codebase_ctx):,} chars, "
                f"{language}, {len(file_list)} files indexed)[/]"
            )
            continue

        if low[0] == "/context":
            total = sum(len(str(m)) for m in conversation)
            console.print(f"  codebase context  {len(codebase_ctx):,} chars")
            console.print(f"  conversation      {total:,} chars  ({len(conversation)} messages)")
            console.print(f"  budget            {args.context:,} tok  "
                          f"({context_budget_chars:,} chars)")
            continue

        if low[0] == "/copy":
            if last_response:
                ok = _copy_to_clipboard(last_response)
                console.print("[green]  copied to clipboard[/]" if ok
                              else "[yellow]  clipboard not available[/]")
            else:
                console.print("[dim]  nothing to copy yet[/]")
            continue

        if low[0] == "/model" and len(low) > 1:
            config["model"] = low[1]
            console.print(f"[green]  model → {config['model']}[/]")
            continue

        if low[0] == "/tokens" and len(low) > 1:
            try:
                config["max_tokens"] = int(low[1])
                console.print(f"[green]  max_tokens → {config['max_tokens']}[/]")
            except ValueError:
                console.print("[yellow]  usage: /tokens N[/]")
            continue

        if low[0] == "/rounds" and len(low) > 1:
            try:
                config["max_rounds"] = int(low[1])
                console.print(f"[green]  max_rounds → {config['max_rounds']}[/]")
            except ValueError:
                console.print("[yellow]  usage: /rounds N[/]")
            continue

        if low[0] == "/max-cycles" and len(low) > 1:
            try:
                config["max_cycles"] = int(low[1])
                console.print(f"[green]  max_cycles → {config['max_cycles']}[/]")
            except ValueError:
                console.print("[yellow]  usage: /max-cycles N[/]")
            continue

        if low[0] == "/auto":
            edit_gate.auto_accept = not edit_gate.auto_accept
            state = "enabled — edits apply without asking" if edit_gate.auto_accept \
                else "disabled — edits ask for confirmation again"
            console.print(f"[green]  auto-accept {state}[/]")
            continue

        if low[0] == "/tester":
            tester_enabled = not tester_enabled
            state = "enabled" if tester_enabled else "disabled"
            console.print(f"[green]  Hulkbuster-Tester/Rescue-User squad review {state}[/]")
            continue

        # ── send to agent ─────────────────────────────────────────────────
        await _run_task(text)


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="jarvis-code",
        description="Jarvis Code — AI coding agent squad powered by LM Studio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          jarvis-code                               # interactive REPL
          jarvis-code "add unit tests"              # one-shot task
          jarvis-code --context 16000 "refactor X"
          jarvis-code --model qwen/qwen3.5-9b --rounds 32 "fix failing tests"
        """),
    )
    parser.add_argument("task", nargs="?", default=None,
                        help="Task (omit for interactive REPL)")
    parser.add_argument("--root", default=".",
                        help="Project root (default: current dir)")
    parser.add_argument("--model", default="qwen/qwen3.5-9b",
                        metavar="MODEL", help="Model for every squad role (Mark1-Gatherer, "
                        "FRIDAY-Spec, Mark2-Architect, Hulkbuster-Tester, Rescue-User) — and for "
                        "BleedingEdge-Coder too, unless --coder-model gives it a separate model. "
                        "Should be vision-capable (every other role may need to view images via "
                        "view_image); with no --coder-model, this is the whole squad's one shared "
                        "model and there's never a model swap.")
    parser.add_argument("--context", type=int, default=9000, metavar="N",
                        help="Context budget in tokens (default 9000)")
    parser.add_argument("--max-tokens", type=int, default=8192, metavar="N",
                        help="Max output tokens per LLM call (default 8192)")
    parser.add_argument("--rounds", type=int, default=25, metavar="N",
                        help="Max agent iterations per task (default 25)")
    parser.add_argument("-y", "--yes", action="store_true",
                        help="Auto-accept file edits without confirmation (default: ask)")
    parser.add_argument("--no-tester", action="store_true",
                        help="Disable the Hulkbuster-Tester/Rescue-User squad review (default: enabled)")
    parser.add_argument("--headless", action="store_true",
                        help="Force Rescue-User's AI stand-in even with a real terminal attached "
                        "(default: auto-detected from stdin — no human prompt in scripted/CI runs)")
    parser.add_argument("--voice", action="store_true",
                        help="ADDS voice capability alongside the normal typed prompt (doesn't replace "
                        "it -- you can still just type). Opens an animated orb window with a metal "
                        "toggle switch: click it on to record a spoken query (offline Whisper "
                        "transcription), click it off to process it through a lightweight assistant "
                        "with tool access (search/Gmail/Calendar/Drive), which delegates to the full "
                        "coding squad only for actual build/fix requests, then speaks the reply back "
                        "(offline Piper TTS). A separate collapsible \"micro shell\" panel shows voice-"
                        "turn output so it doesn't interleave with whatever you're typing. macOS only "
                        "(uses ffmpeg for mic capture and OpenGL for the orb).")
    parser.add_argument("--max-cycles", type=int, default=10, metavar="N",
                        help="Max full squad cycles (Architect→Coder→Tester→User) before giving up "
                        "honestly instead of looping forever (default 10)")
    parser.add_argument("--vlm-model", default="moondream-2b-2025-04-14",
                        metavar="MODEL", help="Small vision-language model Rescue-User uses to "
                        "caption a screenshot you paste (Ctrl+V) as feedback (default "
                        "moondream-2b-2025-04-14)")
    parser.add_argument("--model-context", type=int, default=None, metavar="N",
                        help="Override the LM Studio model's own loaded context window, in tokens "
                        "(default: a safe floor tuned for typical local models, usually larger than "
                        "this). Lower this for a model whose actual per-token memory cost is much "
                        "higher than usual (e.g. a large MoE) if the default floor drives memory too "
                        "high during real generation — diagnosed live needing this for a 128-expert "
                        "MoE that got OS-killed at the default floor but ran stably at 8192. Only "
                        "affects this run's model; every other model keeps the default floor.")
    parser.add_argument("--coder-model", default=None, metavar="MODEL",
                        help="Use a DIFFERENT model just for BleedingEdge-Coder than --model (used "
                        "by every other role: Mark1-Gatherer, FRIDAY-Spec, Mark2-Architect, "
                        "Hulkbuster-Tester, Rescue-User). Only one of the two is EVER loaded in LM "
                        "Studio at a time -- cli.squad swaps models (full unload, then load) around "
                        "every BleedingEdge-Coder call, so --model should be the vision-capable "
                        "model (every other role may need to view images) and --coder-model can be a "
                        "code-focused model with no vision support (jarvis automatically strips "
                        "images and retries if it has none). Default: unset, meaning the whole squad "
                        "shares --model and no swap ever happens (today's behavior, zero overhead).")
    parser.add_argument("--coder-model-context", type=int, default=16384, metavar="N",
                        help="Context window, in tokens, for --coder-model specifically (default "
                        "16384). Ignored unless --coder-model is set. --model's own context window is "
                        "never constrained by this -- it keeps using its normal (usually much wider) "
                        "default floor, restored on every swap back to it.")
    parser.add_argument("--coder-base-url", default=None, metavar="URL",
                        help="Send BleedingEdge-Coder's requests to this OpenAI-compatible "
                        "/chat/completions URL instead of LM Studio's managed endpoint -- for a model "
                        "that needs flags lms load doesn't expose (e.g. the raw llama-server binary with "
                        "-cmoe/--lazy-mode/--load-mode mmap, needed for a large sparse-MoE model's real "
                        "low-memory mode). WITHOUT also giving --model-config a \"start_command\" for "
                        "the coder role (see --model-config), jarvis assumes this server is already "
                        "running, managed entirely by YOU -- it will NOT start, stop, unload, or health-"
                        "check it, and cannot enforce the one-model-at-a-time rule for it: running it "
                        "alongside LM Studio's own resident model for the other roles risks severe page-"
                        "cache thrashing on a memory-constrained machine (diagnosed live: a 2048-token "
                        "prompt took 2.5+ hours at 0.23 tokens/sec instead of crashing outright) -- make "
                        "sure nothing else is loaded in LM Studio while this server is in use, or use "
                        "--model-config's \"start_command\" instead so jarvis manages this properly. "
                        "Combine with --coder-model to also name the model (for logging/the small-model "
                        "step-budget accommodations) -- otherwise a placeholder name is used.")
    parser.add_argument("--model-config", default=None, metavar="PATH",
                        help="JSON file giving EACH squad role its own model: "
                        "{\"<role>\": {\"model\": \"...\", \"context\": N, \"base_url\": \"...\", "
                        "\"start_command\": [...], \"download_url\": \"...\", \"health_check_url\": "
                        "\"...\"}, ...} with role one of gatherer, spec, architect, coder, tester, user, "
                        "artist (see cli.squad.ROLE_NAMES) -- \"context\" is optional (omit "
                        "for that model's own default/unconstrained context). \"base_url\" is optional "
                        "(see --coder-base-url) -- a role with one sends its requests to that externally-"
                        "managed server instead of LM Studio. \"start_command\" (a JSON array of argv "
                        "strings, e.g. the raw llama-server binary + its -m/-cmoe/--lazy-mode/--port "
                        "flags) is optional and ONLY meaningful alongside \"base_url\": when given, "
                        "jarvis fully manages that server's lifecycle -- `lms unload --all` then spawning "
                        "it before this role's first turn, and terminating it before any OTHER role's "
                        "model loads -- enforcing the SAME one-model-at-a-time guarantee as every LM-"
                        "Studio-managed swap (never resident alongside LM Studio's own model). Without "
                        "\"start_command\", a \"base_url\" role is assumed already running and managed "
                        "by you -- see --coder-base-url's own warning about that case. \"download_url\" "
                        "is optional -- if the role's own .gguf file (named in \"start_command\") is "
                        "missing on disk, jarvis fetches it from this URL (resumable) before spawning, "
                        "instead of failing with a bare \"no such file\". \"health_check_url\" tells "
                        "jarvis which URL to poll to decide the server is ready -- REQUIRED for a role "
                        "whose server isn't llama-server (the default readiness check guesses an "
                        "llama-server-shaped sibling endpoint from \"base_url\", which does not hold for "
                        "a different engine). The \"artist\" role (Mark42-Artist -- optional, situational "
                        "image generation driven by Mark2-Architect's own plan, see "
                        "cli.architect.parse_asset_marker) is the common case needing all of this: it "
                        "runs NOT llama-server but stable-diffusion.cpp's `sd-server` binary (llama.cpp's "
                        "own sibling project for GGUF-quantized diffusion image models -- LM Studio has "
                        "no support for these at all), with \"base_url\" as the SERVER ROOT (e.g. "
                        "\"http://127.0.0.1:8090\", not a specific endpoint) and \"health_check_url\" "
                        "pointed at its \"/sdcpp/v1/capabilities\" endpoint, e.g.: "
                        "{\"artist\": {\"model\": \"flux1-schnell\", \"base_url\": "
                        "\"http://127.0.0.1:8090\", \"start_command\": [\"/path/to/sd-server\", \"-m\", "
                        "\"/path/to/flux1-schnell-q4.gguf\", \"--port\", \"8090\"], \"health_check_url\": "
                        "\"http://127.0.0.1:8090/sdcpp/v1/capabilities\"}}. Two further fields apply only "
                        "to \"artist\": \"generation_params\" (optional, a JSON object merged "
                        "into every request's sd-server \"sample_params\" -- e.g. a Turbo/distilled model's "
                        "own fixed sigma schedule and CFG value, which cli.artist has no "
                        "hardcoded per-model knowledge of: {\"custom_sigmas\": [1.0, 0.98, ..., 0.0], "
                        "\"guidance\": {\"txt_cfg\": 1.0}}); \"native_alpha\" (optional, a boolean, default "
                        "false) -- true for a model that genuinely outputs real alpha-channel transparency "
                        "itself (e.g. Qwen-Image-2.1, per stable-diffusion.cpp's own docs) rather than the "
                        "common case of a solid opaque background, so jarvis asks for it with the model's "
                        "own documented phrasing and skips the chroma-key background-removal workaround "
                        "(see cli.artist.generate) entirely -- leave this false/omitted for a model (e.g. "
                        "FLUX) that has no native transparency concept, where the chroma-key workaround is "
                        "still needed. One further field applies only to \"user\": \"interactive_play\" "
                        "(optional, a boolean, default false) -- true makes Rescue-User's own configured "
                        "model actually PLAY a final-step pygame program (press keys/move the mouse via "
                        "synthetic pygame events, not just watch it run) and report what it found into "
                        "Hulkbuster-Tester's own review, see cli.user_gate.play_and_report. Needs a model "
                        "with real GUI-grounding/vision capability -- e.g. UI-TARS-7B-DPO (Apache-2.0, "
                        "~4-5GB at Q4, small enough to run as its own always-resident \"base_url\"/"
                        "\"start_command\" server, same pattern as \"artist\"): "
                        "{\"user\": {\"model\": \"ui-tars-7b-dpo\", \"base_url\": "
                        "\"http://127.0.0.1:8092/v1/chat/completions\", "
                        "\"start_command\": [\"/path/to/llama-server\", \"-m\", \"/path/to/UI-TARS-7B-DPO-"
                        "Q4_K_M.gguf\", \"--mmproj\", \"/path/to/mmproj-model-f16.gguf\", \"--host\", "
                        "\"127.0.0.1\", \"--port\", \"8092\"], \"interactive_play\": true}}. Reusing the "
                        "same model for Rescue-User's own headless text sign-off (the \"Approve: Yes/No\" "
                        "persona) is unverified -- UI-TARS is tuned for GUI-grounding action output, not "
                        "free-text review, so check the parsed verdict quality live before relying on it; "
                        "keep a normal chat model on \"user\" instead if that matters more than play-testing "
                        "for a given project. Any role not listed keeps "
                        "--model. --coder-model/--coder-model-context/--coder-base-url, when also given, "
                        "override just the \"coder\" entry from this file. Only ONE model -- LM-Studio-"
                        "managed OR an externally-managed role's own server -- is EVER resident at a "
                        "time regardless of how many roles are configured differently -- every role-to-"
                        "role transition between LM-Studio-managed models that actually changes the "
                        "needed model does a full unload-then-load first.")

    args = parser.parse_args()
    try:
        asyncio.run(repl(args, args.task))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
