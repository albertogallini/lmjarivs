#!/usr/bin/env python3
"""
Jarvis Code — CLI coding agent powered by LM Studio.
Rich rendering · streaming · prompt_toolkit input · clipboard · Ctrl-C interrupt.
"""
from __future__ import annotations
import argparse, asyncio, os, re, textwrap
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.application import run_in_terminal
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.styles import Style
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import Completer, Completion, WordCompleter
from prompt_toolkit.patch_stdout import patch_stdout as pt_patch_stdout

from .ui import (console, print_banner, print_startup, print_help,
                 show_diff, run_stats_start, run_stats_stop, emergency_reset_live)
from .tools import preview_edit

# ── prompt_toolkit style & bindings ──────────────────────────────────────────

PT_STYLE = Style.from_dict({
    "prompt":          "ansicyan bold",
    "prompt.arrow":    "ansicyan",
    "bottom-toolbar":  "bg:#1a1a2e #888888",
})

SLASH_COMMANDS = [
    "/help", "/context", "/clear", "/reset",
    "/model", "/tokens", "/rounds", "/copy", "/auto",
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


def _make_bindings() -> KeyBindings:
    kb = KeyBindings()

    @kb.add("escape", "enter")   # Alt+Enter → newline
    def _newline(event):
        event.current_buffer.insert_text("\n")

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
        f"<i>Alt+Enter</i> newline  │  <i>Ctrl-C</i> interrupt  │  <i>/help</i> commands "
    )


# ── clipboard ─────────────────────────────────────────────────────────────────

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
    Per-session confirmation gate for edit_file/write_file, wired into
    coding_agent.run() as confirm_edit. Shows a real diff (edit_file) or a
    content preview (write_file on a new file) before anything is written,
    mirroring Claude Code's default "ask before editing" behavior — jarvis-
    code previously applied every edit immediately with no review step at
    all. auto_accept starts False and flips permanently on for the rest of
    the session either via /auto or by answering "a" at a prompt.
    """

    def __init__(self):
        self.auto_accept = False

    async def __call__(self, name: str, args: dict, root: Path) -> bool:
        if self.auto_accept:
            return True

        path = args.get("path", "")

        def _ask() -> bool:
            if name == "edit_file":
                preview = preview_edit(
                    path, args.get("old_string", ""), args.get("new_string", ""),
                    root, args.get("replace_all", False),
                )
                if isinstance(preview, str):
                    # Would fail anyway (e.g. old_string not found) — let it
                    # through so the model sees the real tool error and can
                    # correct itself, instead of a confirmation prompt for a
                    # change that was never going to apply.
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

            console.print()
            answer = console.input(
                f"  [warn]Apply this change to {path}?[/] "
                "[dim]y = yes / n = no / a = always this session (default: y) ›[/] "
            ).strip().lower()
            if answer in ("a", "always"):
                self.auto_accept = True
                console.print("  [green]auto-accept enabled for the rest of this session[/]")
                return True
            declined = answer in ("n", "no")
            if declined:
                console.print("  [yellow]declined — telling the model[/]")
            return not declined

        return await run_in_terminal(_ask, in_executor=True)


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


def _resolve_single_mention_file(task: str, root: Path, file_list: list[str]) -> str | None:
    """Resolve the first @mention in task to a file path — same candidate
    matching as _expand_at_mentions. Returns None if there's no mention or
    no match."""
    for mention in _MENTION_RE.findall(task):
        candidates = [f for f in file_list if f == mention]
        if not candidates:
            candidates = [f for f in file_list if f.endswith("/" + mention)]
        if not candidates:
            candidates = [f for f in file_list if mention.lower() in f.lower()]
        if candidates:
            return candidates[0]
    return None


async def _maybe_orchestrate(
    task: str, root: Path, file_list: list[str], codebase_ctx: str, language: str, config: dict,
) -> str | None:
    """
    Auto-route open-ended "find issues and fix them" tasks through the
    discover-then-execute pipeline (cli.orchestrator) instead of a single
    monolithic agent call. This exact task shape — open-ended discovery
    conflated with execution in one agent turn — was tonight's single
    worst-performing pattern (fabricated plans, phantom files, false success
    declarations). Only activates when a target file is explicitly named via
    @mention; otherwise returns None and the caller falls back to the normal
    single-agent path unchanged.
    """
    from . import agent as coding_agent

    if not coding_agent._DISCOVERY_TASK_RE.search(task):
        return None
    filename = _resolve_single_mention_file(task, root, file_list)
    if not filename:
        return None

    from . import orchestrator
    console.print(
        "\n[bold cyan]▶ open-ended task detected — routing through discovery + scoped execution[/]\n"
    )
    _, summary = await orchestrator.orchestrate(
        filename, root, codebase_ctx, language,
        model=config["model"], max_tokens=config["max_tokens"],
        max_rounds=config["max_rounds"], context_budget=config["context_budget"],
    )
    return summary


# ── @mention expansion ───────────────────────────────────────────────────────

async def _expand_at_mentions(
    text: str,
    root: Path,
    file_list: list[str],
    context_budget: int,
    model: str,
    max_tokens: int,
) -> str:
    """
    Find @file references in *text*, read them, optionally compress with LLM,
    and return the message with file blocks prepended.
    Compressed summaries are cached by (path, mtime) so repeated @mentions
    of the same unchanged file skip the LLM call.
    """
    from . import agent as coding_agent

    mentions = _MENTION_RE.findall(text)
    if not mentions:
        return text

    seen: set[str] = set()
    blocks: list[str] = []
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
            console.print(f"  [yellow]@{mention}: no matching file found[/]")
            continue

        filepath = candidates[0]
        full = root / filepath

        # cache hit — no disk read or LLM call needed
        cached = _cache_get(full)
        if cached:
            console.print(f"  [dim]@{filepath}  (cached)[/]")
            blocks.append(cached)
            continue

        try:
            content = full.read_text(errors="replace")
        except OSError as e:
            console.print(f"  [yellow]@{filepath}: {e}[/]")
            continue

        # For Python files with multiple functions, inject a compact function map
        # instead of the full content. This keeps context tiny and forces the
        # model to read one function at a time with sed.
        if full.suffix == ".py":
            lines = content.splitlines()
            def_lines = [(i + 1, l.rstrip()) for i, l in enumerate(lines)
                         if l.startswith("def ") or l.startswith("class ")]
            if len(def_lines) >= 3:
                # Build a map: start_line → name, with end_line derived from next entry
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
        return text

    return "\n\n".join(blocks) + "\n\n" + text


# ── REPL ──────────────────────────────────────────────────────────────────────

async def repl(args: argparse.Namespace, task_override: str | None):
    from .codebase import scan, detect_language, list_all_files
    from . import agent as coding_agent

    root = Path(args.root).resolve()
    if not root.is_dir():
        console.print(f"[bold red]Error:[/] {root} is not a directory")
        raise SystemExit(1)

    os.chdir(root)
    print_banner()

    with console.status("[dim]Scanning codebase…[/]", spinner="dots"):
        codebase_ctx, _ = scan(root, max_context_chars=args.context)
        language = detect_language(root)
        file_list = list_all_files(root)

    print_startup(root, language, len(codebase_ctx), args.context,
                  args.model, args.max_tokens, args.rounds)

    config = dict(
        model=args.model, max_tokens=args.max_tokens,
        max_rounds=args.rounds, context_budget=args.context,
    )
    conversation: list[dict] = []
    last_response: str = ""
    edit_gate = EditGate()
    if args.yes:
        edit_gate.auto_accept = True

    # ── one-shot mode ─────────────────────────────────────────────────────────
    if task_override:
        try:
            _warn_if_risky(task_override, root, file_list, config["model"])
            orchestrated = await _maybe_orchestrate(
                task_override, root, file_list, codebase_ctx, language, config)
            if orchestrated is not None:
                last_response = orchestrated
                console.print(f"\n[ai.label]Jarvis[/] (orchestration summary)\n{orchestrated}\n")
            else:
                task_expanded = await _expand_at_mentions(
                    task_override, root, file_list,
                    args.context, config["model"], config["max_tokens"],
                )
                last_response = await coding_agent.run(
                    task_expanded, codebase_ctx, root, language, conversation,
                    confirm_edit=edit_gate, **config)
                # last_response was already live-streamed (as Markdown) by
                # StreamPrinter inside coding_agent.run() — printing it again
                # here would just duplicate the whole answer.
        except asyncio.CancelledError:
            console.print("\n[bold yellow]interrupted[/]")
        except Exception as e:
            # Regression: an exhausted-retry-budget backend error (e.g.
            # repeated LM Studio 500/400s after a failed reload) used to
            # propagate all the way up and crash the whole process with a
            # raw traceback instead of just failing this one task.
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
        key_bindings=_make_bindings(),
        completer=completer,
        complete_while_typing=True,
        style=PT_STYLE,
        bottom_toolbar=lambda: _toolbar(
            config["model"], config["max_rounds"], config["max_tokens"],
            sum(len(str(m.get("content") or "")) for m in conversation),
            args.context, edit_gate.auto_accept,
        ),
        mouse_support=False,
    )

    _task: asyncio.Task | None = None

    async def _run_task(text: str):
        nonlocal last_response, _task

        _warn_if_risky(text, root, file_list, config["model"])

        orchestrated = await _maybe_orchestrate(text, root, file_list, codebase_ctx, language, config)
        if orchestrated is not None:
            last_response = orchestrated
            console.print(f"\n[ai.label]Jarvis[/] (orchestration summary)\n{orchestrated}\n")
            return

        text = await _expand_at_mentions(
            text, root, file_list,
            args.context, config["model"], config["max_tokens"],
        )

        def _ctx() -> int:
            return sum(len(str(m.get("content") or "")) for m in conversation)

        run_stats_start(
            model=config["model"],
            rounds=config["max_rounds"],
            tokens=config["max_tokens"],
            ctx_chars=_ctx(),
            ctx_budget=args.context,
        )

        # Regression: a separate prompt_toolkit Application used to run here
        # concurrently with coding_agent.run()'s own Rich Live streaming
        # view, just to show a live "elapsed/tools" toolbar — two libraries
        # both doing raw terminal cursor control corrupted each other's
        # output (observed live: streamed text overlapping and overwriting
        # the toolbar). The status footer now lives inside the agent's own
        # Live/Group (see StreamPrinter/_status_footer in cli/ui.py), so
        # there is only ever one system controlling the terminal here.
        # Ctrl-C during agent execution works the same way it does at the
        # main prompt below: no prompt_toolkit Application is running to
        # intercept it, so the OS delivers a normal KeyboardInterrupt.
        try:
            with pt_patch_stdout(raw=True):
                _task = asyncio.ensure_future(
                    coding_agent.run(text, codebase_ctx, root, language,
                                     conversation, confirm_edit=edit_gate, **config)
                )
                try:
                    last_response = await _task
                    # already live-streamed as Markdown — don't print again
                except KeyboardInterrupt:
                    _task.cancel()
                    try:
                        await _task
                    except asyncio.CancelledError:
                        pass
                    console.print("\n[bold yellow]⚡ interrupted[/]\n")
                except Exception as e:
                    # Regression: an exhausted-retry-budget backend error
                    # (e.g. repeated LM Studio 500/400s after a failed
                    # reload) used to propagate uncaught all the way up and
                    # crash the whole process with a raw traceback, instead
                    # of just failing this one task and returning to the
                    # prompt like any other error should.
                    console.print(f"\n[bold red]⚠ agent error:[/] {type(e).__name__}: {e}\n")
        except asyncio.CancelledError:
            console.print("\n[bold yellow]⚡ interrupted[/]\n")
        finally:
            _task = None
            run_stats_stop()
            # Regression: Ctrl-C or an uncaught exception mid-generation
            # skips every normal return path inside coding_agent.run(), so
            # its Rich Live view never gets closed — left open, it keeps the
            # cursor hidden and stdout routed through its own capture, so
            # the NEXT prompt below renders invisibly even though input
            # still works, making the session look silently frozen.
            emergency_reset_live()

    while True:
        try:
            prompt_tokens = [("class:prompt", "🤖 ❯ ")]
            raw = await session.prompt_async(prompt_tokens)
        except KeyboardInterrupt:
            if _task and not _task.done():
                _task.cancel()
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
            console.print(run_command(cmd, root, timeout=60))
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
            last_response = ""
            console.print("[green]  conversation cleared[/]")
            continue

        if low[0] == "/reset":
            with console.status("[dim]re-scanning…[/]", spinner="dots"):
                codebase_ctx, _ = scan(root, max_context_chars=args.context)
                language = detect_language(root)
                file_list[:] = list_all_files(root)
                completer._files = file_list
            conversation.clear()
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
            console.print(f"  budget            {args.context:,} chars")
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

        if low[0] == "/auto":
            edit_gate.auto_accept = not edit_gate.auto_accept
            state = "enabled — edits apply without asking" if edit_gate.auto_accept \
                else "disabled — edits ask for confirmation again"
            console.print(f"[green]  auto-accept {state}[/]")
            continue

        # ── send to agent ─────────────────────────────────────────────────
        await _run_task(text)


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="jarvis-code",
        description="Jarvis Code — AI coding agent powered by LM Studio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          jarvis-code                               # interactive REPL
          jarvis-code "add unit tests"              # one-shot task
          jarvis-code --context 16000 "refactor X"
          jarvis-code --model deepseek-coder --rounds 32 "fix failing tests"
        """),
    )
    parser.add_argument("task", nargs="?", default=None,
                        help="Task (omit for interactive REPL)")
    parser.add_argument("--root", default=".",
                        help="Project root (default: current dir)")
    parser.add_argument("--model", default="deepseek-r1-distill-qwen-14b",
                        metavar="MODEL")
    parser.add_argument("--context", type=int, default=24000, metavar="N",
                        help="Context budget in chars (default 24000)")
    parser.add_argument("--max-tokens", type=int, default=8192, metavar="N",
                        help="Max output tokens per LLM call (default 8192)")
    parser.add_argument("--rounds", type=int, default=25, metavar="N",
                        help="Max agent iterations per task (default 25)")
    parser.add_argument("-y", "--yes", action="store_true",
                        help="Auto-accept file edits without confirmation (default: ask)")

    args = parser.parse_args()
    try:
        asyncio.run(repl(args, args.task))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
