#!/usr/bin/env python3
"""
Jarvis Code — CLI coding agent powered by LM Studio.
Rich rendering · streaming · prompt_toolkit input · clipboard · Ctrl-C interrupt.
"""
from __future__ import annotations
import argparse, asyncio, os, re, textwrap
from pathlib import Path

import time as _time

from prompt_toolkit import PromptSession, Application
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.styles import Style
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import Completer, Completion, WordCompleter
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import Window, HSplit
from prompt_toolkit.layout.controls import FormattedTextControl, DummyControl
from prompt_toolkit.patch_stdout import patch_stdout as pt_patch_stdout

from .ui import (console, print_banner, print_startup, print_help,
                 show_diff,
                 run_stats_start, run_stats_stop,
                 run_stats_tick_tool, run_stats_tool_count)

# ── prompt_toolkit style & bindings ──────────────────────────────────────────

PT_STYLE = Style.from_dict({
    "prompt":          "ansicyan bold",
    "prompt.arrow":    "ansicyan",
    "bottom-toolbar":  "bg:#1a1a2e #888888",
})

SLASH_COMMANDS = [
    "/help", "/context", "/clear", "/reset",
    "/model", "/tokens", "/rounds", "/copy",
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


def _toolbar(model: str, rounds: int, tokens: int,
             ctx_chars: int, ctx_budget: int) -> HTML:
    ctx_tok    = ctx_chars // 4
    budget_tok = ctx_budget // 4
    pct        = int(ctx_tok / budget_tok * 100) if budget_tok else 0
    return HTML(
        f" model: <b>{model}</b>  │  rounds: <b>{rounds}</b>  "
        f"│  max_out: <b>{tokens}</b>  │  "
        f"ctx: <b>{ctx_tok:,}</b>/<b>{budget_tok:,}</b> tok  {_pct_html(pct)}  │  "
        f"<i>Alt+Enter</i> newline  │  <i>Ctrl-C</i> interrupt  │  <i>/help</i> commands "
    )


def _toolbar_running(model: str, rounds: int, tokens: int,
                     ctx_chars: int, ctx_budget: int,
                     elapsed: int, tools: int) -> HTML:
    ctx_tok    = ctx_chars // 4
    budget_tok = ctx_budget // 4
    pct        = int(ctx_tok / budget_tok * 100) if budget_tok else 0
    m, s = divmod(elapsed, 60)
    t = f"{m}m {s}s" if m else f"{s}s"
    return HTML(
        f" model: <b>{model}</b>  │  rounds: <b>{rounds}</b>  "
        f"│  max_out: <b>{tokens}</b>  │  "
        f"ctx: <b>{ctx_tok:,}</b>/<b>{budget_tok:,}</b> tok  {_pct_html(pct)}  │  "
        f"<ansibrightcyan><b>⏱ {t}</b></ansibrightcyan>  │  "
        f"<ansibrightblue><b>🔧 {tools}</b></ansibrightblue> tools  │  "
        f"<i>Ctrl-C</i> interrupt"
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

    # ── one-shot mode ─────────────────────────────────────────────────────────
    if task_override:
        try:
            _warn_if_risky(task_override, root, file_list, config["model"])
            task_expanded = await _expand_at_mentions(
                task_override, root, file_list,
                args.context, config["model"], config["max_tokens"],
            )
            last_response = await coding_agent.run(
                task_expanded, codebase_ctx, root, language, conversation, **config)
            # last_response was already live-streamed (as Markdown) by
            # StreamPrinter inside coding_agent.run() — printing it again
            # here would just duplicate the whole answer.
        except asyncio.CancelledError:
            console.print("\n[bold yellow]interrupted[/]")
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
            args.context,
        ),
        mouse_support=False,
    )

    _task: asyncio.Task | None = None

    async def _run_task(text: str):
        nonlocal last_response, _task

        _warn_if_risky(text, root, file_list, config["model"])
        text = await _expand_at_mentions(
            text, root, file_list,
            args.context, config["model"], config["max_tokens"],
        )

        start_ts = _time.time()

        def _ctx() -> int:
            return sum(len(str(m.get("content") or "")) for m in conversation)

        run_stats_start(
            model=config["model"],
            rounds=config["max_rounds"],
            tokens=config["max_tokens"],
            ctx_chars=_ctx(),
            ctx_budget=args.context,
        )

        def _make_toolbar():
            elapsed = int(_time.time() - start_ts)
            return _toolbar_running(
                config["model"], config["max_rounds"], config["max_tokens"],
                _ctx(), args.context, elapsed, run_stats_tool_count(),
            )

        # Minimal pt Application — toolbar baked into Layout (Application has no bottom_toolbar param)
        status_app = Application(
            layout=Layout(
                HSplit([
                    Window(height=0, content=DummyControl()),
                    Window(height=1,
                           content=FormattedTextControl(_make_toolbar),
                           style='class:bottom-toolbar'),
                ])
            ),
            full_screen=False,
            style=PT_STYLE,
            mouse_support=False,
        )

        # Ctrl-C inside the status app → cancel agent task
        _cancel_kb = KeyBindings()
        @_cancel_kb.add('c-c')
        def _on_ctrlc(event):
            if _task and not _task.done():
                _task.cancel()
        status_app.key_bindings = _cancel_kb

        async def _refresh_toolbar():
            while not status_app.is_done:
                status_app.invalidate()
                await asyncio.sleep(0.5)

        async def _run_agent():
            nonlocal last_response, _task
            try:
                with pt_patch_stdout(raw=True):
                    _task = asyncio.ensure_future(
                        coding_agent.run(text, codebase_ctx, root, language,
                                         conversation, **config)
                    )
                    last_response = await _task
                    # already live-streamed as Markdown — don't print again
            except asyncio.CancelledError:
                console.print("\n[bold yellow]⚡ interrupted[/]\n")
            finally:
                _task = None
                run_stats_stop()
                status_app.exit()

        agent_task   = asyncio.ensure_future(_run_agent())
        refresh_task = asyncio.ensure_future(_refresh_toolbar())

        try:
            await status_app.run_async()
        finally:
            agent_task.cancel()
            refresh_task.cancel()
            for t in (agent_task, refresh_task):
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass

    while True:
        try:
            prompt_tokens = [("class:prompt", "❯ ")]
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
    parser.add_argument("--model", default="qwen2.5-coder-7b-instruct",
                        metavar="MODEL")
    parser.add_argument("--context", type=int, default=24000, metavar="N",
                        help="Context budget in chars (default 24000)")
    parser.add_argument("--max-tokens", type=int, default=8192, metavar="N",
                        help="Max output tokens per LLM call (default 8192)")
    parser.add_argument("--rounds", type=int, default=25, metavar="N",
                        help="Max agent iterations per task (default 25)")

    args = parser.parse_args()
    try:
        asyncio.run(repl(args, args.task))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
