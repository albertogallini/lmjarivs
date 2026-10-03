"""
Terminal UI helpers — Rich + prompt_toolkit components.
"""
from __future__ import annotations
import difflib, textwrap, time as _time
from pathlib import Path

from rich.console import Console, Group
from rich.markdown import Markdown
from rich.syntax import Syntax
from rich.panel import Panel
from rich.text import Text
from rich.live import Live
from rich.rule import Rule
from rich.spinner import Spinner
from rich.theme import Theme
from rich.columns import Columns
from rich.text import Text
from rich import box

THEME = Theme({
    "tool.name":   "bold cyan",
    "tool.arg":    "dim white",
    "tool.ok":     "bold green",
    "tool.err":    "bold red",
    "user.label":  "bold magenta",
    "ai.label":    "bold cyan",
    "dim":         "dim white",
    "code":        "bold green",
    "heading":     "bold white",
    "warn":        "bold yellow",
})

console = Console(theme=THEME, highlight=False)


# ── run-time stats (shared between agent, tools, and REPL) ───────────────────

_stats: dict = {
    "running": False, "start": 0.0, "tools": 0,
    "model": "", "rounds": 0, "tokens": 0,
    "ctx_chars": 0, "ctx_budget": 1, "stalls": 0,
}


def run_stats_start(model: str = "", rounds: int = 0, tokens: int = 0,
                    ctx_chars: int = 0, ctx_budget: int = 1) -> None:
    _stats.update(running=True, start=_time.time(), tools=0, stalls=0,
                  model=model, rounds=rounds, tokens=tokens,
                  ctx_chars=ctx_chars, ctx_budget=max(ctx_budget, 1))


def run_stats_stop() -> None:
    _stats["running"] = False


def run_stats_running() -> bool:
    return _stats["running"]


def run_stats_tick_tool() -> None:
    _stats["tools"] += 1


def run_stats_tool_count() -> int:
    return _stats["tools"]


def run_stats_tick_stall() -> None:
    """
    Called from cli.agent._stream_llm whenever a round is aborted early for
    looping (exact-phrase repetition or non-repeating rambling with no tool
    call). Replaces what used to be a full scrolling console line PER
    occurrence — "repetition loop detected", often several times in a row —
    with one persistent, compact counter in the status footer instead (see
    _status_footer). Deliberately a silent counter bump, not a print: the
    footer already redraws on its own refresh cycle, so there is nothing
    else to do here.
    """
    _stats["stalls"] += 1


def run_stats_update_ctx(ctx_chars: int) -> None:
    """Called once per round from the agent loop so the live status footer's
    context-usage figure stays current, not frozen at the task's start."""
    _stats["ctx_chars"] = ctx_chars


def _status_footer() -> Text:
    """
    Compact one-line status footer — model, elapsed time, tool count, and
    context usage. This replaced a SEPARATE prompt_toolkit Application that
    used to render a bottom toolbar concurrently with this module's Rich
    Live view: two independent libraries both doing raw terminal cursor
    control corrupted each other's output unpredictably (observed live:
    streamed text overlapping and overwriting the toolbar). Folding the
    status into the SAME Live/Group this module already renders means
    there is only ever one system controlling the terminal at a time.
    """
    if not _stats["running"]:
        return Text("")
    elapsed = int(_time.time() - _stats["start"])
    m, s = divmod(elapsed, 60)
    t = f"{m}m {s}s" if m else f"{s}s"
    ctx_tok = _stats["ctx_chars"] // 4
    budget_tok = max(_stats["ctx_budget"] // 4, 1)
    pct = int(ctx_tok / budget_tok * 100) if budget_tok else 0
    pct_style = "bold red" if pct >= 80 else "bold yellow" if pct >= 50 else "bold green"

    line = Text(overflow="ellipsis", no_wrap=True, end="")
    line.append(f"⏱ {t}", style="bold cyan")
    line.append("  ·  ")
    line.append(f"🔧 {_stats['tools']} tools", style="bold blue")
    if _stats["stalls"]:
        # Compact, persistent replacement for a scrolling "repetition loop
        # detected" console line per occurrence (see run_stats_tick_stall) —
        # a blinking 🔁 so a looping round is visible at a glance without
        # spamming scrollback with red text every time it happens.
        line.append("  ·  ")
        line.append(f"🔁 {_stats['stalls']}", style="blink bold yellow")
    line.append("  ·  ")
    line.append(f"ctx {ctx_tok:,}/{budget_tok:,} tok ")
    line.append(f"{pct}%", style=pct_style)
    line.append("  ·  ")
    line.append(_stats["model"] or "?", style="dim")
    # Truncate the whole assembled line to the console width so it can
    # never wrap onto a second row — same reasoning as StreamPrinter's
    # _fit_one_line: a single logical status line must occupy exactly one
    # physical terminal row, always.
    if len(line.plain) > console.width:
        line = Text(line.plain[: max(console.width - 1, 10)] + "…", style="dim")
    return line




# ── banners / labels ──────────────────────────────────────────────────────────

def print_banner():
    console.print(Panel(
        Text.assemble(
            ("JARVIS", "bold cyan"),
            (" CODE", "bold white"),
            ("\n", ""),
            ("AI Coding Agent  ·  powered by LM Studio", "dim white"),
        ),
        border_style="cyan",
        padding=(0, 4),
    ))


def print_startup(root: Path, lang: str, ctx_chars: int, ctx_budget: int,
                  model: str, max_tokens: int, rounds: int):
    scan_tok   = ctx_chars // 4
    budget_tok = ctx_budget // 4
    console.print(f"  [dim]root[/]      {root}")
    console.print(f"  [dim]language[/]  {lang}")
    console.print(f"  [dim]codebase[/]  {scan_tok:,} tok  [dim](system-prompt scan)[/]")
    console.print(f"  [dim]budget[/]    {budget_tok:,} tok  [dim](conversation limit)[/]")
    console.print(f"  [dim]model[/]     {model}")
    console.print(f"  [dim]max_out[/]   {max_tokens}  [dim]rounds[/] {rounds}")
    console.print()
    console.print("  [dim]Type [bold]/help[/] for commands · [bold]Ctrl-C[/] to interrupt[/]\n")


# ── tool call display ─────────────────────────────────────────────────────────

_TOOL_ICONS = {
    "read_file":       "📄",
    "write_file":      "✏️ ",
    "run_command":     "▶ ",
    "search_codebase": "🔍",
    "list_files":      "📁",
    "search_web":      "🌐",
}

def show_tool_call(name: str, args: dict):
    run_stats_tick_tool()
    icon = _TOOL_ICONS.get(name, "⚙ ")
    if name == "run_command":
        cmd = args.get("command", "")
        console.print(f"  {icon} [dim]$[/] [tool.name]{cmd}[/]")
    else:
        arg_str = _fmt_args(args)
        console.print(f"  {icon} [tool.name]{name}[/]  [tool.arg]{arg_str}[/]")


def show_tool_result(name: str, result: str, ok: bool = True):
    from rich.markup import escape
    preview = escape(result.replace("\n", " ").strip()[:120])
    style = "tool.ok" if ok else "tool.err"
    console.print(f"     [dim]╰[/] [{style}]{'✓' if ok else '✗'}[/] [dim]{preview}[/]")


def _fmt_args(args: dict) -> str:
    parts = []
    for k, v in args.items():
        s = repr(v) if not isinstance(v, str) else v
        s = s[:60] + "…" if len(s) > 60 else s
        parts.append(f"{k}={s}")
    return "  ".join(parts)


# ── streaming response ────────────────────────────────────────────────────────

class StreamPrinter:
    """
    Accumulates streamed tokens and live-renders them as Markdown.

    Previously this printed each raw token straight to stdout (bypassing
    Rich entirely), so the model's markdown narration — headers, code
    fences, bullet lists — showed up as unformatted text that the terminal
    wrapped mid-word with no structure. Now it redraws through a Rich Live
    Markdown view as tokens arrive, same as the final answer gets.

    Also live-renders two things that used to be completely invisible while
    streaming — the terminal showed nothing at all for the whole round even
    though LM Studio was visibly generating:
      - reasoning_content (a "thinking" model's hidden chain-of-thought,
        which can be most or all of a round's tokens) — shown as a single
        compact, dim line that updates in place, not a scrolling wall of
        raw chain-of-thought.
      - the tool_calls function name, as soon as it's known — a tool-calling
        round (the common case for this agent) previously stayed silent for
        its entire duration since it has no `content` deltas at all.
    Neither leaves permanent scrollback on its own: once the round resolves
    into a real answer, that replaces them; once it resolves into an actual
    tool call, show_tool_call/show_tool_result immediately print the
    definitive version, so begin_round()/finish() clear the transient
    preview instead of leaving a redundant "preparing X…" line behind.

    One instance is shared across an ENTIRE task (all rounds), not
    recreated per LLM call — a persistent status footer (elapsed time,
    tool count, context usage) is appended below the streaming content via
    Group, replacing the separate prompt_toolkit toolbar Application that
    used to run concurrently and corrupt this view (see _status_footer's
    docstring). begin_round() clears the per-round preview between LLM
    calls while keeping the Live (and footer) open and visible throughout;
    only finish() at the very end of the task actually closes it.
    """

    def __init__(self):
        self._content_buf = ""
        self._reasoning_buf = ""
        self._tool_name: str | None = None
        self._stall = False
        self._started = False
        self._live: Live | None = None

    def start(self):
        global _active_printer
        console.print()
        console.print("[ai.label]Jarvis[/]")
        self._live = Live(console=console, refresh_per_second=8, transient=False,
                           get_renderable=self._render)
        self._live.__enter__()
        self._started = True
        _active_printer = self

    def _fit_one_line(self, prefix: str, text: str) -> str:
        """
        Truncate `text` to fit `prefix + text` on exactly one terminal row.
        Regression: a fixed 160-char cap overflowed onto a second row on
        narrower terminals — and since this status line lives inside a Rich
        Live view running alongside prompt_toolkit's own bottom-toolbar
        Application (two separate cursor-control layers sharing the same
        terminal), a wrapped second row collided with and corrupted the
        toolbar instead of just pushing it down. Sizing to the actual
        current console width (with a small safety margin) keeps this
        always exactly one row, so it can never fight the toolbar for space.
        """
        available = max(console.width - len(prefix) - 2, 20)
        if len(text) <= available:
            return text
        return "…" + text[-(available - 1):]

    def _render_main(self):
        if self._stall:
            # Immediate flash at the exact moment _stream_llm aborts a
            # looping round — replaces whatever garbled repeated/rambling
            # text was mid-render, rather than showing it alongside the
            # notice. Complements the persistent footer counter (see
            # run_stats_tick_stall/_status_footer in cli/ui.py): this is
            # the "right now" signal, the footer is the "so far" one.
            return Text("🔁 loop detected — retrying…", style="dim yellow",
                        no_wrap=True, overflow="ellipsis", end="")
        if self._content_buf:
            return Markdown(self._content_buf, code_theme="monokai")
        if self._tool_name:
            name = self._fit_one_line("⚙ preparing …", self._tool_name)
            return Text(f"⚙ preparing {name}…", style="dim cyan",
                        no_wrap=True, overflow="ellipsis", end="")
        if self._reasoning_buf:
            # Collapse to one line and keep only the tail so this reads as a
            # live "thinking…" status, not a scrolling chain-of-thought dump.
            collapsed = " ".join(self._reasoning_buf.split())
            snippet = self._fit_one_line("💭 ", collapsed)
            # no_wrap+overflow is a defensive second layer on top of the
            # width-aware truncation above — if the console is resized or
            # an emoji's display width is measured differently than
            # expected, this guarantees a hard crop instead of a wrap that
            # would push into (and corrupt) the toolbar's row.
            return Text(f"💭 {snippet}", style="dim italic",
                        no_wrap=True, overflow="ellipsis", end="")
        return Text("", end="")

    def _render(self):
        # Single Group = single Live = single system controlling the
        # terminal. The footer is appended every refresh (driven by this
        # method via Live's get_renderable, so it ticks even between token
        # writes — e.g. the elapsed-time counter keeps moving during a tool
        # dispatch, when no content/reasoning tokens are arriving at all).
        footer = _status_footer()
        main = self._render_main()
        if not footer.plain:
            return main
        return Group(main, Rule(style="dim"), footer)

    def write(self, token: str):
        if not self._started:
            self.start()
        self._content_buf += token

    def write_reasoning(self, token: str):
        if not self._started:
            self.start()
        self._reasoning_buf += token

    def write_tool_call_name(self, name: str):
        if not name:
            return
        if not self._started:
            self.start()
        self._tool_name = name

    def pause(self):
        """
        Stop the Live's background repaint thread WITHOUT closing it or
        losing its buffered content — call before any blocking, interactive
        prompt (e.g. the edit-confirmation dialog) that needs the terminal
        to itself. Regression: the confirmation prompt uses prompt_toolkit's
        own run_in_terminal for its blocking console.input() — a second,
        independent terminal-control mechanism — and Rich's Live kept
        repainting in the background (its footer ticks every ~125ms)
        the entire time, racing with and visually swallowing the prompt
        text, so it looked like the whole session had silently frozen when
        it was actually just waiting on unseen input.
        """
        if self._live is not None:
            self._live.stop()

    def resume(self):
        """Restart the Live's background repaint after pause()."""
        if self._live is not None:
            self._live.start()

    def begin_round(self):
        """
        Clear this round's transient preview (reasoning/tool-name/content)
        while keeping the Live — and its status footer — open and visible.
        Call at the start of every new LLM call within the same task so a
        stale "preparing X…"/"💭 …" from the PREVIOUS round never lingers,
        without tearing the Live down and recreating it every round (which
        would make the footer flicker away and reappear each time).
        """
        self._content_buf = ""
        self._reasoning_buf = ""
        self._tool_name = None
        self._stall = False

    def flag_stall(self):
        """
        Mark the round that's about to be aborted (repetition/rambling
        loop, see cli.agent._stream_llm) so _render_main() shows an
        immediate "🔁 loop detected" flash instead of the garbled text that
        triggered it. Cleared by the next begin_round().
        """
        self._stall = True

    def finish(self) -> str:
        """Fully close the Live. Call once, at the very end of the task."""
        global _active_printer
        result = self._content_buf
        if self._live:
            if self._content_buf:
                self._live.update(Markdown(self._content_buf, code_theme="monokai"))
            else:
                # Reasoning-only or tool-call-only round — nothing here is
                # the definitive output, so leave no permanent trace.
                self._live.update(Text(""))
            self._live.__exit__(None, None, None)
            self._live = None
        self._started = False
        if _active_printer is self:
            _active_printer = None
        return result


# Module-level pointer to whichever StreamPrinter currently owns an open
# Live view — lets emergency_reset_live() (below) recover cleanly even when
# finish() never runs, e.g. a KeyboardInterrupt or uncaught exception
# unwinds out of cli.agent.run() mid-generation, skipping every normal
# return path. Left open, Rich's Live keeps the cursor hidden and stdout
# routed through its own capture, so the NEXT prompt renders invisibly even
# though the REPL is still there and accepting input — this is what made an
# interrupted session look frozen.
_active_printer: "StreamPrinter | None" = None


def emergency_reset_live() -> None:
    """
    Force-close any Live view left open by an interrupted or crashed task.
    Call this from every place that catches an exception/cancellation
    around an agent run, right before control returns to the prompt.
    Safe to call when nothing is open (no-op).
    """
    global _active_printer
    p = _active_printer
    _active_printer = None
    if p is not None and p._live is not None:
        try:
            p._live.__exit__(None, None, None)
        except Exception:
            pass
        p._live = None
        p._started = False
    console.show_cursor(True)


# ── final answer (rich markdown) ─────────────────────────────────────────────

def print_response(text: str):
    """Print the final assistant answer with rich Markdown rendering."""
    console.print()
    console.print("[ai.label]Jarvis[/]")
    console.print(Markdown(text, code_theme="monokai"), width=min(console.width - 4, 100))
    console.print()


# ── file diff ─────────────────────────────────────────────────────────────────

def show_diff(path: str, old: str, new: str):
    diff = list(difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"a/{path}", tofile=f"b/{path}", n=3,
    ))
    if not diff:
        console.print(f"  [dim](no changes to {path})[/]")
        return
    diff_str = "".join(diff[:120])
    console.print(Syntax(diff_str, "diff", theme="monokai", line_numbers=False))


# ── spinner context ───────────────────────────────────────────────────────────

class Thinking:
    """Context manager that shows a spinner while the LLM is being called."""
    def __init__(self, text: str = "thinking…"):
        self._live = Live(
            Spinner("dots", text=f"[dim]{text}[/]"),
            console=console, refresh_per_second=10, transient=True,
        )

    def __enter__(self):
        self._live.__enter__()
        return self

    def __exit__(self, *a):
        self._live.__exit__(*a)


# ── help panel ────────────────────────────────────────────────────────────────

HELP_MD = """
## Commands

| Command | Description |
|---------|-------------|
| `/help` | Show this help |
| `/context` | Show context usage |
| `/clear` | Clear conversation |
| `/reset` | Re-scan codebase |
| `/model NAME` | Switch model |
| `/tokens N` | Set max output tokens |
| `/rounds N` | Set max iterations |
| `/copy` | Copy last response to clipboard |
| `/auto` | Toggle auto-accept for file edits |
| `/exit` `/quit` | Exit |

## Edit confirmation
Every `edit_file`/`write_file` shows a diff (or content preview for a new
file) and asks before writing:
- **y** / Enter — apply this change
- **n** — decline (the model sees this and can try something else)
- **a** — apply this and everything else for the rest of the session

Pass `-y` / `--yes` on the command line to skip confirmation from the start.

## Keyboard
| Key | Action |
|-----|--------|
| **Enter** | Send message |
| **Alt+Enter** | Newline (multiline) |
| **↑ / ↓** | History |
| **Ctrl+C** | Interrupt current task |
| **Ctrl+D** | Exit |

## Shell passthrough
Prefix with `!` to run a command:  `!pytest tests/`

## File mentions
Type `@` then a filename to inject it into context:
- Small files (< 50 % of budget) are injected verbatim
- Large files are compressed by the LLM first
"""

def print_help():
    console.print(Markdown(HELP_MD))
