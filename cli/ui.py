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


def run_stats_reset() -> None:
    """
    Reset ONLY the per-attempt counters (elapsed time, tool count, stall
    count) — leaves model/rounds/tokens/ctx_budget untouched. Used between
    retry iterations of the SAME task (see cli.squad's BleedingEdge-Coder-fix/
    Hulkbuster-Tester-review cascade) so the footer reflects THIS attempt, not
    a cumulative total across every iteration.
    Regression: diagnosed live — a task that took several internal retries
    (each its own crash/reload, its own round budget) showed one single,
    ever-growing "253m 1s / 28 tools" figure, making a normal multi-
    iteration convergence look exactly like one endless stuck loop.
    """
    _stats.update(start=_time.time(), tools=0, stalls=0)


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


def run_stats_update_model(model: str) -> None:
    """
    Called alongside run_stats_update_ctx, once per round, so the footer's
    model name stays current too -- previously set ONCE, in run_stats_start,
    at the very beginning of a whole squad task, and never touched again.

    Regression this fixes: diagnosed live -- a squad run with BleedingEdge-
    Coder routed to its own model (e.g. a separate --coder-model, or an
    externally-managed server via set_endpoint_override) kept showing the
    SQUAD'S DEFAULT model in the footer even while the coder's own,
    different model was the one actually generating -- looking like the
    role-swap never happened, when it had.
    """
    _stats["model"] = model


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


def print_labeled_markdown(label_markup: str, body: str):
    """
    Print a short Rich-markup label (e.g. "[bold red]🧪 Hulkbuster-Tester
    challenges:[/]") followed by `body` rendered as real Markdown rather
    than raw text.

    Regression this fixes: cli.squad's own verdict/feedback prints (a
    model's CHALLENGE/PASS detail, Rescue-User's requested-changes
    feedback) used to embed that text directly in an f-string passed to
    console.print -- Rich only understands its OWN "[style]...[/]"
    markup there, not Markdown syntax, so any "**bold**"/"`code`" the
    model's own text happened to use printed with the literal asterisks/
    backticks still in it. Two discrete print calls (never one combined
    line) because Markdown is a block-level renderable -- it cannot be
    interpolated into the middle of a styled Text the way a plain string
    can.
    """
    console.print(label_markup)
    console.print(Markdown(body))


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
        self._reasoning_printed = False  # has any reasoning token been streamed to real scrollback this round?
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
            # Only the CURRENT, still-incomplete line (since the last
            # newline or forced line-break — see write_reasoning) ever
            # lives here: bounded to roughly one console width, never the
            # whole ever-growing reasoning text, so this stays cheap no
            # matter how long the round runs.
            snippet = self._fit_one_line("💭 ", self._reasoning_buf)
            return Text(f"💭 {snippet}", style="dim italic",
                        no_wrap=True, overflow="ellipsis", end="")
        if self._reasoning_printed:
            # Between lines: the previous line just flushed to real
            # scrollback and nothing is buffered for the next one yet.
            return Text("💭 thinking…", style="dim italic",
                        no_wrap=True, overflow="ellipsis", end="")
        # Regression: diagnosed live -- a slow backend (e.g. a large model
        # on an externally-managed server, see cli.agent.
        # set_endpoint_override) can spend minutes on prompt processing
        # before the FIRST token (content, reasoning, or even a tool-call
        # name) ever arrives. Until now this fell all the way through to
        # blank text, which — with nothing else visibly changing except
        # the footer's small elapsed-time figure — reads as a frozen/stuck
        # session rather than a slow-but-working one. A standing "waiting"
        # line here means SOMETHING is always on screen the moment
        # begin_round() clears the previous round's preview, right up
        # until the first real token replaces it.
        return Text("⏳ waiting for a response…", style="dim",
                    no_wrap=True, overflow="ellipsis", end="")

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
        """
        Stream reasoning ("thinking") as real, permanent terminal
        scrollback -- flushing one discrete console.print() per COMPLETE
        line, not per token.

        Regression this fixes (two iterations deep):
          1. ORIGINAL design: a "thinking" status collapsed the WHOLE
             accumulated reasoning buffer to one tail-truncated line,
             re-joined and re-truncated from scratch on every Live
             refresh (8/sec) -- the user could only ever read the last
             ~100 chars, with everything before that gone the instant it
             updated again, and the repeated whole-buffer reprocessing
             was real work competing for the GIL with the asyncio loop
             noticing Ctrl-C.
          2. FIRST attempted fix: called console.print() once per TOKEN,
             with end="", while the Live view was simultaneously
             redrawing its own region below. Diagnosed live: this is NOT
             a supported usage pattern -- Rich's Live supports occasional
             DISCRETE, newline-terminated prints interleaved with its own
             region (already relied on by show_tool_call/show_tool_result
             and _flush_to_scrollback), but calling it many times a
             second with incomplete, non-newline-terminated fragments
             desynced its cursor bookkeeping and corrupted the terminal
             into a trail of blank "ghost" rows instead of visible text.
          This version only ever calls console.print() for a COMPLETE
          line (ending in "\\n", or forced once the still-incomplete
          fragment has grown past one console width -- so a model that
          never emits an explicit newline in its reasoning still gets
          wrapped into real lines instead of growing a single buffer
          without bound for the whole round). The still-incomplete tail
          lives in self._reasoning_buf, shown live (bounded to ~one
          console width -- see _render_main) until IT, too, completes.
        """
        if not self._started:
            self.start()
        self._reasoning_printed = True
        self._reasoning_buf += token
        wrap_at = max(console.width - 4, 20)
        while True:
            if "\n" in self._reasoning_buf:
                line, self._reasoning_buf = self._reasoning_buf.split("\n", 1)
            elif len(self._reasoning_buf) > wrap_at:
                line, self._reasoning_buf = self._reasoning_buf, ""
            else:
                break
            if line.strip():
                self._live.console.print(Markdown(line), style="dim italic")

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
        Flush the PREVIOUS round's reasoning/content preview to permanent
        scrollback (dim grey — see _flush_to_scrollback) before clearing it
        for the next round, then clear this round's transient preview
        (reasoning/tool-name/content) while keeping the Live — and its
        status footer — open and visible. Call at the start of every new
        LLM call within the same task so a stale "preparing X…"/"💭 …" from
        the PREVIOUS round never lingers, without tearing the Live down and
        recreating it every round (which would make the footer flicker
        away and reappear each time).

        Regression this fixes: a tool-calling round's streamed narration/
        reasoning used to be purely transient — visible live while
        generating, then silently wiped by the NEXT begin_round() with no
        trace left anywhere, so there was no way to scroll back and see
        what the model actually said for any round except the very last
        one (handled separately by finish()). Only the final round (which
        has no subsequent begin_round() call before finish() runs) is
        exempt — that one keeps getting its full-color Markdown render from
        finish(), not a dim duplicate here.
        """
        self._flush_to_scrollback()
        self._content_buf = ""
        self._reasoning_buf = ""
        self._reasoning_printed = False
        self._tool_name = None
        self._stall = False

    def _flush_to_scrollback(self):
        """
        Flush whatever's left of the CURRENT, still-incomplete reasoning
        line (write_reasoning already printed every earlier COMPLETE
        line to real scrollback as it arrived — this just catches the
        trailing fragment that hadn't hit a newline/wrap boundary yet)
        and permanently print this round's buffered FINAL-ANSWER content
        preview in dim grey, above the still-open Live region (Rich's
        Live routes a console.print made while it's active to real
        scrollback, the same mechanism show_tool_call/show_tool_result
        already rely on) — see begin_round()'s docstring for why this
        exists. The content flush is skipped for a round that stalled
        (flag_stall): that buffer is a repetition/rambling artifact, not
        something worth preserving — reasoning already streamed for a
        stalled round stays in scrollback as-is (it can't be
        un-printed), it just gets nothing appended after it.
        """
        if self._live is None:
            return
        if self._reasoning_buf.strip():
            self._live.console.print(Markdown(self._reasoning_buf), style="dim italic")
        self._reasoning_buf = ""
        if self._stall:
            return
        text = self._content_buf.strip()
        if text:
            self._live.console.print(Markdown(text), style="dim")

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
            if self._reasoning_buf.strip():
                self._live.console.print(Markdown(self._reasoning_buf), style="dim italic")
            self._reasoning_buf = ""
            if self._content_buf:
                self._live.update(Markdown(self._content_buf, code_theme="monokai"))
            else:
                # Reasoning-only or tool-call-only FINAL round — this isn't
                # the definitive output, so it doesn't get the full-color
                # Markdown render above. It would otherwise vanish with no
                # trace: unlike every other round, there's no subsequent
                # begin_round() left to flush it to scrollback (see that
                # method's docstring for the general case this mirrors).
                self._flush_to_scrollback()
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
| `/max-cycles N` | Set max full squad cycles before giving up honestly (default 10) |
| `/copy` | Copy last response to clipboard |
| `/auto` | Toggle auto-accept for file edits |
| `/tester` | Toggle the Hulkbuster-Tester/Rescue-User squad review (default: on) |
| `/exit` `/quit` | Exit |

## The Squad
Every task runs through six subagents, each named for an Iron Man suit or AI:
**Mark1-Gatherer** gathers outside information (Google/GitHub) if the task needs it; **FRIDAY-Spec**
turns the task + Gatherer's findings into a short, falsifiable Definition of Done — *before* anyone
designs or writes anything — so the Tester and you both judge the result against the same checklist
instead of each re-reading the raw request; **Mark2-Architect** turns the task + findings + that
Definition of Done + the real codebase into a concrete plan; **BleedingEdge-Coder** implements it (the
actual file edits/commands); **Hulkbuster-Tester** independently re-checks what actually happened —
real file diffs, real test output, the Definition of Done, and (since every role shares one multimodal
model) can look at an image or search the web/GitHub when the evidence alone can't settle a dispute;
**Rescue-User** is you, giving final sign-off against that same checklist (or, headless, an AI
stand-in capped to one round of pushback) — and can paste a screenshot (Ctrl+V) as feedback, captioned
by a small vision model. A challenge or rejection bounces feedback back exactly one stage —
Rescue-User → Hulkbuster-Tester → BleedingEdge-Coder → Mark2-Architect → Mark1-Gatherer (which also
redrafts the Definition of Done) — until both the Tester and the user are satisfied, or the squad
exhausts `--max-cycles` cycles (default 10, `/max-cycles N` to change). When the budget runs out,
Rescue-User gets one final look first (including launching the app for real, for a standalone GUI
script) — approving despite the Tester overrides it, and rejecting WITH feedback earns one bonus round
of cycles to actually act on it, rather than that feedback being discarded. Skipped for plain questions
(nothing to verify) and disableable with `/tester` or `--no-tester`.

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
| **Ctrl+V** | Paste an image from the clipboard (attaches as `@path`) |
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
