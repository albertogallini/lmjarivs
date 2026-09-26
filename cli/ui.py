"""
Terminal UI helpers — Rich + prompt_toolkit components.
"""
from __future__ import annotations
import difflib, textwrap, time as _time
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.syntax import Syntax
from rich.panel import Panel
from rich.text import Text
from rich.live import Live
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
    "ctx_chars": 0, "ctx_budget": 1,
}


def run_stats_start(model: str = "", rounds: int = 0, tokens: int = 0,
                    ctx_chars: int = 0, ctx_budget: int = 1) -> None:
    _stats.update(running=True, start=_time.time(), tools=0,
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
    """

    def __init__(self):
        self._buf = ""
        self._started = False
        self._live: Live | None = None

    def start(self):
        console.print()
        console.print("[ai.label]Jarvis[/]")
        self._live = Live(console=console, refresh_per_second=12, transient=False)
        self._live.__enter__()
        self._started = True

    def write(self, token: str):
        if not self._started:
            self.start()
        self._buf += token
        if self._live:
            self._live.update(Markdown(self._buf, code_theme="monokai"))

    def finish(self) -> str:
        if self._live:
            self._live.update(Markdown(self._buf, code_theme="monokai"))
            self._live.__exit__(None, None, None)
            self._live = None
        self._started = False
        return self._buf

    def reset(self):
        self._buf = ""
        self._started = False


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
| `/exit` `/quit` | Exit |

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
