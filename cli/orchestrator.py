"""
Agent-of-agents orchestration for jarvis-code.

Splits an open-ended request ("find the worst 3 issues and fix them") into
two phases that were previously conflated in one agent call — which tonight's
testing showed is the single worst-performing task shape (fabricated plans,
phantom files, false "success" declarations):

  1. discover()   — a DISCOVERY agent with NO edit_file/write_file in its
                     toolset (in fact, no tools at all: the target file's
                     content is injected directly into the prompt and the
                     model reasons over it as plain text). It cannot
                     fabricate a "fix" because it has no way to apply one —
                     it can only describe findings, and every finding is
                     validated against the real file before being trusted.
  2. orchestrate() — dispatches one independent, precisely-scoped task per
                     validated ticket through the EXISTING, already-hardened
                     cli.agent.run() execution loop, unchanged. Each ticket
                     is the kind of small, single-location task that tonight's
                     testing showed succeeds 70%+ of the time — as opposed to
                     the open-ended request it was carved out of.

Uses qwen2.5-coder-7b-instruct for both phases (see MiniCPM5-2b comparison:
it was slower despite being smaller, due to hidden chain-of-thought eating
its token budget, and did not reliably follow the requested JSON schema).
"""
from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from . import agent as coding_agent
from .ui import console

MAX_TICKETS = 3  # "a few but important" — matches the discovery prompt


@dataclass
class Ticket:
    file: str
    function: str
    problem: str
    suggested_approach: str


_DISCOVERY_SYSTEM = (
    "You are a code-analysis assistant. You will be given the full content of one "
    "Python file. Identify the {n} MOST IMPORTANT issues — not an exhaustive list. "
    "Every issue must be real and concrete, referencing something you can actually "
    "see in the code shown. Do not invent functions, files, or problems that are not "
    "visible in the text below.\n\n"
    "Respond with ONLY a JSON array, no other text, no markdown code fences. "
    "Each item must have exactly these keys:\n"
    '  "function": the exact function name, copied verbatim from a "def " line in the file\n'
    '  "problem": one sentence describing the specific issue\n'
    '  "suggested_approach": one sentence describing how to fix it\n'
    "If you find fewer than {n} real issues, return fewer items. Never pad the list "
    "with generic or fabricated issues just to reach the count."
)


def _extract_json_array(text: str) -> list | None:
    """Parse a JSON array from model output, tolerating markdown code fences
    (observed: the model sometimes wraps the array in ```json ... ``` even
    when told not to)."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    m = re.search(r"(\[.*\])", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    return None


def _validate_ticket(raw: dict, filename: str, file_content: str, def_names: set[str]) -> Ticket | None:
    """
    Groundedness check: reject a ticket outright if its required fields are
    missing/malformed, or if the function it names doesn't actually exist in
    the file — the single guard that stops a hallucinated finding from ever
    reaching the execution phase as a "real" task.
    """
    if not isinstance(raw, dict):
        return None
    function = raw.get("function", "")
    problem = raw.get("problem", "")
    approach = raw.get("suggested_approach", "")
    if not (isinstance(function, str) and isinstance(problem, str) and isinstance(approach, str)):
        return None
    if not function.strip() or not problem.strip():
        return None
    if function.strip() not in def_names:
        console.print(f"  [dim yellow]discarding ticket: function '{function}' not found in {filename}[/]")
        return None
    return Ticket(file=filename, function=function.strip(), problem=problem.strip(),
                  suggested_approach=approach.strip())


async def discover(
    filename: str,
    root: Path,
    *,
    model: str,
    max_tokens: int = 1500,
    max_issues: int = MAX_TICKETS,
) -> list[Ticket]:
    """
    Read `filename` and ask the model (no tools — plain text completion) to
    identify up to `max_issues` real, grounded problems. Returns only tickets
    that pass validation against the actual file content.
    """
    full = (root / filename).resolve()
    if not full.exists():
        console.print(f"  [bold red]discover: {filename} does not exist[/]")
        return []
    content = full.read_text(errors="replace")
    def_names = set(re.findall(r"^def (\w+)", content, re.MULTILINE))
    if not def_names:
        console.print(f"  [dim yellow]discover: no functions found in {filename}[/]")
        return []

    payload = {
        "model": model,
        "temperature": 0.1,
        "frequency_penalty": 0.4, "presence_penalty": 0.2,
        "max_tokens": max_tokens,
        "stream": True,
        "messages": [
            {"role": "system", "content": _DISCOVERY_SYSTEM.format(n=max_issues)},
            {"role": "user", "content": f"File: {filename}\n\n```python\n{content}\n```"},
        ],
    }
    console.print(f"  [dim]discovery agent analysing {filename} ({len(def_names)} functions)…[/]")
    text, _, _ = await coding_agent._stream_llm(payload)
    raw_items = _extract_json_array(text or "")
    if raw_items is None:
        console.print(f"  [bold red]discover: model did not return valid JSON[/]")
        return []

    tickets: list[Ticket] = []
    for raw in raw_items[:max_issues]:
        ticket = _validate_ticket(raw, filename, content, def_names)
        if ticket:
            tickets.append(ticket)
    console.print(f"  [dim green]discovery agent found {len(tickets)} validated issue(s)[/]")
    return tickets


def _ticket_task_text(ticket: Ticket) -> str:
    return (
        f"Fix this specific issue in {ticket.function} (in {ticket.file}): {ticket.problem} "
        f"Suggested approach: {ticket.suggested_approach} "
        f"Only change {ticket.function} — do not modify any other function's behavior. "
        f"The file to edit is: {ticket.file}"
    )


def _py_compile_ok(path: Path) -> bool:
    """True if `path` is not a .py file, or is one that compiles cleanly.
    Belt-and-suspenders check independent of the execution agent's own
    self-report: live testing showed a ticket can leave a file with a
    syntax error while still describing itself as having "changed" it
    successfully, so file_changed alone is not evidence the ticket
    actually succeeded."""
    if path.suffix != ".py" or not path.exists():
        return True
    result = subprocess.run(
        [sys.executable, "-m", "py_compile", str(path)],
        capture_output=True, timeout=15,
    )
    return result.returncode == 0


@dataclass
class TicketOutcome:
    ticket: Ticket
    response: str
    file_changed: bool
    error: str | None = None  # set if the execution agent raised instead of returning
    syntax_ok: bool = True    # False if the file was left uncompilable after this ticket


async def orchestrate(
    filename: str,
    root: Path,
    codebase_ctx: str,
    language: str,
    *,
    model: str,
    max_tokens: int,
    max_rounds: int,
    context_budget: int,
    max_issues: int = MAX_TICKETS,
) -> tuple[list[TicketOutcome], str]:
    """
    Full discover-then-execute pipeline for one file. Returns
    (per-ticket outcomes, human-readable summary). Each ticket runs through
    the existing, unmodified cli.agent.run() execution loop with its own
    fresh conversation — tickets are independent of each other.
    """
    tickets = await discover(filename, root, model=model, max_tokens=max_tokens)
    if not tickets:
        return [], (
            f"Discovery found no validated issues in {filename}. Either the file has no "
            f"significant problems in the functions the model could ground its findings in, "
            f"or the discovery agent's output couldn't be validated — nothing was changed."
        )

    outcomes: list[TicketOutcome] = []
    full_path = (root / filename).resolve()
    for i, ticket in enumerate(tickets, 1):
        console.print(f"\n[bold cyan]── Ticket {i}/{len(tickets)}: {ticket.function} ──[/]")
        console.print(f"  [dim]{ticket.problem}[/]")
        before = full_path.read_text(errors="replace") if full_path.exists() else ""
        conv: list[dict] = []
        try:
            response = await coding_agent.run(
                _ticket_task_text(ticket), codebase_ctx, root, language, conv,
                model=model, max_tokens=max_tokens, max_rounds=max_rounds,
                context_budget=context_budget,
            )
            error = None
        except asyncio.CancelledError:
            raise  # a deliberate user interrupt (Ctrl-C) must still propagate
        except Exception as e:
            # Regression: an exhausted-retry-budget exception (e.g. repeated
            # LM Studio 500s) from one ticket used to propagate all the way
            # up through _maybe_orchestrate and crash the whole CLI process
            # instead of just failing that one ticket. One bad ticket must
            # never take down the rest of the batch.
            console.print(f"  [bold red]ticket {i} execution failed: {e}[/]")
            response, error = "", str(e) or type(e).__name__
        after = full_path.read_text(errors="replace") if full_path.exists() else ""
        syntax_ok = _py_compile_ok(full_path) if error is None else True
        if not syntax_ok:
            console.print(f"  [bold red]ticket {i} left {filename} with a syntax error[/]")
        outcomes.append(TicketOutcome(ticket=ticket, response=response,
                                       file_changed=(before != after), error=error,
                                       syntax_ok=syntax_ok))

    lines = [f"Discovery identified {len(tickets)} issue(s) in {filename}:\n"]
    for i, o in enumerate(outcomes, 1):
        if o.error:
            status = f"⚠ execution error ({o.error})"
        elif not o.syntax_ok:
            status = "⚠ changed but left the file with a SYNTAX ERROR"
        else:
            status = "✓ changed" if o.file_changed else "✗ no change made"
        lines.append(f"{i}. {o.ticket.function} — {status}\n   {o.ticket.problem}")
    return outcomes, "\n".join(lines)
