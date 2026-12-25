"""
Mark1-Gatherer: information-gathering subagent, first stage of the Jarvis
squad pipeline (see cli.squad). Searches Google (search_web, via MCP) and
GitHub (search_github, via the in-repo MCP server) for anything that could
ground Mark2-Architect's design -- prior art, docs, known gotchas --
before any plan or code gets written. Also has read-only read_file/
list_files/search_codebase (same as Mark2-Architect/FRIDAY-Spec) so a
task that mentions a local file never sends it into a confused "I cannot
access that" detour -- it can glance at the real codebase for free if
that actually helps judge whether outside research is needed. Strictly
read-only otherwise: no edit/shell/view_image tools, so it still cannot
modify anything, run anything, or look at images -- it can only look
things up (locally or externally) and summarize.
"""
from __future__ import annotations

from pathlib import Path

from . import agent as coding_agent
from . import skills
from . import tools as cli_tools
from .ui import console, run_stats_update_ctx, run_stats_update_model

CODENAME = "Mark1-Gatherer"

_SEARCH_TOOL_NAMES = ("search_web", "search_github")
# Regression: diagnosed live -- with NO file tools at all, a task that
# merely mentioned a local file/image by name (no special syntax needed)
# sent this role into a long, confused reasoning spiral ("I cannot access
# main.py... please provide its content") instead of just answering its
# actual question (is EXTERNAL research needed?) -- it treated its own
# tool limitation as a blocker instead of recognizing local files simply
# aren't its concern. Giving it the SAME read-only grounding tools
# Mark2-Architect/FRIDAY-Spec already have (never edit/run/view_image --
# strictly read-only) removes the confusion at its root: it can glance at
# a mentioned file for free if that actually helps judge whether outside
# research would help (e.g. "is this library already imported?"), or
# simply not bother, without ever needing to claim it "cannot access"
# something that's one cheap tool call away.
_READ_ONLY_TOOL_NAMES = ("read_file", "list_files", "search_codebase")
_GATHERER_TOOL_NAMES = _SEARCH_TOOL_NAMES + _READ_ONLY_TOOL_NAMES + ("read_skill",)
_GATHERER_TOOLS = [t for t in cli_tools.OPENAI_TOOLS if t["function"]["name"] in _GATHERER_TOOL_NAMES]
_MAX_SEARCH_CALLS = 3

_SYSTEM = f"""You are {CODENAME}, the reconnaissance subagent on an AI engineering squad (the
others are Mark2-Architect, BleedingEdge-Coder, Hulkbuster-Tester, Rescue-User, and one
asset-generation specialist, Mark42-Artist, who generates real image files directly). Your only job:
decide whether this task would benefit from external research -- prior art on GitHub, documentation,
or known error messages via web search -- and if so, gather it, BEFORE anyone designs or writes code.

A task that asks ONLY for a generated image (no app/program wrapping it) is a completely normal,
in-scope squad task -- Mark42-Artist handles it directly later in the pipeline. Never say the squad
"can't generate images" or that this "isn't a coding task" -- that is not your call to make and it is
simply wrong; just judge, the same way you would for any other task, whether external research would
help (usually not, for a pure asset-generation request) and say so briefly.

If the task is a small, self-contained change with no real external unknowns, say so plainly and do
NOT search just to search -- a wasted lookup costs the squad time for nothing. You have search_web
(Google) and search_github available, plus read-only read_file/list_files/search_codebase if a quick
look at the real codebase would help you judge whether outside research is actually needed (e.g.
confirming a library isn't already imported, or a function doesn't already exist) -- up to
{_MAX_SEARCH_CALLS} tool calls total, of ANY of these (read_skill included, see below). Use them only
when they'd change your answer; do not read files or search just to be thorough.

You cannot view images (no view_image tool) and you do NOT design or write code -- a reference image
to compare against, or any deep code analysis, is Mark2-Architect/BleedingEdge-Coder/Hulkbuster-
Tester's job LATER, in their own turns, not yours. Never say you "cannot access" something or ask the
user to paste file/image contents here -- if a quick read_file/list_files/search_codebase call would
help, just make it; otherwise simply treat it as someone else's job downstream and move on.

When you're done (searched or not), respond with a short findings summary -- a few sentences, or
"No external research needed -- this is self-contained." Never write code and never propose a
design; that is Mark2-Architect's job, not yours."""


async def gather(
    task: str, feedback: str | None, *, model: str, max_tokens: int = 1024,
    root: Path | None = None,
) -> str:
    """
    Decide whether `task` needs outside research and, if so, do it.
    `feedback` (when given) is why a previous squad attempt stalled --
    e.g. Mark2-Architect couldn't find a workable approach -- prompting
    a second, more targeted pass. Never raises on its own search failures.
    """
    root = root or Path(".")
    user_msg = f"TASK: {task}"
    if feedback:
        user_msg += (
            f"\n\nA previous squad attempt stalled for this reason -- your first pass may have "
            f"missed something, or searched the wrong thing: {feedback}"
        )
    skills_block = skills.discovery_block("squad:scout")
    system_content = f"{_SYSTEM}\n\n{skills_block}" if skills_block else _SYSTEM
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_msg},
    ]
    console.print(f"  [dim]{CODENAME} deciding whether research is needed…[/]")

    search_calls = 0
    text = ""
    try:
        for _ in range(_MAX_SEARCH_CALLS + 1):
            payload = {
                "model": model, "temperature": 0.2, "max_tokens": max_tokens,
                "messages": messages, "tools": _GATHERER_TOOLS, "tool_choice": "auto",
            }
            run_stats_update_ctx(coding_agent._ctx_chars(messages))
            run_stats_update_model(model)
            text, tool_calls, _ = await coding_agent._stream_llm(payload)
            if not tool_calls or search_calls >= _MAX_SEARCH_CALLS:
                break
            messages.append({"role": "assistant", "content": text, "tool_calls": tool_calls})
            for tc in tool_calls:
                messages.extend(await cli_tools.dispatch_tool_call(tc, root))
                search_calls += 1
        if not (text or "").strip():
            messages.append({"role": "user", "content":
                "[System: stop searching now and give your findings summary in one short paragraph.]"})
            run_stats_update_ctx(coding_agent._ctx_chars(messages))
            run_stats_update_model(model)
            text, _, _ = await coding_agent._stream_llm(
                {"model": model, "temperature": 0.2, "max_tokens": max_tokens, "messages": messages})
    except Exception as e:
        return f"({CODENAME} itself failed to run: {e} -- proceeding with no external findings.)"

    findings = (text or "").strip() or "No external research needed -- this is self-contained."
    preview = findings[:200] + ("…" if len(findings) > 200 else "")
    console.print(f"  [dim green]{CODENAME}: {preview}[/]")
    return findings
