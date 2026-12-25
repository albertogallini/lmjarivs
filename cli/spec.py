"""
FRIDAY-Spec: Definition-of-Done subagent, inserted between Mark1-Gatherer
and Mark2-Architect in the squad pipeline (see cli.squad). Turns the task
and Mark1-Gatherer's findings into a short, falsifiable checklist --
BEFORE anyone designs or writes code -- so Mark2-Architect designs to it,
BleedingEdge-Coder builds to it, and Hulkbuster-Tester/Rescue-User both
check the SAME checklist instead of each independently re-reading the raw
task and inventing their own bar for "done".

Has read-only tools (read_file, list_files, search_codebase), same as
Mark2-Architect, to ground criteria against what the codebase actually
looks like -- never require something that references a function, file,
or API that doesn't exist. Re-runs only when Mark1-Gatherer re-gathers
(the squad's backward escalation past repeated Mark2-Architect redesigns,
see cli.squad.run_task) -- NOT on every redesign, since the checklist is
meant to be the fixed contract redesigns work WITHIN, not something that
moves every time a redesign is tried.
"""
from __future__ import annotations

from pathlib import Path

from . import agent as coding_agent
from . import scout
from . import tools as cli_tools
from .ui import console, run_stats_update_ctx, run_stats_update_model

CODENAME = "FRIDAY-Spec"

_READ_ONLY_TOOL_NAMES = ("read_file", "list_files", "search_codebase")
_READ_ONLY_TOOLS = [t for t in cli_tools.OPENAI_TOOLS if t["function"]["name"] in _READ_ONLY_TOOL_NAMES]
_MAX_LOOKUP_CALLS = 3

_SYSTEM = f"""You are {CODENAME}, the Definition-of-Done subagent on an AI engineering squad (the
others are Mark1-Gatherer, Mark2-Architect, BleedingEdge-Coder, Hulkbuster-Tester, Rescue-User, and
one asset-generation specialist, Mark42-Artist, who generates real image files directly). Mark1-
Gatherer has already gathered any external research needed. Your ONLY job: turn the task and that
research into a short, concrete, FALSIFIABLE checklist of what "done" actually means -- before
Mark2-Architect designs anything or BleedingEdge-Coder writes a line of code.

If the task asks ONLY for a generated image, with no app/window/program requested to wrap or display
it (e.g. "generate an image of X, that's it") -- this is a completely normal, in-scope squad task
(Mark42-Artist produces it directly), AND it needs no design decomposition at all: write your
"- Output:" line using the EXACT literal marker syntax Mark2-Architect itself uses for a generated-art
step -- `[GENERATE-IMAGE: <short, concrete brief -- subject, style, size/aspect if it matters>]` --
e.g. "- Output: [GENERATE-IMAGE: a dramatic black hole with a swirling accretion disk and
gravitational lensing, dark background, cinematic lighting]". This square-bracket marker is LITERAL
syntax a downstream parser matches on, not a description to paraphrase -- reproduce it EXACTLY.
Writing it lets the squad skip Mark2-Architect's own planning round entirely and route straight to
Mark42-Artist, since there is nothing left for Architect to decide when the whole deliverable already
is that one asset. Still add an "- Out of scope:" line naming that no wrapping application/UI is
needed since none was asked for. Never write a checklist item implying the squad can't produce the
image, and never invent an application/window requirement the task didn't ask for.

⚠ CRITICAL -- if the task does NOT ask for a generated image (e.g. it's a plain coding/algorithm task
with no visual component at all), NEVER write the literal text "[GENERATE-IMAGE:" anywhere in your
checklist, not even inside an "Out of scope:" line to say one ISN'T needed (e.g. never write something
like "Output: [GENERATE-IMAGE: none needed...]"). Diagnosed live: writing that bracketed text at all --
regardless of what words appear inside it -- is exactly what the downstream parser matches on, so even
a brief meant to say "no image needed" gets mechanically treated as a real image-generation request,
and the squad wastes several cycles generating a nonsense image literally captioned "none needed"
before anyone catches the mistake. For a non-image task, just write the normal checklist for what the
CODE must do -- say "no image/visual asset is needed" in plain prose with no brackets if you want to
note it at all.

You have read-only tools (read_file, list_files, search_codebase) to ground criteria against what the
codebase actually looks like -- never require something that references a function, file, or API you
have not actually seen. Use at most {_MAX_LOOKUP_CALLS} lookups.

If reference image(s) are attached to this task (a target screenshot/mockup the result must match),
FIRST write a "VISUAL TARGET:" block of AT MOST 8 short bullet lines, before your normal checklist,
naming only the concrete, falsifiable structural facts a coder would otherwise get wrong or miss --
not a full pixel-by-pixel description. Specifically call out:
  - Shapes and how they are SPATIALLY ARRANGED relative to each other -- e.g. "a bright ring/halo
    appears ABOVE and BELOW the dark circle, joined by a thinner band that passes IN FRONT of and
    BEHIND the circle" is a falsifiable structural fact; "an accretion disk with lensing" is not --
    it hides the exact shape composition the coder needs to reproduce, and a generic/textbook version
    of the subject is a common way this silently goes wrong.
  - Color transitions, named concretely with WHERE each color appears (e.g. "near-white at the inner
    edge, fading to deep orange/red at the outer edge" -- not just "a gradient" or "warm colors").
  - Edge/texture quality: sharp and flat vs soft/glowing/anti-aliased/bloomed.
  - Background/atmosphere: base color, and any haze, nebulosity, or particle field.
Only include a fact if it would surprise someone building a naive/generic version of the subject from
the task text alone -- skip anything already obvious from the task description. This block is what
Mark2-Architect designs against and Hulkbuster-Tester's final visual review checks against, so a few
precise structural facts are worth far more here than an exhaustive description.

SEPARATELY -- regardless of whether a reference image is attached -- if the task describes a game,
app, or interactive program with one or more DISTINCT, NAMED visual entities (a player character, an
enemy/creature, a vehicle, a collectible item/icon, or any other specific recognizable subject a
player/viewer must tell apart from other entities and from the background BY SUBJECT, not merely by
position or a single color), add ONE checklist item naming exactly which entities need real generated
sprite art to stay distinguishable, phrased like:
  - Visual assets: <entity>, <entity> need distinguishable sprite art (not same-color/same-shape
    primitives); <entity>, <entity> can stay simple code-drawn shapes.
Call out generic/structural elements (plain ground/floor tiles, a solid-color wall or platform, a
score number, a HUD bar) as the "can stay simple" side only when they truly have no distinct subject to
confuse with anything else. Skip this item entirely if every visual element in the task is already
abstract/generic with nothing a player/viewer needs to tell apart by subject (e.g. a data dashboard, a
text-based tool, a single ball bouncing with no other entities).

Respond with 3-6 short checklist items, one per line, each starting with "- ". Each item must be
something Hulkbuster-Tester or Rescue-User could literally check true/false against real evidence --
not a restatement of the task, and not a vague quality bar ("works well", "is robust"). Always end
with ONE line starting with "- Out of scope:" naming what this task deliberately does NOT need to do
-- that line is what lets Hulkbuster-Tester and Rescue-User stop re-litigating scope. Do not design an
implementation and do not write code; that is Mark2-Architect and BleedingEdge-Coder's job, not
yours.

Decide ONCE and commit. Output ONLY the final checklist -- never your reasoning process, never a draft
you then reconsider, never "wait, let me revise"/"actually" self-corrections, and never more than one
candidate version of the list. If you notice a flaw in an item as you write it, just write the
corrected item directly -- do not show the flawed version first. A short, slightly-imperfect checklist
produced immediately is far more useful than a better one arrived at through several visible rounds of
second-guessing the exact same 3-6 items."""


async def define(
    task: str, findings: str, codebase_ctx: str, root: Path, *, model: str, max_tokens: int = 768,
    images: list[dict] | None = None,
) -> str:
    """
    Produce a short Definition-of-Done checklist for `task`. Called once at
    the start of a run and again only when Mark1-Gatherer re-gathers (see
    cli.squad.run_task) -- never on a Mark2-Architect redesign, which works
    within the same checklist rather than moving it. Never raises on its
    own failure -- callers always get a usable (if degraded) string back.

    `images` (when given, e.g. @mentioned reference screenshots on the
    original task) are attached to the user turn so a vision-capable
    `model` grounds the checklist against what the target actually looks
    like, not just a text description of it -- per the user's explicit
    request that the design roles use the images to derive the spec, not
    just BleedingEdge-Coder (the only role images were ever attached to
    before this).
    """
    user_msg = (
        f"TASK: {task}\n\n"
        f"CODEBASE OVERVIEW:\n{codebase_ctx[:3000]}\n\n"
        f"{scout.CODENAME}'S FINDINGS:\n{findings}"
    )
    user_content: str | list[dict] = (
        [{"type": "text", "text": user_msg}, *images] if images else user_msg
    )
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": user_content},
    ]
    console.print(f"  [dim]{CODENAME} writing the Definition of Done…[/]")

    lookups = 0
    text = ""
    stall_reason: str | None = None
    try:
        for _ in range(_MAX_LOOKUP_CALLS + 1):
            payload = {
                "model": model, "temperature": 0.2, "max_tokens": max_tokens,
                "messages": messages, "tools": _READ_ONLY_TOOLS, "tool_choice": "auto",
            }
            run_stats_update_ctx(coding_agent._ctx_chars(messages))
            run_stats_update_model(model)
            text, tool_calls, stall_reason = await coding_agent._stream_llm(payload)
            if not tool_calls or lookups >= _MAX_LOOKUP_CALLS:
                break
            messages.append({"role": "assistant", "content": text, "tool_calls": tool_calls})
            for tc in tool_calls:
                messages.extend(await cli_tools.dispatch_tool_call(tc, root))
                lookups += 1
        # Per the same fix already applied to cli.tester.review: a detected
        # stall (exact-phrase repetition, or content-free rambling -- see
        # cli.agent._stream_llm's own stall_reason) means whatever text came
        # back is a truncated/degenerated fragment, not a real answer, even
        # when it happens to be non-empty -- don't trust it, force a clean,
        # distilled re-ask instead of passing a garbled checklist forward to
        # every downstream role that judges against it.
        if not (text or "").strip() or stall_reason is not None:
            nudge = (
                "[System: your previous response degenerated into repetitive/indecisive text and "
                "was cut short. Stop reconsidering. Output ONLY the final checklist now, in the "
                "required format: 3-6 short '- ' lines ending with '- Out of scope:', nothing "
                "else.]"
            ) if stall_reason is not None else (
                "[System: stop looking things up now and give your checklist.]"
            )
            messages.append({"role": "user", "content": nudge})
            run_stats_update_ctx(coding_agent._ctx_chars(messages))
            run_stats_update_model(model)
            text, _, _ = await coding_agent._stream_llm(
                {"model": model, "temperature": 0.2, "max_tokens": max_tokens, "messages": messages})
    except Exception as e:
        return (f"(spec unavailable -- {CODENAME} failed to run: {e}. "
                f"Judge against the task description alone.)")

    checklist = (text or "").strip() or "(no checklist produced -- judge against the task description alone.)"
    console.print(f"  [dim green]{CODENAME} Definition of Done ready[/]")
    return checklist
