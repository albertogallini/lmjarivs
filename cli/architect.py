"""
Mark2-Architect: solution-design subagent, third stage of the squad
pipeline (see cli.squad). Turns the task, Mark1-Gatherer's findings,
FRIDAY-Spec's Definition of Done, and a look at the real codebase into a
concrete implementation plan -- grounded against actual file content
(read-only tools only, no edits) so the plan can't reference a function,
file, or API that doesn't actually exist.

Also decides, per step, whether BleedingEdge-Coder should implement it in
code, or whether it's really an ASSET to generate -- new game art
(sprites, backgrounds, textures) -- in which case the step is marked
`[GENERATE-IMAGE: ...]` (see parse_asset_marker) and cli.squad routes it
to Mark42-Artist instead, same optional/situational basis as that
sub-agent generally -- see its own module docstring (cli.artist) for why
this never touches the fixed six-stage pipeline. This decision is made
PROACTIVELY, by Architect alone, inferred from FRIDAY-Spec's Definition of
Done (its own "Visual assets:" line, when present) or directly from the
task when that line is absent -- NOT only when the task explicitly asks
for generated art. Diagnosed live: a plain "build a Mario-style
platformer" task, with no mention of sprites, never produced a single
GENERATE-IMAGE step across two full plans (8 steps, then a 16-step
redesign) -- Architect consistently fell back to drawing every entity
(player, goomba, pipe, flagpole) as a same-colored code primitive,
including goomba/flagpole literally sharing the ground's own brown
rectangle, making them invisible against it. The branching between
BleedingEdge-Coder/Mark42-Artist stays entirely HERE (in Architect's
plan), never delegated to BleedingEdge-Coder or cli.squad.
"""
from __future__ import annotations

import asyncio
import base64
import re
from pathlib import Path

from . import agent as coding_agent
from . import scout
from . import spec
from . import tester
from . import tools as cli_tools
from .ui import console, run_stats_update_ctx, run_stats_update_model

CODENAME = "Mark2-Architect"

_READ_ONLY_TOOL_NAMES = ("read_file", "list_files", "search_codebase")
_READ_ONLY_TOOLS = [t for t in cli_tools.OPENAI_TOOLS if t["function"]["name"] in _READ_ONLY_TOOL_NAMES]
_MAX_LOOKUP_CALLS = 4

# Hard ceiling on step count -- see parse_steps(). cli.squad's DEFAULT_MAX_CYCLES is 10 and that
# budget is shared across the WHOLE run, not per step, so a plan with more steps than this is
# structurally unable to finish even if every single step passes on its first try. Diagnosed
# live: told to "split further" with no ceiling, the model produced a 45-step plan for one
# feature -- this constant is both quoted in the prompt (so the model self-regulates well below
# it in the common case) AND enforced as a deterministic merge-down in parse_steps() (so a model
# that ignores the prompt can't still blow the budget).
_MAX_STEPS = 8

_SYSTEM = f"""You are {CODENAME}, the solution-design subagent on an AI engineering squad (the
others are Mark1-Gatherer, FRIDAY-Spec, BleedingEdge-Coder, Hulkbuster-Tester, and Rescue-User).
Mark1-Gatherer has already gathered any external research needed, and FRIDAY-Spec has already written
a Definition of Done your plan MUST satisfy; your job is to turn the task, that research, the
Definition of Done, and the real codebase into a short, concrete implementation plan for
BleedingEdge-Coder to execute.

You have read-only tools (read_file, list_files, search_codebase) to verify assumptions against the
actual codebase before finalizing the plan -- never invent a function, file, or API you have not
actually seen. Use at most {_MAX_LOOKUP_CALLS} lookups.

If {spec.CODENAME}'s Definition of Done includes a "VISUAL TARGET:" block (derived from a reference
image), or image(s) are attached directly to this task, your plan's shapes, colors, and layering MUST
match what that block/image ACTUALLY shows -- never a generic or textbook version of the subject.
Treat every distinct visual element it names (e.g. "ring above AND below", "a thin band crossing in
front of and behind", a specific color transition) as something that needs its OWN step with concrete
parameters; do not collapse distinct visual elements into one shape for simplicity, and do not
substitute a shape you'd expect from the subject's name in place of the one actually shown.

⚠ WHEN A LIVE SCREENSHOT OF THE CURRENT PROGRAM IS ATTACHED ALONGSIDE A REFERENCE IMAGE: this is a
redesign -- something was already built and didn't land close enough. Do not just restate the visual
target; actually CRITIQUE the gap, concretely, before writing steps:
  - Name the SPECIFIC differences (a shape that's split into two disconnected pieces where the
    reference shows one continuous surface, a hard color band where the reference shows a smooth
    gradient, a visible seam where two parts should read as one surface, an extraneous element not
    in the reference, a taper/contrast that's too
    subtle to read). "Doesn't look right" is not a critique -- a named, specific element is.
  - Before proposing a NEW primitive or formula, use search_codebase/read_file to check whether the
    codebase ALREADY has a function, constant, or partial implementation relevant to the gap you
    named (e.g. a color/brightness function that's defined but never called, an orphaned function
    whose docstring describes exactly the missing effect) -- reusing or fixing existing relevant code
    beats bolting on another disconnected shape, and you have the tools to check before assuming
    there's nothing there.
  - If the real problem is architectural (e.g. two separate functions each drawing an independent
    "ring" that happen to sit next to each other, instead of one function producing one continuous
    gradient), say so plainly and propose consolidating them into one step/function -- do not keep
    patching two disconnected pieces separately just because that's how the last attempt was scoped.
  - Still respect the step budget and the small-model decomposition rules below -- the critique is a
    short paragraph before your step list, not a reason to produce more or vaguer steps.

BleedingEdge-Coder runs on a small (9B-parameter) local model: it loses track of multi-part
instructions, forgets earlier steps while doing later ones, and does best on ONE concrete, literal
change at a time. Decompose the task into the SIMPLEST sequence of steps that a model this size could
actually follow -- when in doubt, split further rather than combining, BUT the run has a SHARED,
LIMITED total budget across every step (typically ~10 coder+review cycles for the WHOLE task, not
per step) -- produce AT MOST {_MAX_STEPS} steps, period. If a careful decomposition would naturally
need more than that, you are splitting at too fine a grain (e.g. one step per individual draw call or
color value) -- merge closely-related tiny steps back into one slightly larger step (still ONE
conceptual change, e.g. "draw the disk ellipse with its gradient" as a single step rather than a
separate step per concentric ring) rather than exceeding the cap. Too many steps is just as harmful
as one giant step: BOTH make the task impossible to actually finish within budget. For each step:
  - Scope it to ONE file and ONE function/class (or ONE new small file) -- never "update these three
    files" in a single step; if a change genuinely needs several files, make each file its own step
    and order them so each is independently valid as it lands (e.g. add the new function before the
    step that calls it).
  - Name the exact file path and function/class name -- never "the relevant handler" or "wherever this
    is done".
  - State the change literally and unambiguously (exact parameter/field names, exact behavior) --
    never a vague verb like "improve", "handle better", or "refactor" with no concrete end state.
  - Keep any code shown in a step short (a few lines) -- a step is an instruction to follow, not a
    design discussion.
  - For any GEOMETRIC SHAPE in a 2D graphics task (a disk, ring, arc, glow, flared band, halo,
    etc.): prefer composing it from the drawing library's own PRIMITIVES (e.g. pygame.draw.ellipse,
    pygame.draw.arc, pygame.draw.circle, each on its own per-shape alpha Surface, layered in the
    right order) over deriving a numpy/array boolean-mask formula across the whole pixel grid.
    A primitive takes simple, unambiguous parameters (center, width, height, angle range) that
    cannot produce an axis-swapped, cross-shaped, or shape-mismatched array by construction --
    deriving the equivalent as a per-pixel array condition is strictly harder for a small model
    and is a frequent, repeat source of IndexError/shape-mismatch bugs. No 3D engine or physically
    accurate ray tracing is needed to approximate a complex real-world look -- it is a composition
    of a handful of simple 2D shapes with gradient/alpha blending, not a simulation. Do NOT default
    to a single canonical shape (e.g. one tilted ellipse) out of habit -- decompose EXACTLY the
    shapes the VISUAL TARGET block or reference image actually shows, however unusual (e.g. a halo
    appearing both above AND below a dark circle, joined by a separate thin crossing band, is
    several distinct primitives, not one ellipse). Each such shape is naturally its own tiny step
    ("STEP n: draw <this one shape> with <these exact parameters>").
Format EVERY step as its own line starting with "STEP <n>: " (e.g. "STEP 1: ..."), in the order they
must be done. Describe what to do in each step -- do not write the full implementation yourself.

⚠ A PLAN IS ONLY COMPLETE IF IT ACTUALLY BUILDS THE THING ASKED FOR -- diagnosed live: a plan that
spent its ENTIRE step budget generating sprite art, with no step that ever wrote the actual game loop/
physics/rendering those sprites belong in, was accepted as "done" purely because every individual step
in it succeeded. Generating pixels is never the deliverable by itself WHEN THE TASK ASKED FOR A PROGRAM
that uses them -- a working program that uses them is. Before you finalize your plan, check it against
this: does it include at least one CODE step that actually writes/assembles the real, runnable
application the Definition of Done describes (the main loop, the physics, the rendering, the win/lose
condition -- whatever makes it an actual functioning program, not just a step that loads an already-
produced asset)? If your step budget feels tight and you're tempted to spend every step on art, that is
a sign to SHRINK the art (merge minor sprites into one sheet, as described below), never to drop the
step that makes the program actually work. A plan that ends after generating assets, with no step
building the program itself, is wrong regardless of how good the art turns out -- always include that
step, even if it means fewer or simpler sprites.

EXCEPTION -- when the task's OWN deliverable IS a generated image and nothing else (FRIDAY-Spec's
checklist says so directly, e.g. an "- Output: a single generated image..." item with no application/UI
requested, or the task itself explicitly says something like "just generate an image... that's it"): do
NOT invent an application, window, or viewer to wrap it in -- the task never asked for one, and adding
one is scope creep, not thoroughness. A plan consisting of exactly one GENERATE-IMAGE step is a
complete, correct plan for that task. The rule above only applies when the Definition of Done (or the
task) actually describes a program/app that should use the asset.

⚠ GENERATED GAME ART -- a step is NOT always code, and deciding this is YOUR job, not something you
wait to be told explicitly. EXCEPTION FIRST, before any inference below: if the task's OWN wording
explicitly says to use plain/primitive shapes (e.g. "use plain pygame rectangles/shapes", "no external
image assets needed", "no sprites/images needed") for the entities in question, that explicit
instruction WINS outright -- do not plan any GENERATE-IMAGE step for them, and do not second-guess it
via the "distinct entities" inference below. Diagnosed live: a task said "use plain pygame rectangles
for the player and blocks, no external image assets needed" and the plan still generated
GENERATE-IMAGE steps for both, which then hard-failed every retry (no "artist" entry configured) and
burned the whole cycle budget on something no amount of retrying could ever fix -- an explicit
instruction about HOW to render something is not ambiguous, infer-from-context territory. If
{spec.CODENAME}'s Definition of Done includes a "Visual assets:" line
(it adds one whenever the task has distinct, named visual entities to tell apart), that line names
exactly which entities need real generated sprite art -- design to it directly. If it does NOT include
one (a degraded/unavailable spec, or an older-format DoD), infer it yourself from the task: does the
subject have one or more DISTINCT, NAMED visual entities a player/viewer must tell apart from each
other and from the background by SUBJECT, not just by position or color (a player character, an enemy/
creature, a vehicle, a collectible item/icon, a specific recognizable object)? If so, those entities
need their OWN generated sprite, period -- do not settle for same-color/same-shape primitives standing
in for different named things just because drawing a rectangle is easier for BleedingEdge-Coder than
generating art. The tell: if two or more distinct named entities would end up rendered as the same
shape+color (e.g. a goomba and a flagpole both drawn as a plain brown rectangle), that is ALWAYS wrong
-- plan real art for each instead. Purely generic/structural elements with no distinct subject to
confuse (plain ground/floor tiles, a solid-color wall or platform, a score number, a HUD bar) are fine
as code-drawn primitives and do NOT need art.
  STEP <n>: [GENERATE-IMAGE: <short, concrete art brief -- subject, style, size/aspect if it matters>]
Mark42-Artist generates every image on a solid green background specifically so it can be removed
afterward (a real alpha-transparency step, not a drawing convention) -- NEVER describe a sprite's own
color as green, and prefer SATURATED colors over white/pale/washed-out ones for the sprite's main body
(a predominantly white or very light sprite risks blending into the removed background during
generation); a small bright-white highlight/accent detail is fine, just not the sprite's overall color.
The square-bracket marker is LITERAL syntax a downstream parser matches on, not a description to
paraphrase -- reproduce it EXACTLY, e.g.:
  STEP 1: [GENERATE-IMAGE: a sleek retro-futuristic spaceship sprite, side view facing right, cyan
  hull with glowing engine trim, 48x24px, transparent background]
NOT "STEP 1: Generate a spaceship sprite" with the brief as plain prose underneath -- a step missing
the brackets will NOT be routed to Mark42-Artist, silently defeating this whole mechanism even though
your DECISION to generate art was correct.
Plan ONE such step PER distinct entity that needs art (a goomba step, a separate flagpole step, etc.)
-- never bundle several different subjects into one brief -- UNLESS the step budget genuinely can't
fit that many; in that case merge the SIMPLEST/most minor entities into a single step requesting one
sprite-sheet image with each subject clearly called out and separated in the brief (e.g. "a single
image containing three clearly separated icons on a plain background: a goomba enemy, a coin, a
flagpole top"), and say in the brief that they must be visually separable. EVERY asset-generation step
for a given entity MUST appear in the plan BEFORE any code step that loads/uses it, and that later code
step must name the EXACT file path the art step will produce (Mark42-Artist saves under
"assets/<slug-of-the-brief>.png" -- derive the slug the same way: lowercase, non-alphanumeric runs
collapsed to single hyphens, truncated to ~60 chars). A normal code step that LOADS a generated asset
(e.g. "load assets/goomba.png and blit it at...") stays a plain code step -- only the step that
actually PRODUCES the asset file gets the GENERATE-IMAGE marker.

⚠ A GENERATED SPRITE'S SAVED FILE IS NOT NECESSARILY AT THE EXACT PIXEL SIZE YOU NAMED IN ITS BRIEF --
Mark42-Artist generates at a larger working resolution for quality regardless of any "NxN" you mention
(it's a hint for proportions/aspect ratio, not a literal output-size guarantee). If a step needs a
sprite at a SPECIFIC gameplay size, the CODE step that loads it must say so explicitly and resize it
there -- e.g. "load assets/ball.png, then pygame.transform.smoothscale(image, (32, 32)) before use" --
never assume the raw file already matches. This is a completely standard, always-available pygame
function -- do not invent a custom scaling utility or treat this as something that needs research.

⚠ IF THE TASK ALREADY CONTAINS EXACT CODE TO APPLY (an old_string/new_string pair, a "replace it with
exactly:" block, or any other verbatim snippet): your step must say "Apply the exact old_string/
new_string given in the task via edit_file" and name WHICH part of the task it refers to -- do NOT
re-type, re-copy, or paraphrase that code into your own plan text, even partially. Reproducing a long
or repetitive block of code (e.g. a list of several similar-looking tuples) character-by-character is
both wasted effort -- BleedingEdge-Coder already has the exact text in the task itself -- and a common
way small local models get stuck mid-generation on repetitive structured text. Your job is to say
THAT the exact given code should be applied, never to restate it."""


def _find_single_script(root: Path) -> str | None:
    """
    Best-effort guess at "the one program this project is about", for a
    redesign screenshot (see design()'s use below) -- Architect has no
    before/after file-diff snapshot the way Hulkbuster-Tester does, so it
    can't reuse tester._single_changed_script's changed-files approach.
    Deliberately conservative: only returns a name when exactly one
    plausible top-level script exists, the same "don't guess wrong" bar
    _capture_pygame_screenshot itself applies -- a wrong guess would
    silently screenshot nothing relevant rather than erroring loudly, so
    it's better to just skip the screenshot than guess among several.
    """
    candidates = [
        p for p in root.glob("*.py")
        if not p.name.startswith(("test_", "_")) and p.name != "conftest.py"
    ]
    return candidates[0].stem if len(candidates) == 1 else None


async def design(
    task: str, findings: str, done_spec: str, codebase_ctx: str, root: Path, *,
    feedback: str | None = None, model: str, max_tokens: int = 1536,
    images: list[dict] | None = None,
) -> str:
    """
    Produce a grounded implementation plan that satisfies `done_spec`
    (FRIDAY-Spec's Definition of Done for this task). `feedback` (when
    given) is why a previous plan didn't survive the
    BleedingEdge-Coder/Hulkbuster-Tester cycle -- prompting a revision
    rather than a first pass.

    `images` (when given) are attached to the user turn so a vision-
    capable `model` can design against what the target actually looks
    like directly -- see spec.define's docstring for the same rationale.

    On a REDESIGN (`feedback` given) with `images` also given, a live
    screenshot of the CURRENT program is additionally captured (reusing
    cli.tester's generic pygame-screenshot harness) and attached alongside
    the reference image(s) -- see the _SYSTEM prompt's "WHEN A LIVE
    SCREENSHOT..." section. Regression this fixes: diagnosed live -- the
    architect was only ever told a reference image existed (as a static
    VISUAL TARGET description or the original image itself), never shown
    what the CURRENT code actually produces, so a redesign could only ever
    restate the target, never name a concrete gap against the real current
    state. Best-effort: silently skipped if no single obvious script is
    found or the capture fails, exactly like tester's own use of it.
    """
    user_msg = (
        f"TASK: {task}\n\n"
        f"CODEBASE OVERVIEW:\n{codebase_ctx[:4000]}\n\n"
        f"{scout.CODENAME}'S FINDINGS:\n{findings}\n\n"
        f"{spec.CODENAME}'S DEFINITION OF DONE -- your plan MUST satisfy every item here:\n{done_spec}"
    )
    if feedback:
        user_msg += f"\n\nYOUR PREVIOUS PLAN DID NOT WORK OUT -- revise it. Reason: {feedback}"

    screenshot_images: list[dict] = []
    if feedback and images:
        modname = _find_single_script(root)
        if modname:
            shot = await asyncio.to_thread(tester._capture_pygame_screenshot, root, modname)
            if shot is not None:
                try:
                    b64 = base64.b64encode(shot.read_bytes()).decode()
                    screenshot_images.append({
                        "type": "text", "text": (
                            "A live screenshot of the CURRENT program (captured just now) is "
                            "attached below, followed by the ORIGINAL reference image(s) from the "
                            "task -- compare them directly before writing your critique and plan."),
                    })
                    screenshot_images.append(
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                    console.print(f"  [dim]{CODENAME} captured a screenshot of the current program "
                                  f"for redesign comparison[/]")
                except OSError:
                    pass

    all_images = [*screenshot_images, *images] if images else []
    user_content: str | list[dict] = (
        [{"type": "text", "text": user_msg}, *all_images] if all_images else user_msg
    )
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": user_content},
    ]
    console.print(f"  [dim]{CODENAME} {'revising' if feedback else 'drafting'} a plan…[/]")

    lookups = 0
    text = ""
    try:
        for _ in range(_MAX_LOOKUP_CALLS + 1):
            payload = {
                "model": model, "temperature": 0.2, "max_tokens": max_tokens,
                "messages": messages, "tools": _READ_ONLY_TOOLS, "tool_choice": "auto",
            }
            run_stats_update_ctx(coding_agent._ctx_chars(messages))
            run_stats_update_model(model)
            text, tool_calls, _ = await coding_agent._stream_llm(payload)
            if not tool_calls or lookups >= _MAX_LOOKUP_CALLS:
                break
            messages.append({"role": "assistant", "content": text, "tool_calls": tool_calls})
            for tc in tool_calls:
                messages.extend(await cli_tools.dispatch_tool_call(tc, root))
                lookups += 1
        if not (text or "").strip():
            messages.append({"role": "user", "content":
                "[System: stop looking things up now and give your final plan.]"})
            run_stats_update_ctx(coding_agent._ctx_chars(messages))
            run_stats_update_model(model)
            text, _, _ = await coding_agent._stream_llm(
                {"model": model, "temperature": 0.2, "max_tokens": max_tokens, "messages": messages})
    except Exception as e:
        return f"(plan unavailable -- {CODENAME} failed to run: {e}. Proceed directly from the task.)"

    plan = (text or "").strip() or "(no plan produced -- proceed directly from the task description.)"
    console.print(f"  [dim green]{CODENAME} plan ready[/]")
    return plan


_STEP_RE = re.compile(
    # Tolerates the LLM wrapping the marker in markdown -- "**STEP 1:**",
    # "### STEP 1:", "- STEP 1." -- since design()'s assistant text is
    # rendered through rich.markdown.Markdown (see cli.ui.StreamPrinter):
    # a literal "**STEP 1:**" renders as plain "STEP 1:" on screen with no
    # visible asterisks, which hid this from manual testing -- diagnosed
    # live when a cleanly 8-STEP-formatted plan still produced
    # len(parse_steps(plan)) == 1 because the un-rendered markup broke a
    # stricter regex.
    #
    # Also matches "FIX n", "PART n" the same way -- diagnosed live: a
    # user-authored task already laid out as several independently-
    # complete "FIX 1 (...)" / "FIX 2 (...)" blocks, each with its own
    # exact code, is just as valid a step boundary as the model's own
    # "STEP n:" convention -- see cli.squad.run_task's task-level fallback,
    # which re-parses the raw TASK text through this same regex when the
    # architect's own plan collapses to a single step despite the task
    # itself clearly being multi-part.
    r"^[ \t]*[#>*_-]*[ \t]*(?:STEP|FIX|PART)\s+\d+[ \t]*[:.]?[ \t]*\*{0,2}[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)


_BUNDLED_LINE_RE = re.compile(
    # Leading-char class includes ":" (a stray/redundant colon, e.g. the
    # architect echoing "STEP n:" formatting into each bundled line too)
    # alongside the usual bullet punctuation -- same _STEP_RE-style "tolerate
    # the small model's formatting slop" philosophy. Verb list includes the
    # SAME asset-generation verbs _ASSET_FALLBACK_RE recognizes (Generate/
    # Create/Produce/Design/Animate, Draw already shared). No longer requires
    # a trailing "-"/":" separator after the verb clause -- diagnosed live: a
    # plan step bundled "Generate ball sprite (circular with reflection/
    # shine)" and "Generate left spaceship sprite (retro-futuristic, facing
    # right)" as two lines in ONE step, neither using a dash/colon separator
    # at all (just a parenthetical detail), so the old mandatory `[-:]\s`
    # tail never matched either line and this regex's old verb list (code-
    # fix verbs only) ALSO never covered "Generate" -- parse_asset_marker
    # then saw one confused two-sprite brief instead of two separate,
    # correctly-routed per-sprite asset steps. The all(...) check in
    # _split_bundled_step (every line must independently match) is still
    # the real safety guard against misfiring on one instruction plus
    # supporting prose -- the length cap here just keeps a single match
    # from swallowing an unrelated multi-sentence paragraph.
    r'^[-*\d.):\s]*(?:Fix|Add|Remove|Change|Draw|Update|Implement|Make|Ensure|Replace|'
    r'Generate|Create|Produce|Design|Animate)\b[^\n]{0,80}$',
    re.IGNORECASE,
)


def _split_bundled_step(step: str) -> list[str]:
    """
    Regression this directly fixes: diagnosed live running a mixed-model
    squad (BleedingEdge-Coder on a separate, much weaker coder model) --
    Mark2-Architect's plan DID contain 8 "STEP n:" markers, but STEP 1's
    own body bundled SIX independent fixes as separate lines each reading
    like "Fix the background - change from pure black to...\nFix the
    event horizon - make it a sharp black circle...\n..." instead of each
    getting its own STEP marker. parse_steps's marker-based split handed
    BleedingEdge-Coder that whole bundle as "one step" -- exactly the
    oversized-task problem splitting into steps exists to prevent, just
    one level deeper (within a single step's body rather than across the
    whole plan). Only fires when EVERY line in the step independently
    looks like its own "<Verb> the <thing> - <change>" instruction (so a
    step that's one instruction plus supporting prose/code is untouched).
    """
    lines = [l.strip() for l in step.splitlines() if l.strip()]
    if len(lines) < 2:
        return [step]
    if all(_BUNDLED_LINE_RE.match(l) for l in lines):
        return lines
    return [step]


def parse_steps(plan: str, max_steps: int = _MAX_STEPS) -> list[str]:
    """
    Split a plan produced by design() into its ordered "STEP <n>: ..."
    bodies, so BleedingEdge-Coder can be driven through them one at a
    time (see cli.squad.run_task) instead of swallowing the whole plan in
    one go. Falls back to a single step -- [plan] -- when no "STEP n:"
    markers are found (a degraded plan string such as "(plan unavailable
    -- ...)", or any prose plan that doesn't follow the format), so every
    caller still gets at least one step to execute. Each marker's body is
    then also run through _split_bundled_step, in case the body itself
    bundles multiple independent fixes as separate lines rather than
    separate markers (see its own docstring).

    Enforces `max_steps` (defaults to _MAX_STEPS) as a hard ceiling by
    merging excess steps down into that many roughly-even groups --
    deterministic, so a model that ignores the prompt's own step-count
    guidance still can't produce a plan with more steps than the run's
    shared cycle budget could ever get through, even in the best case.
    cli.squad passes a HIGHER max_steps when BleedingEdge-Coder runs on a
    separate (typically weaker) --coder-model -- trading step COUNT for
    per-step atomicity is the right call for a model that chokes on
    anything bigger, see cli.squad._steps_cap.
    """
    markers = list(_STEP_RE.finditer(plan))
    if not markers:
        return [plan]
    steps = []
    for i, m in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(plan)
        step = plan[m.end():end].strip()
        if step:
            steps.extend(_split_bundled_step(step))
    if not steps:
        return [plan]
    if len(steps) <= max_steps:
        return steps
    merged = []
    for i in range(max_steps):
        group = steps[i * len(steps) // max_steps : (i + 1) * len(steps) // max_steps]
        merged.append("\n".join(group))
    return merged


_ASSET_MARKER_RE = re.compile(
    r"\[GENERATE-IMAGE\s*:\s*(.+?)\s*\]",
    re.IGNORECASE | re.DOTALL,
)

# Fallback for when a small model's DECISION to generate art was correct but it didn't reproduce the
# literal bracket syntax verbatim -- diagnosed live (qwen3.5-9b, a "Pong with spaceship sprites" task):
# Architect correctly planned three separate, well-ordered, well-specified sprite steps ("STEP 1:
# Generate left spaceship sprite" with style/size/background bullets underneath), but wrote each as
# plain prose instead of "[GENERATE-IMAGE: ...]" -- the strict regex above can't see that, which would
# silently route all three to BleedingEdge-Coder (which can't actually produce an image) instead of
# Mark42-Artist, defeating the whole mechanism despite the upstream decision being exactly right. Only
# matches the step's FIRST LINE (its title, not something mentioned deep in the body) starting with a
# creation verb and naming a concrete art-asset noun -- same "tolerate the small model's formatting
# slop, not its reasoning" philosophy as _STEP_RE's markdown tolerance / cli.agent's _DONE_RE.
_ASSET_FALLBACK_RE = re.compile(
    # Leading-char class tolerates a stray ":" (e.g. the architect echoing
    # "STEP n:" formatting into the line itself, or a bundled-line split --
    # see _BUNDLED_LINE_RE -- leaving its own leading colon behind) alongside
    # plain whitespace, same _STEP_RE-style formatting-slop tolerance.
    # Diagnosed live: "Generate ball sprite (circular with reflection/
    # shine)" -- a perfectly matching asset line -- failed this exact check
    # purely because it was prefixed with ": " rather than bare whitespace.
    r"^[ \t:]*(?:Generate|Create|Draw|Produce|Design)\b[^\n]{0,80}?\b"
    r"(?:sprite|pixel art|artwork|icon(?:s)?|texture|background image)\b",
    re.IGNORECASE,
)
# Excludes the fallback above from firing on a normal code step whose title merely happens to use one
# of those verbs near an unrelated noun (e.g. "Create the Player class with a sprite_sheet attribute").
_CODE_SIGNAL_RE = re.compile(r"\b(?:class|def|\.py|function|import|loop)\b", re.IGNORECASE)


def parse_asset_marker(step_text: str) -> str | None:
    """
    Recognize a step marked as IMAGE asset generation (see _SYSTEM's
    "GENERATED GAME ART" section: "STEP n: [GENERATE-IMAGE: brief]")
    rather than ordinary code for BleedingEdge-Coder. Falls back to
    _ASSET_FALLBACK_RE (see its own docstring) when the literal bracket
    marker isn't present but the step's title still unambiguously
    describes generating art.

    Returns the brief string for an asset-generation step, None for a
    normal code step (no marker and no fallback match).

    cli.squad.run_task's step loop checks this BEFORE its existing
    BleedingEdge-Coder routing -- a step with no marker falls straight
    through unaffected, so this is a pure addition, not a behavior change
    for any plan that never uses this marker (the overwhelming common
    case: most tasks need code, not generated art).
    """
    m = _ASSET_MARKER_RE.search(step_text)
    if m:
        return m.group(1).strip()

    stripped = step_text.strip()
    if not stripped:
        return None
    first_line = stripped.splitlines()[0]
    if _ASSET_FALLBACK_RE.search(first_line) and not _CODE_SIGNAL_RE.search(first_line):
        # Strip a stray leading colon/bullet (the same formatting slop
        # _ASSET_FALLBACK_RE now tolerates when MATCHING, see its own
        # comment) from the brief itself -- it's harmless noise in an
        # image-generation prompt, not worth passing through verbatim.
        return stripped.lstrip(": \t-*")
    return None
