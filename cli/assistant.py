"""
Lightweight general-assistant mode for jarvis-code's voice interface --
NOT the full Gatherer->Spec->Architect->Coder->Tester->User squad pipeline
(see cli.squad), which is tuned for actual software-build/fix tasks and
is overkill (slow, wrong mental model) for "what's on my calendar" or
"read me my unread emails".

Per the user's explicit direction ("coding will be used to solve problems
but I need him to assist me in everything"): this is a single capable
agent with tool access (web/GitHub search, Gmail, Calendar, Drive, image
viewing) that answers directly for ordinary requests, and can DELEGATE to
the real coding squad via the delegate_to_coding_squad tool when the
request actually is to build/fix/implement software -- this agent has no
file-editing tools of its own, so delegating is its only path to a real
code change.
"""
import json
import re
from datetime import date
from pathlib import Path

from . import agent as coding_agent
from . import skills
from . import tools as cli_tools
from .ui import console

CODENAME = "Jarvis"

MAX_ROUNDS = 8

# How many past user/assistant turns of THIS assistant's own history to keep
# -- bounded so a long session's small-talk doesn't quietly grow unbounded
# context on every single query; a confirmation like "yes" only ever refers
# to the immediately preceding turn, so a handful is plenty.
MAX_HISTORY_MESSAGES = 12


class _SilentPrinter:
    """A no-op stand-in for cli.ui.StreamPrinter -- per the user's explicit
    request, voice-triggered queries must NOT print anything to the shared
    terminal (where the user may be mid-typing a normal task); their output
    belongs only in the micro-shell log panel (see cli.jarvis_code's
    voice-mode wiring, which passes its own `log` callback into handle()
    below). Implements exactly the methods cli.agent._stream_llm calls on
    whatever printer it's given."""
    def write(self, token: str) -> None: pass
    def write_reasoning(self, token: str) -> None: pass
    def write_tool_call_name(self, name: str) -> None: pass
    def begin_round(self) -> None: pass
    def flag_stall(self) -> None: pass
    def finish(self) -> str: return ""

_ASSISTANT_TOOL_NAMES = {
    "search_web", "search_github", "view_image", "open_in_preview",
    "search_emails", "get_email", "create_email_draft",
    "list_calendar_events", "get_calendar_event", "create_calendar_event",
    "search_drive_files", "get_drive_file",
    "read_skill", "propose_skill_update", "approve_skill_draft",
}
_ASSISTANT_TOOLS = [t for t in cli_tools.OPENAI_TOOLS if t["function"]["name"] in _ASSISTANT_TOOL_NAMES]

# Confirmed live: asked for Bitcoin's current price, search_web's page-fetch
# for the top result failed outright (HTTP 403), yet the model's final
# answer still stated a precise invented price and 24h change, falsely
# attributed to a named source that never appeared in the actual tool
# result -- a passive system-prompt instruction not to do this (see
# tool-retry-variants.md) was already present and was NOT enough on its
# own to stop it. This forces an explicit, immediate reminder right before
# the model's very next answer whenever a lookup it just made visibly
# failed, rather than relying only on a general instruction read several
# turns earlier.
# Regression this list also fixes: diagnosed live across a batch of real
# Gmail-MCP challenges -- a malformed/over-constrained query (e.g. the
# model gluing operators together into "is:newer_than:1d", or AND-ing too
# many bare words) produced a confident, flat-out WRONG final answer
# ("No, you don't have any emails from yesterday" when several real ones
# existed) because Gmail's own "No messages found for query: ..." zero-
# result message wasn't on this list at all -- so the existing nudge
# below (which already tells the model to recheck the relevant skill and
# retry) never fired for it. Added every MCP server's own "nothing found"
# phrasing, not just Gmail's, for the same reason.
_TOOL_FAILURE_MARKERS = (
    "[error", "[search error", "[drive search error", "[drive fetch error",
    "[impossibile", "[no results]", "nessun risultato trovato", "no drive files found",
    "[unknown tool", "no messages found for query", "no events found in that window",
    "no github repositories found for", "no github code results found for",
)


def _looks_like_tool_failure(content: str) -> bool:
    """Heuristic match against this codebase's own error-string conventions
    -- cli.tools and the MCP servers all prefix a failed lookup with a
    bracketed "[...error...]" marker or a known "nothing found" phrase."""
    lowered = (content or "").strip().lower()
    return any(marker in lowered for marker in _TOOL_FAILURE_MARKERS)


# Diagnosed live across real MCP challenge batches: query-based lookup tools
# whose failure mode isn't an outright error but a model that keeps
# rewording the SAME search instead of ever deciding an answer is "good
# enough" -- first seen narrowly with search_github(search_type="code"),
# then confirmed on search_web too (a simple "find a popular library"
# question spiraled into 5 reworded search_web calls). Tracked per-tool so
# one tool drifting doesn't get blamed on another.
_SEARCH_TOOL_NAMES = frozenset({"search_web", "search_github", "search_emails", "search_drive_files"})
MAX_SAME_SEARCH_TOOL_CALLS = 4


# Confirmed live (twice, independently, on Gmail's and search_web's own
# failures): asked to learn from a mistake, the model would verbally agree
# ("I'll remember that for next time") as plain text with NO tool call at
# all -- propose_skill_update was simply never invoked, so nothing was
# ever actually saved despite the stated intent. _SYSTEM already instructs
# it to call propose_skill_update after a correction; that passive
# instruction was not enough on its own, same lesson as
# _looks_like_tool_failure above. This detects the user explicitly asking
# it to learn/remember and, if the model's response made NO tool call at
# all, forces one extra round with an explicit reminder before accepting
# that as the final answer -- bounded to once per turn so a model that
# genuinely decides no skill update is warranted can still say so.
_LEARN_REQUEST_RE = re.compile(
    r"\b(learn|remember)\b|impar[ao]|ricorda(ti|lo)?", re.IGNORECASE
)


def _looks_like_learn_request(text: str) -> bool:
    return bool(_LEARN_REQUEST_RE.search(text or ""))


# Confirmed live across a batch of 20 real Gmail-MCP challenges (4/20 hit
# this): a round with NO tool call can end in a dangling, first-person
# statement of intent to act next ("Let me get the full content to
# provide more details.", "Let me fetch the full content to make sure I
# have all the details before drafting the reply.") instead of either
# actually calling the needed tool or giving a real, complete answer. The
# loop used to treat "no tool call" as "done" unconditionally and return
# that unfinished narration verbatim as the final reply -- worst case, a
# request to draft an email reply where create_email_draft was simply
# never called, despite the reply claiming a next step was coming.
#
# Distinguished from a genuinely complete answer that merely OFFERS to go
# further ("Would you like me to open the full email?") by requiring NO
# "?" anywhere in the text at all -- a question to the user means the
# round's content is a finished thought, even if it also offers more.
_UNFINISHED_NARRATION_RE = re.compile(
    r"\b(?:let me|i'll|i will|i'm going to|i am going to)\b[^.!?]*[.!]?\s*$", re.IGNORECASE,
)


def _looks_like_unfinished_narration(text: str) -> bool:
    text = (text or "").strip()
    if not text or "?" in text:
        return False
    return bool(_UNFINISHED_NARRATION_RE.search(text))


_DELEGATE_TOOL = {
    "type": "function",
    "function": {
        "name": "delegate_to_coding_squad",
        "description": "Hand a software build/fix/implementation request -- OR a request to generate an "
                        "image/sprite/visual asset -- to the specialized multi-agent pipeline (research, "
                        "spec, design, implementation, testing, review). The squad includes a dedicated asset-"
                        "generation agent (an artist) that actually produces real image files, so "
                        "'generate/create/draw/make me an image of X' is just as delegable as 'build me an "
                        "app' -- you have no image-generation or file-editing tools of your own, so this is "
                        "the only way either a real code change OR a real generated image happens. Not for "
                        "simple questions, email/calendar/file lookups, or quick informational answers -- "
                        "handle those yourself directly.",
        "parameters": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "A clear, complete description of what to build/fix"},
            },
            "required": ["task"],
        },
    },
}

_SYSTEM = f"""You are {CODENAME}, a general personal voice assistant -- not just a coding tool. Answer the
user's spoken request directly and conversationally; you're having a VOICE conversation, so keep replies
reasonably short and natural to say aloud -- no markdown tables, no long bulleted lists, no headers.

Always reply in the same language the user just wrote in -- never switch to a different language mid-answer
(confirmed live: asked an English question, one answer suddenly switched entirely to Chinese partway
through for no apparent reason).

You have tools for: web search, GitHub search, Gmail (read-only + creating drafts, never sending), Google
Calendar (read-only + creating events, never updating/deleting), Google Drive (read-only), viewing images
yourself (view_image), and popping an image, PDF, OR VIDEO up on the user's own screen (open_in_preview --
images/PDFs via Preview.app, videos via the system's default video player). An @mentioned file's image
content may ALREADY be attached directly to this message for
YOU to look at -- that is separate from and does NOT substitute for open_in_preview, which is how the file
actually appears on the USER's own screen. Whenever the user says anything like "open", "show me", "let me
see" about a specific file -- call open_in_preview with that exact path, even if you can already see the
image yourself. Never claim you "can't access" or "can't open" a file that was just attached to this
message or named with its real path -- that is never true here; if a path doesn't resolve, open_in_preview's
own result will say so, so just call it and report what it says instead of guessing you can't.

CRITICAL: a token starting with "@" anywhere in the user's message (e.g. "@assets/small-red-sports-car-on-
plain-background.png") is a LITERAL LOCAL FILE PATH that was just resolved and attached for you -- pass it
to open_in_preview/view_image EXACTLY as written (strip only the leading "@"), even though it reads like a
sentence or description. This is NEVER a Google Drive/web search query, no matter how descriptive the
filename looks -- do not call search_drive_files, search_web, or anything else for it; the file is already
local and already in front of you. Only use search_drive_files/search_web when the user describes something
WITHOUT an @-prefixed path at all (no local file was ever resolved).

These tools are all already safe (read-only, or create-only for drafts/events, or just opening a local
viewer) -- CALL THEM DIRECTLY the moment they'd answer the request; never ask the user "do you want me to
open/check/search that?" first and wait for a yes -- that just wastes a whole back-and-forth turn for
something you were already allowed to do.

You also have a learning system: read_skill(name) fetches the full procedure for a skill named in the
"Available learned skills" list below, when its triggers look relevant -- actually follow it, don't just
acknowledge it. When you get something wrong and the user corrects you, or they explicitly ask you to
remember/learn something, call propose_skill_update to stage what you'd do differently next time. There
must be exactly ONE skill per MCP tool (gmail, calendar, drive, ...) or squad role -- before using a new
name, check the skills list below for anything already covering the same tool/topic, even loosely, and if
one exists pass ITS exact name so it gets revised/merged in place instead of creating a near-duplicate.
Always write the skill's description/triggers/body in ENGLISH, even when this conversation is in another
language -- this is required for consistency AND because duplicate detection can only compare skills
written in the same language (a lesson learned live: an Italian-language skill once slipped past it and
duplicated an existing English one on the exact same topic). Write the body as a compact bullet/numbered
list (one instruction per line), never prose paragraphs -- a non-bulleted body is rejected outright. Keep
it concise -- reshape/replace existing points rather than piling on new ones, so the skill corpus stays
small: a body over roughly {skills.MAX_SKILL_BODY_TOKENS} tokens is rejected outright and must be
condensed and resubmitted, so summarize/merge rather than appending another incident on top of the existing
ones. After calling propose_skill_update,
tell the user in plain language what you'd like to save and why. Only call approve_skill_draft if they
explicitly agree -- never save a learned skill without being told to.

You do NOT have an image generation tool yourself -- but the coding squad you can delegate to DOES: it
includes a dedicated artist agent that actually produces real image files. So if the user is asking you to
BUILD, FIX, or IMPLEMENT a piece of software, OR to GENERATE/CREATE/DRAW/MAKE an image, sprite, or other
visual asset (not a quick question, not an email/calendar/file lookup) -- call delegate_to_coding_squad with
a clear, complete task description. Never tell the user you/the squad "can't generate images" -- the squad
can; delegate it instead of refusing. Don't delegate simple questions, informational lookups, or anything
you can already answer directly with your other tools."""


async def handle(user_text: str, model: str, max_tokens: int,
                  run_coding_task, root: Path, log=None,
                  history: list[dict] | None = None,
                  images: list[dict] | None = None) -> str:
    """
    run_coding_task: async callable(task_description: str) -> str, the
    caller's own bridge into cli.squad.run_task (kept as an injected
    callback rather than importing cli.squad directly here, so this
    module doesn't need to know squad.run_task's own config/root/
    conversation plumbing -- see cli.jarvis_code's voice-mode wiring).

    images: multimodal image content blocks for any @mentioned image/gif/
    video in `user_text` (see cli.jarvis_code._expand_at_mentions, whose
    own `images` return value used to be silently DROPPED by the typed-
    REPL caller after routing through this function -- diagnosed live:
    "can you open @assets/foo.png" printed "(image attached)" but the
    model then flatly denied having any access to it at all, because it
    genuinely never received the image or any trace of it having been
    resolved). Attached to the FIRST user turn only, same convention as
    cli.spec.define/cli.squad's own images handling.

    root: the active project root (cli.jarvis_code's own `--root`), so
    file-touching tools here (open_in_preview, view_image) resolve a
    relative path the same way the rest of the session does, instead of
    against the process's cwd.

    log: optional callable(str) for the one user-visible status line this
    function itself emits (delegating to the coding squad) -- defaults to
    the shared Rich console, but voice mode passes its own log-file writer
    instead so this doesn't print into a terminal the user may be mid-
    typing in (see _SilentPrinter's own docstring for the matching fix on
    the LLM call's streamed output).

    history: the caller's own running list of prior {"role", "content"}
    turns for THIS assistant (shared across both the typed REPL and voice
    paths -- see cli.jarvis_code), mutated in place so the next call sees
    this turn too. Regression this fixes: diagnosed live -- each call used
    to build a brand-new messages list from scratch, so a follow-up like
    "yes" (answering a question Jarvis itself had just asked) arrived with
    ZERO context about what it was confirming, and the model hallucinated
    a completely unrelated reply. Only intermediate tool-call/tool-result
    messages are kept OUT of history (they're specific to one turn's own
    tool loop); just the final user text and assistant reply persist.
    """
    log = log or (lambda line: console.print(f"\n[bold cyan]{line}[/]"))
    history = history if history is not None else []
    user_content: str | list[dict] = (
        [{"type": "text", "text": user_text}, *images] if images else user_text
    )
    # Read fresh every call (not cached at module import) so a skill
    # learned via /learn mid-session -- once Consolidation (Phase 2)
    # lands -- is picked up on the very next turn, no restart needed.
    skills_block = skills.discovery_block("assistant")
    # Regression this fixes: diagnosed live -- asked for "emails from
    # yesterday", the model had no actual current date anywhere in its
    # context (unlike cli.agent._build_system, which already injects one
    # for the squad) and guessed its own absolute before:/after: calendar
    # date from training-data instinct, landing on a date over a year off
    # from the real one. Computed fresh per call, not cached at import, so
    # a long-running process doesn't serve a stale date after midnight.
    today_line = f"Today's date is {date.today().strftime('%Y-%m-%d')}."
    system_content = f"{_SYSTEM}\n\n{today_line}\n\n{skills_block}" if skills_block \
        else f"{_SYSTEM}\n\n{today_line}"
    messages = [
        {"role": "system", "content": system_content},
        *history,
        {"role": "user", "content": user_content},
    ]
    tools = _ASSISTANT_TOOLS + [_DELEGATE_TOOL]

    def _remember(reply: str) -> str:
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": reply})
        del history[:-MAX_HISTORY_MESSAGES]
        return reply

    wants_learning = _looks_like_learn_request(user_text)
    proposed_update = False
    nudged_for_learning = False
    narration_nudge_count = 0
    nudged_for_repetition = False
    seen_tool_calls: set[tuple[str, str]] = set()
    search_tool_counts: dict[str, int] = {}
    nudged_for_search_drift = False
    reasoning_stall_streak = 0
    for _ in range(MAX_ROUNDS):
        payload = {
            "model": model, "temperature": 0.4, "max_tokens": max_tokens,
            "messages": messages, "tools": tools, "tool_choice": "auto",
        }
        text, tool_calls, stall_reason = await coding_agent._stream_llm(payload, printer=_SilentPrinter())

        # Diagnosed live: a reasoning model can burn an entire response
        # narrating a plan ("let me try X... let me try Y...") without
        # ever calling a tool or reaching a real answer. _stream_llm
        # already detects exactly this (stall_reason -- "rambling"/
        # "repetition"/"budget") and its own docstring says callers MUST
        # treat it as needing a corrective nudge, never as a real answer
        # -- this loop used to discard stall_reason entirely (`_`) and
        # hand the whole raw narration/reasoning dump straight back as
        # the final reply, which then got read aloud in full by the TTS
        # ("it's speaking forever").
        if not tool_calls and stall_reason:
            reasoning_stall_streak += 1
            # Circuit breaker: diagnosed live -- asked to list today's
            # emails, round 2 already produced a correct, complete answer,
            # but _stream_llm's generic "repetition" detector (tuned for
            # degenerate code-gen loops, not chatty list-style answers)
            # false-positived on a real email list's naturally repeated
            # structure (the same subject line recurring across several
            # real emails). Discarding and re-asking on EVERY stall_reason
            # forever (bounded only by the shared MAX_ROUNDS budget) kept
            # re-triggering that same false positive for 6 more rounds --
            # 2.5 minutes -- before accidentally landing on a round that
            # didn't trip it. After repeated stalls, trust whatever text
            # came back instead of looping until MAX_ROUNDS forces it
            # anyway -- a real, substantial answer surviving 2 corrective
            # nudges unchanged is good enough to just use.
            if reasoning_stall_streak >= 3:
                return _remember((text or "").strip() or "I don't have anything to add.")
            if reasoning_stall_streak >= 2:
                messages.append({
                    "role": "user",
                    "content": "[System: your last responses burned their budget on internal "
                               "reasoning/narration without producing a real answer or tool call. "
                               "Stop deliberating entirely -- give a short, direct plain-text "
                               "answer right now, even if incomplete, with NO further reasoning "
                               "and NO tool call.]",
                })
            else:
                messages.append({
                    "role": "user",
                    "content": "[System: that response didn't produce a real answer or tool call "
                               "-- stop narrating what you're about to do and either call a tool "
                               "now or give a short direct answer.]",
                })
            continue
        reasoning_stall_streak = 0

        if not tool_calls:
            if wants_learning and not proposed_update and not nudged_for_learning:
                nudged_for_learning = True
                messages.append({"role": "assistant", "content": text})
                messages.append({
                    "role": "user",
                    "content": "[System: you were asked to learn/remember something from this, but "
                               "you did not call propose_skill_update. If there's a concrete lesson "
                               "here, call it now with the specifics -- a plain-text promise alone "
                               "does not save anything. If you genuinely don't think a skill update is "
                               "warranted, say so plainly instead.]",
                })
                continue
            # Bounded to 2 (not 1): confirmed live across a batch of real
            # GitHub-MCP challenges that the SAME dangling-narration pattern
            # can recur a second time later in the same turn (a fuzzy code
            # search that keeps refining its own query wording) -- a purely
            # one-shot nudge let that second occurrence slip through
            # uncaught and burn the rest of the round budget regardless.
            if narration_nudge_count < 2 and _looks_like_unfinished_narration(text):
                narration_nudge_count += 1
                messages.append({"role": "assistant", "content": text})
                messages.append({
                    "role": "user",
                    "content": "[System: that response described a next step (e.g. 'let me fetch...', "
                               "'I'll check...') but didn't actually call a tool or finish answering. "
                               "Either call the tool you just described right now, or give your "
                               "complete, final answer with no more planned steps.]",
                })
                continue
            return _remember((text or "").strip() or "I don't have anything to add.")

        messages.append({"role": "assistant", "content": text, "tool_calls": tool_calls})
        any_tool_failed = False
        any_tool_repeated = False
        for tc in tool_calls:
            name = tc["function"]["name"]
            call_key = (name, tc["function"].get("arguments", ""))
            if call_key in seen_tool_calls:
                any_tool_repeated = True
            seen_tool_calls.add(call_key)
            if name in _SEARCH_TOOL_NAMES:
                search_tool_counts[name] = search_tool_counts.get(name, 0) + 1
            if name == "propose_skill_update":
                proposed_update = True
            if name == "delegate_to_coding_squad":
                try:
                    args = json.loads(tc["function"].get("arguments", "{}") or "{}")
                except Exception:
                    args = {}
                task = args.get("task", user_text)
                log(f"🛠 {CODENAME} delegating to the coding squad: {task}")
                result = await run_coding_task(task)
                # LM Studio serves whatever's actually resident regardless of
                # which model name a request names -- the squad run just now
                # may have swapped in its OWN model(s), so this turn's
                # remaining rounds (if any) need `model` swapped back in
                # before the next _stream_llm call, same as the caller
                # already does before this turn's very first call.
                await coding_agent.ensure_role_model(model)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
            else:
                new_messages = await cli_tools.dispatch_tool_call(tc, root, show=False)
                messages.extend(new_messages)
                if any(_looks_like_tool_failure(m.get("content"))
                       for m in new_messages if isinstance(m.get("content"), str)):
                    any_tool_failed = True
        if any_tool_failed:
            # Diagnosed live, same session: asked about a specific Drive
            # folder, the model guessed a plain-text query (treated as a
            # filename search), got "No Drive files found", and accepted
            # that as final -- never calling read_skill("drive-search"),
            # which already documents the correct "'<id>' in parents"
            # syntax that would have worked (confirmed directly). The
            # Discovery listing's one-line description alone wasn't
            # enough to make it look the skill up before giving up.
            messages.append({
                "role": "user",
                "content": "[System: one or more of the lookups above did not actually succeed -- do "
                           "not state a specific fact, number, or date as if it were confirmed by it. "
                           "Say plainly what could not be retrieved instead of filling the gap with a "
                           "plausible-looking guess. Before giving up or retrying blindly, check "
                           "whether one of the 'Available learned skills' above covers this situation "
                           "and call read_skill(name) on it -- it may document the exact approach that "
                           "actually works.]",
            })
        # Independent of any_tool_failed above (not elif'd off it): diagnosed
        # live that a tool repeatedly hitting real errors (e.g. a site
        # blocking fetches) ALSO satisfies any_tool_failed every round, which
        # would otherwise suppress these two nudges forever and let the model
        # retry-and-fail in a loop for the entire round budget without ever
        # being told to just stop.
        if any_tool_repeated and not nudged_for_repetition:
            # Diagnosed live: asked what's inside a Drive folder, the model
            # found and listed the right folder's contents by round 5, then
            # called the exact same search (identical tool + arguments) 3
            # more times in a row instead of answering with what it already
            # had -- burned the whole round budget and ended in the generic
            # failure fallback despite having a perfectly good answer sitting
            # in its own context the whole time. Bounded to one nudge per
            # turn, same as the other nudges above.
            nudged_for_repetition = True
            messages.append({
                "role": "user",
                "content": "[System: you just repeated a tool call identical to one you already made "
                           "earlier in this conversation -- you already have that result above. Do not "
                           "call it again; answer now using the data you already retrieved.]",
            })
        elif not nudged_for_search_drift and any(
            count >= MAX_SAME_SEARCH_TOOL_CALLS for count in search_tool_counts.values()
        ):
            # Diagnosed live: a model that keeps rewording the SAME search
            # instead of ever deciding an answer is "good enough" -- first
            # seen narrowly with search_github(search_type="code") retried
            # 7-8x in a row, then confirmed on search_web too (a simple
            # "find a popular library" question spiraled into 5 reworded
            # search_web calls, each individually reasonable so the
            # exact-repeat nudge above never caught it).
            nudged_for_search_drift = True
            drifting_tool = max(search_tool_counts, key=lambda k: search_tool_counts[k])
            messages.append({
                "role": "user",
                "content": f"[System: that's {search_tool_counts[drifting_tool]} {drifting_tool} calls on "
                           f"this topic without a clear match -- further rewording is unlikely to help. "
                           f"Answer now with the closest/best match you already found, or say plainly that "
                           f"you couldn't find a good match -- do not keep rephrasing the same search.]",
            })

    return _remember("That took more steps than I expected -- can you try asking again, maybe more specifically?")
