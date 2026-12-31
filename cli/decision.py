"""
Intern-Decision: an optional, fast secondary classifier role, consulted by
Hulkbuster-Tester (cli.tester.review) and Rescue-User's headless persona
(cli.user_gate.review_headless) ONLY at the exact points where the
pipeline's own generative review model has already left it with no real
signal and has to fall back to a conservative default -- an unparseable/
truncated verdict, or a CHALLENGE/rejection whose own text carries no
"FOUNDATIONAL VIOLATION" marker (see cli.tester._is_foundational_violation).
See those two modules' own call sites for exactly where and why.

Per the user's own suggestion: Intern-Decision-4B (Shanghai AI Lab,
fine-tuned from Qwen3.5, Apache-2.0, https://github.com/InternLM/
Intern-Decision) is purpose-built for exactly this "classify given evidence
into a small, fixed set of candidate labels" task -- reported ~44ms/call on
an RTX 4090, small enough to run resident ALONGSIDE the squad's own much
larger model without the "only one model resident at a time" contention
cli.squad's whole _ensure_role machinery exists to prevent (see that
module's own docstring) for every OTHER role swap. That is exactly why
this role is configured like Mark42-Artist/the "user" interactive-play
role (see cli.squad._decision_role/_role_base_url) -- its own dedicated,
externally-managed server, reached here by a direct HTTP call, never
through cli.agent._stream_llm's shared, globally-swapped endpoint (which
would otherwise force the SAME one-model-at-a-time teardown/reload this
role exists specifically to avoid).

Works with ANY model served behind a plain OpenAI-chat-completions
endpoint -- a bigger generic instruct model answers the same request too,
just slower; Intern-Decision is a recommended choice for this role, not a
hard dependency the code checks for.

Entirely optional and always best-effort: a caller with no "decision" role
configured never calls anything here at all (see cli.squad._decision_role);
any failure inside classify() below (a dead/misconfigured server, a
response naming none of the given candidates) returns None, and every
caller treats that identically to "not configured" -- the existing
conservative default applies unchanged. Never raises.
"""
from __future__ import annotations

import httpx

CODENAME = "Intern-Decision"

# Shared by cli.tester.review and cli.user_gate.review_headless's own
# ORDINARY ISSUE / FOUNDATIONAL VIOLATION classify() calls. "FOUNDATIONAL
# VIOLATION" is a domain-specific term of art defined at length in this
# squad's own main review prompts (cli.tester._REVIEW_SYSTEM,
# cli.user_gate._AI_PERSONA_SYSTEM) -- without restating that definition
# here, a classifier sees only two bare label strings next to a real
# problem description and has every reason to gravitate toward whichever
# one sounds more serious. Live-diagnosed: Intern-Decision-4B, asked to
# pick between these two labels with NO grounding at all, classified a
# plain missing-sprite rendering bug and a mismatched-failure-description
# nitpick as "FOUNDATIONAL VIOLATION" both times it was consulted in a
# real run -- correctly wired, but miscalibrated into triggering a
# destructive delete-and-restart on ordinary bugs. This constant is the
# fix: give the classifier the SAME distinction the main review model
# already has, every time this specific pair of labels is used.
FOUNDATIONAL_VIOLATION_CRITERIA = (
    "A FOUNDATIONAL VIOLATION means the implementation uses a completely different "
    "approach, structure, or mechanic than what was actually specified -- not a missing "
    "detail, a rendering/display bug, a wrong value, or a mismatch between what was "
    "claimed and what the evidence shows on an otherwise-correct approach. Reserve it for "
    "a genuine wrong-foundation case. Everything else -- including ordinary implementation "
    "bugs, missing or incorrect details, and claims that don't match the evidence -- is an "
    "ORDINARY ISSUE, even when it is a real, serious problem that must still be fixed."
)

_SYSTEM = (
    "You are a fast, precise classifier. Given some evidence and a fixed list of candidate "
    "labels, respond with EXACTLY ONE of the given labels, verbatim, and nothing else -- no "
    "punctuation, no explanation, no extra words."
)

_TIMEOUT = 10  # seconds -- this role's whole appeal is speed; never worth a long wait

# Live-diagnosed: a real challenge run against Intern-Decision-4B served with
# llama-server's default small context window saw 9 of 23 classify() calls
# fail outright with "request exceeds the available context size" (the
# combined evidence + FOUNDATIONAL_VIOLATION_CRITERIA + candidate labels can
# run to several thousand tokens when Tester/Rescue-User's own evidence
# string -- built for a much larger primary review model -- is passed
# through unmodified) -- each one silently returning None and skipping this
# role's whole second-opinion value for that call, with nothing logged since
# that path is deliberately silent-on-failure. Rather than rely on every
# operator sizing their decision-role server's context window generously
# enough (this role's own appeal is being small/fast, so a small context is
# a likely, reasonable default), truncate defensively here: keep the END of
# `evidence`, not the start -- both of this module's call sites append the
# specific, high-signal context (the actual CHALLENGE text, the rejection
# feedback, FOUNDATIONAL_VIOLATION_CRITERIA) AFTER the raw evidence blob, so
# trimming from the front sheds the bulkiest, lowest-marginal-value part
# first while keeping what actually drives the classification.
_MAX_EVIDENCE_CHARS = 4000


def _chat_url(base_url: str) -> str:
    """
    Same "accept either shape" convention as cli.user_gate.play_and_report's
    own chat_url derivation: a bare server root, or an already-complete
    ".../chat/completions" URL (with any prefix, e.g. "/v1/chat/completions").
    """
    stripped = base_url.rstrip("/")
    return stripped if stripped.endswith("/chat/completions") else stripped + "/v1/chat/completions"


async def classify(
    evidence: str, candidates: list[str], *, model: str, base_url: str, max_tokens: int = 16,
) -> str | None:
    """
    Ask `model` (served at `base_url`, see _chat_url) to pick exactly one
    of `candidates` given `evidence`. Returns the FIRST candidate (checked
    in the given order -- lets a caller list the more specific/surprising
    label first when a response could plausibly contain substrings of
    more than one) that appears anywhere in the response, or None if none
    of them do, or the call fails for any reason. Never raises.
    """
    if len(evidence) > _MAX_EVIDENCE_CHARS:
        evidence = "...[earlier evidence truncated]...\n" + evidence[-_MAX_EVIDENCE_CHARS:]
    labels = "\n".join(f"- {c}" for c in candidates)
    payload = {
        "model": model, "temperature": 0.0, "max_tokens": max_tokens,
        # Confirmed live against Intern-Decision-4B (Qwen3.5-based): without this, it burns the
        # WHOLE max_tokens budget on visible "Thinking Process: ..." chain-of-thought narration
        # (same failure mode already diagnosed elsewhere in this codebase for other Qwen3.5/
        # reasoning models -- see cli.user_gate.review_headless's own regression comment) and
        # never reaches an actual answer at all with a budget this small, which defeats the
        # entire point of a FAST classifier. llama.cpp's OpenAI-compatible endpoint honors this
        # for any Qwen3-style chat template; a server/model that doesn't recognize the field
        # simply ignores it.
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": (
                f"{evidence}\n\nCandidate labels (respond with exactly one, verbatim):\n{labels}")},
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.post(_chat_url(base_url), json=payload)
            resp.raise_for_status()
            message = resp.json()["choices"][0]["message"]
            # Belt-and-suspenders on top of the toggle above: a model that still reasons
            # despite it (or doesn't support the toggle at all) leaves `content` empty with the
            # real answer sitting in `reasoning_content` instead -- check both rather than
            # silently treating a reasoning model's empty `content` as "named neither candidate".
            text = message.get("content") or message.get("reasoning_content") or ""
    except Exception:
        return None
    upper = text.upper()
    for c in candidates:
        if c.upper() in upper:
            return c
    return None
