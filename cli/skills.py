"""
Shared skill-file storage for Jarvis's cross-session learning system.

Design (agreed with the user, mirroring the same Discovery/Activation/
Execution/Consolidation cycle this very coding environment's own skill
system uses): skills are small Markdown files with a frontmatter header,
stored under ~/.jarvis/skills/ (user-level, not per-repo, so they persist
across whatever project jarvis-code happens to be pointed at).

Phase 1 (this module) implements only:
  - Discovery: discovery_block() -- a cheap, every-turn listing of name +
    description + triggers for every skill, filtered by who it applies to.
  - Activation: read_skill() -- the full procedure body, fetched on demand
    via a tool call once a skill looks relevant.

There is deliberately no separately-maintained "INDEX.md": discovery_block
scans each skill file's own frontmatter directly, so the Discovery listing
can never drift out of sync with what read_skill() would actually return
for that name -- a real risk a hand-maintained index would reintroduce.

Phase 2 adds Consolidation:
  - propose_skill_update() writes a draft to drafts/<name>.md -- NEVER
    the live skill file directly -- stamping version/updated_at/
    source_failure, and refuses (pointing at the existing skill instead)
    when the proposed name/description/triggers wording heavily overlaps
    an existing, differently-named skill, to resist duplicate/conflicting
    skills accumulating.
  - approve_skill_draft() is the only thing that promotes a draft to
    live, and only ever runs on an explicit user "yes" -- consolidation
    is never blind.

Per the user's explicit policy: there must be exactly ONE skill per MCP
tool (gmail, calendar, drive, ...) or squad role, always written in
English regardless of what language the conversation itself is in --
diagnosed live, a skill proposed in Italian ("email-reading-attention")
slipped past the old triggers-only overlap check and duplicated an
existing English skill ("gmail-search") that already covered the same
lesson, because the two shared no literal trigger words at all. The
overlap check below is a same-language backstop only; the English-only
instruction (enforced in the callers' own prompts, e.g. cli.assistant's
_SYSTEM) is what actually prevents this from recurring, by keeping every
skill's wording in the one language this check can compare.
"""
from __future__ import annotations
import re
from datetime import date
from pathlib import Path

SKILLS_ROOT = Path.home() / ".jarvis" / "skills"

# Per the user's explicit policy ("reshape, meaning try to keep the number
# of tokens low" -- then explicitly tightened to a hard per-skill budget,
# written as bullet points, because an unbounded or prose-heavy skill
# degrades UX too much once injected): a skill body is injected in full
# every time it's activated, forever, so verbosity is a permanent,
# per-activation cost, not a one-time one.
#
# There's no single tokenizer wired in here -- different roles/models each
# have their own -- so token count is approximated at ~4 chars/token, the
# standard rough estimate for English text. Good enough to catch real
# bloat; not meant to be exact.
MAX_SKILL_BODY_TOKENS = 640

_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*]|\d+\.)\s+\S")


def _approx_token_count(text: str) -> int:
    """Rough, model-agnostic token estimate (~4 chars/token for English)."""
    return len(text) // 4


def _is_bulleted(body: str) -> bool:
    """True when `body` reads as a compact bullet/numbered list rather
    than prose paragraphs. Heading lines ('#...') and blank lines are
    ignored either way; an empty body (no content lines at all) counts as
    compliant, since there's nothing to reject on format grounds."""
    content_lines = [
        line for line in body.strip().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not content_lines:
        return True
    bulleted = sum(1 for line in content_lines if _BULLET_LINE_RE.match(line))
    return bulleted / len(content_lines) >= 0.6


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """Split a skill file into (frontmatter dict, body). Frontmatter is a
    plain '---\\nkey: value\\n...\\n---' block at the very top -- no YAML
    dependency, just enough structure for name/description/triggers/
    applies_to/version/updated_at/source_failure. A file with no
    frontmatter block is treated as pure body with empty metadata."""
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    _, fm_text, body = parts
    meta: dict = {}
    for line in fm_text.strip().splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body.lstrip("\n")


def _iter_skill_files(root: Path):
    """All skill .md files under `root`, recursively (so squad/-scoped
    skills are included), excluding drafts/ (Consolidation staging --
    never a live, dispatchable skill until promoted out of it)."""
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*.md")):
        if "drafts" in path.relative_to(root).parts[:-1]:
            continue
        yield path


def discovery_block(applies_to: str, root: Path | None = None) -> str:
    """Cheap, every-turn listing: name + description + triggers only, for
    every skill whose frontmatter 'applies_to' (comma-separated) includes
    `applies_to` or the wildcard 'all' -- a skill with no 'applies_to' at
    all is treated as universal too, same as 'all'. Returns "" when no
    skill qualifies, so callers can unconditionally append this to a
    system prompt with no special-casing for an empty skill set.

    Read read_skill(name) for the full procedure once a trigger looks
    relevant -- the body is never injected here, by design (that's the
    whole point of keeping Discovery cheap regardless of corpus size)."""
    root = root or SKILLS_ROOT
    entries = []
    for path in _iter_skill_files(root):
        meta, _ = _parse_frontmatter(path.read_text())
        name = meta.get("name") or path.stem
        raw_scopes = meta.get("applies_to", "")
        scopes = {s.strip() for s in raw_scopes.split(",") if s.strip()}
        if scopes and applies_to not in scopes and "all" not in scopes:
            continue
        description = meta.get("description", "")
        triggers = meta.get("triggers", "")
        entries.append(f"- {name}: {description} (triggers: {triggers})")
    if not entries:
        return ""
    return (
        "Available learned skills (call read_skill(name) for the full procedure before "
        "acting on one that looks relevant):\n" + "\n".join(entries)
    )


def read_skill(name: str, root: Path | None = None) -> str:
    """Full procedure body of skill `name` -- the Activation-phase tool.
    Matched against the frontmatter 'name' field, falling back to the
    file's own stem. Returns a bracketed error string (same convention as
    cli.tools' other tool implementations) if nothing matches, rather than
    raising -- a wrong/stale skill name from the model is a normal,
    recoverable case, not an exceptional one."""
    root = root or SKILLS_ROOT
    for path in _iter_skill_files(root):
        meta, body = _parse_frontmatter(path.read_text())
        if meta.get("name", path.stem) == name or path.stem == name:
            return body.strip()
    return f"[no skill named {name!r} found]"


def _find_live_skill(name: str, root: Path) -> tuple[Path | None, dict]:
    for path in _iter_skill_files(root):
        meta, _ = _parse_frontmatter(path.read_text())
        if meta.get("name", path.stem) == name:
            return path, meta
    return None, {}


_WORD_RE = re.compile(r"[a-zA-Z]+")

# Generic/structural words every skill's name or description tends to
# share regardless of topic ("does", "skill", "this", ...) -- diagnosed
# live via this module's own test suite: two genuinely distinct test
# skills named "a-skill"/"b-skill" with descriptions "Does A"/"Does B"
# were flagged as near-duplicates purely because "does" and "skill" are
# common structural filler, not shared subject matter. Excluding these
# keeps the overlap check comparing actual topic words.
_STOPWORDS = {
    "the", "a", "an", "is", "are", "and", "or", "for", "to", "of", "with",
    "this", "that", "from", "on", "in", "when", "not", "does", "skill",
    "skills", "about", "your", "you", "it", "its", "be", "as", "at", "by",
}


def _word_bag(*texts: str) -> set[str]:
    """Lowercase alphabetic content words (3+ letters, stopwords excluded)
    across all `texts` combined -- used to catch an overlapping skill even
    when it was only detected via its description, not its triggers field.
    Deliberately crude (no stemming/translation) -- this is a cheap
    same-language backstop, not a substitute for the English-only policy
    below, which is what actually prevents the cross-language
    near-duplicates this backstop can't see."""
    words: set[str] = set()
    for text in texts:
        words |= {w.lower() for w in _WORD_RE.findall(text or "")
                  if len(w) >= 3 and w.lower() not in _STOPWORDS}
    return words


def propose_skill_update(name: str, description: str, triggers: str, applies_to: str,
                          body: str, source_failure: str, root: Path | None = None) -> str:
    """Consolidation, step 1: stage a new or revised skill as a draft --
    NEVER written to a live, dispatchable path directly. Refuses (instead
    of silently creating a near-duplicate) when `name` doesn't match any
    existing skill but its combined name/description/triggers wording
    heavily overlaps one that already exists under a different name --
    the caller should update that skill instead. Updating an existing
    skill (same `name`) always proceeds and bumps `version`, since that IS
    the reshape-not-grow path, not a duplicate.

    Per the user's explicit policy: there should be exactly ONE skill per
    MCP tool or squad role, always in English -- this overlap check is
    only a same-language backstop for when a caller doesn't follow that on
    its own (as diagnosed live: a skill proposed in Italian slipped past
    the OLD, triggers-only version of this check entirely, because its
    triggers shared no words at all with the existing English skill it
    actually duplicated)."""
    root = root or SKILLS_ROOT
    drafts_dir = root / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)

    existing_path, existing_meta = _find_live_skill(name, root)

    if existing_path is None:
        new_words = _word_bag(name, description, triggers)
        for path in _iter_skill_files(root):
            meta, _ = _parse_frontmatter(path.read_text())
            other_name = meta.get("name", path.stem)
            other_words = _word_bag(other_name, meta.get("description", ""), meta.get("triggers", ""))
            if not new_words or not other_words:
                continue
            overlap = len(new_words & other_words) / len(new_words)
            if overlap > 0.3:
                shared = ", ".join(sorted(new_words & other_words))
                return (f"[not saved -- existing skill '{other_name}' already looks like the same "
                        f"topic (shared words: {shared}); there must be only ONE skill per MCP tool "
                        f"or squad role, always written in English -- call propose_skill_update again "
                        f"with name={other_name!r} to revise/merge into it instead of creating a "
                        f"near-duplicate, unless this is genuinely a distinct topic]")

    body_stripped = body.strip()
    if not _is_bulleted(body_stripped):
        return (
            "[not saved -- body isn't written as a compact bullet/numbered list. Skills must stay "
            "scannable: rewrite as short bullet points (one instruction per line, '- ' or '1. ' "
            "etc.), not prose paragraphs, then call propose_skill_update again.]"
        )

    body_tokens = _approx_token_count(body_stripped)
    if body_tokens > MAX_SKILL_BODY_TOKENS:
        return (
            f"[not saved -- body is ~{body_tokens} tokens, over the {MAX_SKILL_BODY_TOKENS}-token "
            f"cap. Skills get injected in full on every activation forever, so they must stay small "
            f"and be RESHAPED, not grown: condense into fewer, more general bullet points instead of "
            f"listing every incident separately -- merge overlapping steps, cut redundant wording, "
            f"and keep only what's actually needed to prevent the mistake. Call propose_skill_update "
            f"again with a shorter, consolidated body.]"
        )

    version = int(existing_meta.get("version", "0")) + 1
    frontmatter = (
        "---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        f"triggers: {triggers}\n"
        f"applies_to: {applies_to}\n"
        f"version: {version}\n"
        f"updated_at: {date.today().isoformat()}\n"
        f"source_failure: {source_failure}\n"
        "---\n\n"
        f"{body.strip()}\n"
    )
    draft_path = drafts_dir / f"{name}.md"
    draft_path.write_text(frontmatter)

    kind = "revision of the existing skill" if existing_path else "new skill"
    return (
        f"[draft saved to {draft_path} -- {kind} '{name}' (v{version}), NOT live yet. "
        f"Show the user what changed and why, and only call approve_skill_draft({name!r}) "
        f"if they explicitly agree to save it]"
    )


def approve_skill_draft(name: str, root: Path | None = None) -> str:
    """Consolidation, step 2: the ONLY function that promotes a draft to a
    live, dispatchable skill -- only ever call this after the user has
    explicitly agreed to save what propose_skill_update showed them."""
    root = root or SKILLS_ROOT
    draft_path = root / "drafts" / f"{name}.md"
    if not draft_path.is_file():
        return f"[no draft named {name!r} found -- nothing to approve]"

    text = draft_path.read_text()
    meta, _ = _parse_frontmatter(text)
    existing_path, _ = _find_live_skill(name, root)
    target_path = existing_path or (root / f"{name}.md")

    target_path.write_text(text)
    draft_path.unlink()
    return f"[skill '{name}' (v{meta.get('version', '?')}) is now live at {target_path}]"
