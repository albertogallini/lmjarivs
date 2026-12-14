"""
Tests for all context-management improvements in cli/agent.py and cli/jarvis_code.py.

Covers:
  - _elide_old_tool_results  : stubs old tool content, keeps recent rounds intact
  - _trim                    : hard-drops only after elision is insufficient
  - _build_system            : clamps codebase_ctx proportional to budget
  - _ctx_chars               : accurate char count
  - @file cache              : second @mention of same file hits cache, not disk/LLM
  - cache invalidation       : new mtime causes cache miss

Run with: python -m pytest tests/test_context_management.py -v
"""
import sys, json, tempfile, time
from pathlib import Path

sys.path.insert(0, ".")

import pytest
from cli.agent import (
    _elide_old_tool_results,
    _trim,
    _build_system,
    _ctx_chars,
    _ELIDE_MARKER,
)

# ── helpers ───────────────────────────────────────────────────────────────────

def _make_conversation(n_rounds: int, tool_content_size: int = 500) -> list[dict]:
    """Build a fake conversation with n_rounds of (assistant + tool_result)."""
    msgs: list[dict] = [{"role": "user", "content": "do something"}]
    for i in range(n_rounds):
        msgs.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": f"tc_{i}", "type": "function",
                            "function": {"name": "run_command",
                                         "arguments": '{"command":"ls"}'}}],
        })
        msgs.append({
            "role": "tool",
            "tool_call_id": f"tc_{i}",
            "content": "x" * tool_content_size,
        })
    return msgs


def _tool_msgs(conversation: list[dict]) -> list[dict]:
    return [m for m in conversation if m["role"] == "tool"]


# ── _ctx_chars ────────────────────────────────────────────────────────────────

class TestCtxChars:
    def test_empty(self):
        assert _ctx_chars([]) == 0

    def test_single_message(self):
        m = [{"role": "user", "content": "hello"}]
        assert _ctx_chars(m) == len(json.dumps(m[0]))

    def test_grows_with_content(self):
        small = [{"role": "tool", "content": "a" * 100}]
        large = [{"role": "tool", "content": "a" * 1000}]
        assert _ctx_chars(large) > _ctx_chars(small)

    def test_attached_image_does_not_count_its_real_base64_payload(self):
        """
        Regression: diagnosed live -- a single ~1.7MB reference PNG,
        base64-encoded (~2.3MB of text) and attached as an image_url
        content block, got counted via json.dumps(m) as if every one of
        those ~2.3M characters were real TEXT context -- the footer
        reported "923%" of a 65,536-token budget for a task whose actual
        text context was nearly empty. A vision model's real per-image
        token cost is roughly FIXED, not proportional to the raw base64
        string length, so the literal payload must not be counted.
        """
        huge_b64 = "x" * 2_000_000  # stand-in for a real multi-MB image payload
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "compare this to the reference"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{huge_b64}"}},
        ]}]
        assert _ctx_chars(msgs) < 10_000  # nowhere near the 2M+ raw payload size

    def test_attached_image_still_contributes_a_flat_nonzero_estimate(self):
        """An attached image must still count for SOMETHING (a vision
        model does spend real tokens on it) -- just not its literal byte
        length."""
        from cli.agent import _IMAGE_CTX_CHAR_ESTIMATE

        text_only = [{"role": "user", "content": [
            {"type": "text", "text": "hello"},
        ]}]
        with_image = [{"role": "user", "content": [
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
        ]}]
        assert _ctx_chars(with_image) - _ctx_chars(text_only) == _IMAGE_CTX_CHAR_ESTIMATE

    def test_multiple_images_each_contribute_the_flat_estimate(self):
        from cli.agent import _IMAGE_CTX_CHAR_ESTIMATE

        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "compare these"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "a" * 500_000}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "b" * 500_000}},
        ]}]
        chars = _ctx_chars(msgs)
        assert chars < 10_000
        assert chars >= 2 * _IMAGE_CTX_CHAR_ESTIMATE

    def test_list_content_without_images_matches_plain_json_dumps(self):
        """Non-image list content (no image_url blocks) must still be
        counted accurately, same as before this fix."""
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "just plain text blocks, no images here at all"},
        ]}]
        assert _ctx_chars(msgs) > 20  # real content, not collapsed to near-zero


# ── _elide_old_tool_results ───────────────────────────────────────────────────

class TestElideOldToolResults:

    def test_no_elision_when_few_rounds(self):
        conv = _make_conversation(3)  # keep_rounds=4, so nothing elided
        original_content = [m["content"] for m in _tool_msgs(conv)]
        _elide_old_tool_results(conv, keep_rounds=4)
        assert [m["content"] for m in _tool_msgs(conv)] == original_content

    def test_elides_old_rounds(self):
        conv = _make_conversation(6)   # 6 rounds, keep 4 → elide round 0 and 1
        freed = _elide_old_tool_results(conv, keep_rounds=4)
        assert freed > 0

    def test_keeps_recent_rounds_intact(self):
        conv = _make_conversation(6, tool_content_size=200)
        _elide_old_tool_results(conv, keep_rounds=4)
        # last 4 assistant messages' tool results must NOT be elided
        asst_idxs = [i for i, m in enumerate(conv) if m["role"] == "assistant"]
        cutoff = asst_idxs[-4]
        for msg in conv[cutoff:]:
            if msg["role"] == "tool":
                assert not msg["content"].startswith("[tool output elided")

    def test_old_rounds_are_stubbed(self):
        conv = _make_conversation(6, tool_content_size=200)
        _elide_old_tool_results(conv, keep_rounds=4)
        asst_idxs = [i for i, m in enumerate(conv) if m["role"] == "assistant"]
        cutoff = asst_idxs[-4]
        for msg in conv[:cutoff]:
            if msg["role"] == "tool":
                assert msg["content"].startswith("[tool output elided")

    def test_returns_correct_freed_count(self):
        conv = _make_conversation(6, tool_content_size=300)
        freed = _elide_old_tool_results(conv, keep_rounds=4)
        # 2 old rounds × 1 tool msg each × 300 chars
        assert freed == 2 * 300

    def test_idempotent_double_elision(self):
        conv = _make_conversation(6)
        freed1 = _elide_old_tool_results(conv, keep_rounds=4)
        freed2 = _elide_old_tool_results(conv, keep_rounds=4)
        assert freed1 > 0
        assert freed2 == 0   # nothing left to elide

    def test_elision_reduces_ctx_chars(self):
        conv = _make_conversation(8, tool_content_size=500)
        before = _ctx_chars(conv)
        _elide_old_tool_results(conv, keep_rounds=4)
        after = _ctx_chars(conv)
        assert after < before

    def test_no_assistant_messages_no_error(self):
        conv = [{"role": "user", "content": "hello"}]
        freed = _elide_old_tool_results(conv, keep_rounds=4)
        assert freed == 0

    def test_marker_contains_original_char_count(self):
        conv = _make_conversation(6, tool_content_size=1234)
        _elide_old_tool_results(conv, keep_rounds=4)
        asst_idxs = [i for i, m in enumerate(conv) if m["role"] == "assistant"]
        cutoff = asst_idxs[-4]
        for msg in conv[:cutoff]:
            if msg["role"] == "tool":
                assert "1234" in msg["content"]

    def test_elision_persists_across_calls(self):
        """Elision mutates the conversation list so savings carry to next round."""
        conv = _make_conversation(6, tool_content_size=400)
        _elide_old_tool_results(conv, keep_rounds=4)
        size_after_elision = _ctx_chars(conv)
        # simulate next round: add a new assistant+tool pair
        conv.append({"role": "assistant", "content": None,
                     "tool_calls": [{"id": "new", "type": "function",
                                     "function": {"name": "run_command",
                                                  "arguments": "{}"}}]})
        conv.append({"role": "tool", "tool_call_id": "new",
                     "content": "new result"})
        # elide again — old stubs should not add freed count
        freed = _elide_old_tool_results(conv, keep_rounds=4)
        # only the one round that fell outside the window (if any) would be freed
        assert _ctx_chars(conv) <= size_after_elision + len(json.dumps(conv[-2])) + len(json.dumps(conv[-1])) + 100


# ── _trim ─────────────────────────────────────────────────────────────────────

class TestTrim:

    def test_no_trim_when_under_budget(self):
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        original_len = len(history)
        _trim(history, budget=100_000)
        assert len(history) == original_len

    def test_trims_to_fit_budget(self):
        # The anchor user message (index 1) and the last two messages are
        # both protected, so there must be extra middle messages for _trim
        # to actually have room to drop anything.
        big_content = "x" * 5000
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "original task"},   # anchor — must survive
            {"role": "assistant", "content": big_content},  # this gets dropped
            {"role": "tool", "content": big_content},        # this gets dropped
            {"role": "assistant", "content": "small"},
            {"role": "user", "content": "new question"},
        ]
        before = len(history)
        _trim(history, budget=200)
        # trim must have removed at least one of the large middle messages,
        # but never the anchor user message
        assert len(history) < before
        assert history[1] == {"role": "user", "content": "original task"}

    def test_never_drops_anchor_user_message(self):
        """Regression: some chat templates require at least one user-role
        message and error out ("No user query found in messages") if it's
        missing — _trim must never remove history[1], the anchor task/digest
        message, no matter how tight the budget."""
        big = "x" * 5000
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": big},           # anchor — must survive even though it's huge
            {"role": "assistant", "content": big},
            {"role": "tool", "content": big},
            {"role": "assistant", "content": "small"},
            {"role": "user", "content": "new question"},
        ]
        _trim(history, budget=10)
        assert any(m["role"] == "user" for m in history)
        assert history[1]["role"] == "user"
        assert history[1]["content"] == big

    def test_trim_cannot_shrink_below_last_exchange(self):
        """_trim never drops the final two messages (guards i < len-2)."""
        big = "x" * 5000
        history = [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": big},  # last-2
            {"role": "user", "content": "q"},       # last
        ]
        _trim(history, budget=10)
        # nothing was dropped — can't go below 3 items
        assert len(history) == 3

    def test_preserves_system_message(self):
        history = [
            {"role": "system", "content": "important system prompt"},
            {"role": "user", "content": "x" * 10000},
            {"role": "assistant", "content": "x" * 10000},
        ]
        _trim(history, budget=200)
        assert history[0]["role"] == "system"

    def test_never_leaves_empty_history(self):
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "x" * 100},
        ]
        _trim(history, budget=10)
        assert len(history) >= 1


# ── _build_system ─────────────────────────────────────────────────────────────

class TestBuildSystem:

    def test_codebase_not_truncated_when_small(self):
        ctx = "small context"
        result = _build_system(ctx, Path("/tmp"), "Python", context_budget=32000)
        assert "small context" in result

    def test_codebase_truncated_when_too_large(self):
        # budget=8000 → max_cb = max(4000, 8000//6) = 4000
        large_ctx = "A" * 10000
        result = _build_system(large_ctx, Path("/tmp"), "Python", context_budget=8000)
        assert "truncated" in result
        # verify the system prompt doesn't contain all 10000 A's
        assert result.count("A") < 10000

    def test_codebase_limit_proportional_to_budget(self):
        large_ctx = "B" * 100_000
        small_budget = _build_system(large_ctx, Path("/tmp"), "Python", context_budget=6000)
        large_budget = _build_system(large_ctx, Path("/tmp"), "Python", context_budget=60000)
        # larger budget → more codebase context included
        assert len(large_budget) > len(small_budget)

    def test_system_contains_today(self):
        from datetime import date
        today = date.today().strftime("%Y-%m-%d")
        result = _build_system("", Path("/tmp"), "Python", context_budget=32000)
        assert today in result

    def test_system_contains_root(self):
        result = _build_system("", Path("/my/project"), "Go", context_budget=32000)
        assert "/my/project" in result

    def test_system_contains_language(self):
        result = _build_system("", Path("/tmp"), "TypeScript", context_budget=32000)
        assert "TypeScript" in result

    def test_elide_marker_mentioned_in_system(self):
        """Model must be told that elided markers exist."""
        result = _build_system("", Path("/tmp"), "Python", context_budget=32000)
        assert "elided" in result


# ── @file cache (jarvis_code._cache_get / _cache_set) ────────────────────────

class TestFileCache:

    def test_cache_miss_on_first_access(self, tmp_path):
        from cli.jarvis_code import _cache_get
        f = tmp_path / "test.py"
        f.write_text("print('hello')")
        assert _cache_get(f) is None

    def test_cache_hit_after_set(self, tmp_path):
        from cli.jarvis_code import _cache_get, _cache_set
        f = tmp_path / "test.py"
        f.write_text("print('hello')")
        _cache_set(f, "[File: test.py]\n```\nprint('hello')\n```")
        assert _cache_get(f) is not None

    def test_cache_stores_correct_content(self, tmp_path):
        from cli.jarvis_code import _cache_get, _cache_set
        f = tmp_path / "test.py"
        f.write_text("x = 1")
        expected = "[File: test.py]\n```\nx = 1\n```"
        _cache_set(f, expected)
        assert _cache_get(f) == expected

    def test_cache_invalidated_on_file_change(self, tmp_path):
        from cli.jarvis_code import _cache_get, _cache_set
        f = tmp_path / "test.py"
        f.write_text("version 1")
        _cache_set(f, "block v1")
        # simulate file change: write new content + bump mtime
        time.sleep(0.01)
        f.write_text("version 2")
        # new mtime → cache miss
        assert _cache_get(f) is None

    def test_cache_survives_repeated_reads(self, tmp_path):
        from cli.jarvis_code import _cache_get, _cache_set
        f = tmp_path / "test.py"
        f.write_text("stable")
        _cache_set(f, "block")
        for _ in range(5):
            assert _cache_get(f) == "block"

    def test_cache_miss_for_nonexistent_file(self, tmp_path):
        from cli.jarvis_code import _cache_get
        f = tmp_path / "nonexistent.py"
        assert _cache_get(f) is None

    def test_different_files_have_independent_cache_entries(self, tmp_path):
        from cli.jarvis_code import _cache_get, _cache_set
        f1 = tmp_path / "a.py"
        f2 = tmp_path / "b.py"
        f1.write_text("a")
        f2.write_text("b")
        _cache_set(f1, "block-a")
        _cache_set(f2, "block-b")
        assert _cache_get(f1) == "block-a"
        assert _cache_get(f2) == "block-b"


# ── integration: elision + trim together ─────────────────────────────────────

class TestElisionAndTrimIntegration:

    def test_large_conversation_fits_after_elision(self):
        """After elision, the history should fit within budget without hard drops."""
        budget = 10_000
        conv = _make_conversation(10, tool_content_size=800)
        # simulate what run() does each round
        freed = _elide_old_tool_results(conv, keep_rounds=4)
        system = {"role": "system", "content": "sys prompt"}
        history = [system] + conv
        _trim(history, budget)
        assert _ctx_chars(history) <= budget

    def test_elision_preferred_over_hard_drop(self):
        """After elision, fewer messages should be hard-dropped than without it."""
        budget = 5000
        conv_a = _make_conversation(8, tool_content_size=600)
        conv_b = [json.loads(json.dumps(m)) for m in conv_a]  # deep copy

        # with elision
        _elide_old_tool_results(conv_a, keep_rounds=4)
        hist_a = [{"role": "system", "content": "s"}] + conv_a
        _trim(hist_a, budget)

        # without elision
        hist_b = [{"role": "system", "content": "s"}] + conv_b
        _trim(hist_b, budget)

        # elision path should preserve more messages
        assert len(hist_a) >= len(hist_b)

    def test_context_chars_stable_across_many_rounds(self):
        """Context should not grow unboundedly as rounds increase."""
        budget = 15_000
        conv = _make_conversation(0)
        for i in range(20):
            conv.append({"role": "assistant", "content": None,
                         "tool_calls": [{"id": f"t{i}", "type": "function",
                                         "function": {"name": "run_command",
                                                      "arguments": "{}"}}]})
            conv.append({"role": "tool", "tool_call_id": f"t{i}",
                         "content": "result " * 100})
            _elide_old_tool_results(conv, keep_rounds=4)
            hist = [{"role": "system", "content": "s"}] + conv
            _trim(hist, budget)
            assert _ctx_chars(hist) <= budget, \
                f"round {i}: context exceeded budget ({_ctx_chars(hist)} > {budget})"
