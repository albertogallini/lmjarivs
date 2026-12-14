"""
Unit tests for cli.user_gate (Rescue-User) — the human-in-the-loop gate,
plus its moondream-backed screenshot captioning: a pasted/mentioned image
in the feedback text should be replaced with a grounded caption from the
small VLM before being cascaded back to Hulkbuster-Tester/BleedingEdge-
Coder (both text-only consumers of that feedback).

Run with: python -m pytest tests/test_user_gate.py -v
"""
import asyncio
import sys

sys.path.insert(0, ".")

from cli import user_gate
from cli.tester import Verdict


class TestParseStructuredVerdict:
    """
    user_gate._parse_structured_verdict -- the strict 3-line output
    contract's parser. Searches the WHOLE text for "Approve: Yes/No"
    rather than requiring it to open the response, and takes the LAST
    occurrence if restated -- see review_headless's own docstring for the
    live regression this fixes (a reasoning model stating its real
    decision partway through a longer ramble, which the old strict-prefix
    check threw away entirely).
    """

    def test_simple_approve_yes(self):
        result = user_gate._parse_structured_verdict(
            "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A")
        assert result.approved is True
        assert result.feedback == "Approved."

    def test_simple_approve_no_with_reason(self):
        result = user_gate._parse_structured_verdict(
            "Approve: No\nRequest changes: the score is never shown.\nAdditional comments: N/A")
        assert result.approved is False
        assert "score is never shown" in result.feedback

    def test_case_insensitive(self):
        result = user_gate._parse_structured_verdict("approve: yes")
        assert result.approved is True

    def test_found_anywhere_not_just_at_the_start(self):
        text = "Lots of reasoning first...\nmore reasoning...\nApprove: Yes\nRequest changes: N/A"
        result = user_gate._parse_structured_verdict(text)
        assert result.approved is True

    def test_last_occurrence_wins_when_restated(self):
        text = "Approve: Yes\nActually wait, there's a real gap.\nApprove: No\nRequest changes: missing the win screen."
        result = user_gate._parse_structured_verdict(text)
        assert result.approved is False
        assert "win screen" in result.feedback

    def test_na_fields_produce_no_feedback_noise(self):
        result = user_gate._parse_structured_verdict(
            "Approve: Yes\nRequest changes: N/A\nAdditional comments: n/a")
        assert result.feedback == "Approved."

    def test_additional_comments_included_when_present(self):
        result = user_gate._parse_structured_verdict(
            "Approve: Yes\nRequest changes: N/A\n"
            "Additional comments: the highlight color is slightly off from the reference.")
        assert "highlight color" in result.feedback

    def test_no_approve_field_anywhere_returns_none(self):
        assert user_gate._parse_structured_verdict(
            "Thinking Process:\nstill reasoning with no conclusion in sight...") is None

    def test_empty_text_returns_none(self):
        assert user_gate._parse_structured_verdict("") is None


class TestLaunchForViewing:
    """
    Regression: diagnosed live -- Hulkbuster-Tester only ever sees a
    generated program through SDL_VIDEODRIVER=dummy (no real window, by
    design, so automated review never pops one up) plus text evidence.
    Nobody was actually LOOKING at a GUI/animation program's real visual
    output unless the human went and ran it manually themselves. Per
    explicit user request: Rescue-User launches it automatically (for
    real, no dummy driver) so there's always a chance to see it before
    giving feedback.
    """

    def test_single_script_gets_launched(self, tmp_path, monkeypatch):
        popen_calls = []

        def fake_popen(cmd, **kwargs):
            popen_calls.append(cmd)
            return object()

        monkeypatch.setattr(user_gate.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(user_gate.coding_agent, "find_venv", lambda root: None)

        result = user_gate._launch_for_viewing(tmp_path, ["sim.py"])
        assert result == "sim"
        assert popen_calls and popen_calls[0][-1] == "sim.py"
        assert popen_calls[0][0] == "python3"  # no venv found -> bare python3

    def test_multiple_changed_files_not_launched(self, tmp_path, monkeypatch):
        popen_calls = []
        monkeypatch.setattr(user_gate.subprocess, "Popen",
                             lambda *a, **k: popen_calls.append(1))
        result = user_gate._launch_for_viewing(tmp_path, ["a.py", "b.py"])
        assert result is None
        assert popen_calls == []

    def test_no_changed_files_not_launched(self, tmp_path):
        assert user_gate._launch_for_viewing(tmp_path, None) is None
        assert user_gate._launch_for_viewing(tmp_path, []) is None

    def test_launch_failure_degrades_gracefully(self, tmp_path, monkeypatch):
        def fake_popen(cmd, **kwargs):
            raise OSError("no display attached")

        monkeypatch.setattr(user_gate.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(user_gate.coding_agent, "find_venv", lambda root: None)
        result = user_gate._launch_for_viewing(tmp_path, ["sim.py"])
        assert result is None

    def test_uses_venv_python_when_available(self, tmp_path, monkeypatch):
        (tmp_path / "venv" / "bin").mkdir(parents=True)
        (tmp_path / "venv" / "bin" / "python").write_text("")  # find_venv checks this exact name
        (tmp_path / "venv" / "bin" / "python3").write_text("")
        (tmp_path / "venv" / "bin" / "activate").write_text("")
        popen_calls = []

        def fake_popen(cmd, **kwargs):
            popen_calls.append(cmd)
            return object()

        monkeypatch.setattr(user_gate.subprocess, "Popen", fake_popen)
        user_gate._launch_for_viewing(tmp_path, ["sim.py"])
        assert str(tmp_path / "venv" / "bin" / "python3") in popen_calls[0]


class TestResolveFeedback:
    def test_passes_through_plain_text_unchanged(self, tmp_path):
        result = asyncio.run(user_gate._resolve_feedback("the button is misaligned", tmp_path, "vlm"))
        assert result == "the button is misaligned"

    def test_no_vlm_model_leaves_mention_untouched(self, tmp_path):
        (tmp_path / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        result = asyncio.run(user_gate._resolve_feedback("@shot.png looks wrong", tmp_path, None))
        assert result == "@shot.png looks wrong"

    def test_mentioned_image_replaced_with_caption(self, tmp_path, monkeypatch):
        (tmp_path / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)

        async def fake_caption(rel_path, root, *, model):
            assert rel_path == "shot.png"
            return "a red error banner covers the top of the window"

        monkeypatch.setattr(user_gate, "_caption_screenshot", fake_caption)

        result = asyncio.run(user_gate._resolve_feedback(
            "this doesn't look right @shot.png", tmp_path, "moondream-2b"))
        assert "@shot.png" not in result
        assert "this doesn't look right" in result
        assert "a red error banner covers the top of the window" in result

    def test_caption_only_paste_still_produces_usable_feedback(self, tmp_path, monkeypatch):
        (tmp_path / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n")

        async def fake_caption(rel_path, root, *, model):
            return "a stack trace is visible in the console"

        monkeypatch.setattr(user_gate, "_caption_screenshot", fake_caption)

        result = asyncio.run(user_gate._resolve_feedback("@shot.png", tmp_path, "moondream-2b"))
        assert "a stack trace is visible in the console" in result
        assert result.strip() != ""

    def test_caption_failure_falls_back_to_raw_text(self, tmp_path, monkeypatch):
        (tmp_path / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n")

        async def fake_caption(rel_path, root, *, model):
            return None  # VLM call failed or returned nothing usable

        monkeypatch.setattr(user_gate, "_caption_screenshot", fake_caption)

        raw = "weird layout @shot.png"
        result = asyncio.run(user_gate._resolve_feedback(raw, tmp_path, "moondream-2b"))
        assert result == raw


class TestCaptionScreenshot:
    def test_non_image_path_returns_none(self, tmp_path):
        (tmp_path / "notes.txt").write_text("not an image")
        result = asyncio.run(user_gate._caption_screenshot("notes.txt", tmp_path, model="moondream-2b"))
        assert result is None

    def test_missing_path_returns_none(self, tmp_path):
        result = asyncio.run(user_gate._caption_screenshot("nope.png", tmp_path, model="moondream-2b"))
        assert result is None

    def test_vlm_failure_returns_none_not_raise(self, tmp_path, monkeypatch):
        (tmp_path / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)

        async def fake_stream_llm(payload, printer=None):
            raise RuntimeError("LM Studio unreachable")

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(user_gate._caption_screenshot("shot.png", tmp_path, model="moondream-2b"))
        assert result is None

    def test_vlm_success_returns_stripped_caption(self, tmp_path, monkeypatch):
        (tmp_path / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)

        async def fake_stream_llm(payload, printer=None):
            # sanity: the request actually carries an image_url block, not just text
            content = payload["messages"][0]["content"]
            assert any(block.get("type") == "image_url" for block in content)
            return "  a blank white screen with no visible content  ", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(user_gate._caption_screenshot("shot.png", tmp_path, model="moondream-2b"))
        assert result == "a blank white screen with no visible content"


class TestReviewHeadless:
    def test_approve_parsed(self, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))
        assert result.approved is True

    def test_request_changes_parsed(self, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return ("Approve: No\nRequest changes: the button is the wrong color.\n"
                     "Additional comments: N/A"), None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))
        assert result.approved is False
        assert "wrong color" in result.feedback

    def test_approve_field_found_anywhere_in_a_longer_ramble_is_not_discarded(self, monkeypatch):
        """Regression this directly fixes: diagnosed live -- a reasoning
        model often STATES its real decision partway through a long
        narration and keeps going past it. Requiring the answer to be the
        literal first thing said threw away a perfectly good, already-
        reached decision purely because of where in the text it appeared."""
        async def fake_stream_llm(payload, printer=None):
            return (
                "Thinking Process: let me analyze this carefully...\n"
                "I believe this satisfies the request.\n"
                "Approve: Yes\n"
                "Request changes: N/A\n"
                "Wait, let me double check the formatting constraints again...\n"
                "Additional comments: N/A"
            ), None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))
        assert result.approved is True

    def test_restated_approve_field_uses_the_last_occurrence(self, monkeypatch):
        """A model that restates its decision (second-guessing, then
        reconfirming) should be read by its FINAL, most-settled position,
        not its first draft."""
        async def fake_stream_llm(payload, printer=None):
            return (
                "Approve: Yes\n"
                "Wait, actually on reflection there's a real gap here.\n"
                "Approve: No\n"
                "Request changes: the score display is missing entirely.\n"
                "Additional comments: N/A"
            ), None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))
        assert result.approved is False
        assert "score display" in result.feedback

    def test_degrades_to_approved_if_llm_call_fails(self, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            raise RuntimeError("down")

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))
        assert result.approved is True

    def test_updates_the_live_context_counter_before_each_call(self, monkeypatch):
        """Regression: see cli.scout's identical test -- the footer's
        "ctx X/Y tok" counter never moved during Rescue-User's turn
        either, since it only ever got updated from cli.agent.run()."""
        ctx_calls = []
        monkeypatch.setattr(user_gate, "run_stats_update_ctx", lambda n: ctx_calls.append(n))

        async def fake_stream_llm(payload, printer=None):
            return "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))
        assert ctx_calls and ctx_calls[0] > 0

    def test_truncated_reasoning_gets_forced_follow_up(self, monkeypatch):
        """
        Regression: diagnosed live on qwen/qwen3.5-9b (a reasoning model) —
        a real response burned its whole max_tokens budget on "Thinking
        Process: ..." narration with no "Approve:" field anywhere at all.
        The OLD code treated anything not starting with "REQUEST CHANGES"
        as an automatic APPROVE. Mirrors cli.tester.review's own forced-
        follow-up fix -- and the retry is a CLEAN resubmit (see
        test_retry_resubmits_the_original_question_not_the_garbled_attempt),
        not this attempt's own text appended as prior context.
        """
        calls = [
            ("Thinking Process:\n1. Analyze the request...\n2. Still reasoning, "
             "no decision stated yet", None, None),
            ("Approve: No\nRequest changes: the main pygame loop was never "
             "implemented.\nAdditional comments: N/A", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "build a simulation", "partial implementation",
            Verdict("PASS", "narration is accurate", [], None), model="m"))
        assert result.approved is False
        assert "main pygame loop" in result.feedback

    def test_forced_follow_up_can_resolve_to_approve(self, monkeypatch):
        calls = [
            ("Thinking Process:\nLet me evaluate this carefully against every "
             "possible requirement in exhaustive detail, with no decision yet...",
             None, None),
            ("Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))
        assert result.approved is True

    def test_retry_resubmits_the_original_question_not_the_garbled_attempt(self, monkeypatch):
        """Regression this directly fixes: diagnosed live -- the retry
        used to append the first attempt's own rambling text as prior
        "assistant" context before nudging for a clean answer, and the
        model then tended to CONTINUE that same unproductive train of
        thought (repeating whole sentences almost verbatim) rather than
        start fresh. The retry must resubmit the original system+user
        messages plus only the nudge -- never the first attempt's text."""
        seen_message_sets = []

        async def fake_stream_llm(payload, printer=None):
            seen_message_sets.append([m["content"] for m in payload["messages"]])
            if len(seen_message_sets) == 1:
                return "Thinking Process:\nstill reasoning, no decision yet...", None, None
            return "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))

        assert result.approved is True
        assert len(seen_message_sets) == 2
        first_attempt_text = "Thinking Process:\nstill reasoning, no decision yet..."
        # The retry's messages must NOT contain the first attempt's own
        # garbled output anywhere.
        assert not any(first_attempt_text in str(c) for c in seen_message_sets[1])

    def test_done_spec_is_included_in_the_prompt_when_given(self, monkeypatch):
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["user_msg"] = payload["messages"][-1]["content"]
            return "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m",
            done_spec="- must do X\n- Out of scope: Y"))
        assert "DEFINITION OF DONE" in seen["user_msg"]
        assert "must do X" in seen["user_msg"]

    def test_still_unparseable_after_follow_up_defaults_to_not_approved(self, monkeypatch):
        """Conservative default, matching cli.tester.review's own asymmetric-
        risk choice: an inconclusive verdict must never silently resolve as
        approval — a false REQUEST CHANGES costs one extra round, a false
        APPROVE ships broken work."""
        calls = [
            ("Thinking Process:\nstill reasoning with no conclusion in sight...", None, None),
            ("Thinking Process:\nstill reasoning, forced follow-up ignored...", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))
        assert result.approved is False
        assert "inconclusive" in result.feedback.lower()


class TestReviewHeadlessScreenshot:
    """
    Regression: diagnosed live -- this headless persona had NO vision
    capability at all, unlike review_interactive (which launches the real
    program for a human) and tester.review (which captures a screenshot).
    It judged a visual task purely from Hulkbuster-Tester's text verdict,
    so the one point in the squad meant to stand in for an actual end
    user's eye never looked at anything.

    Second regression this fixes: diagnosed live again, later -- the first
    fix still only captured a screenshot when ORIGINAL reference images
    were ALSO attached to the task, which is the overwhelming uncommon
    case (most tasks have no reference image at all). The user actually
    PLAYED a generated game and found real, concrete problems (sprites
    with no transparency, a ball that flew out of bounds immediately)
    that this persona's review never had a chance to catch, since it
    never looked at anything for that task. The screenshot capture is now
    unconditional on `root` alone; `images` only controls whether the
    SEPARATE side-by-side reference-image comparison is also attached.
    """
    _IMAGES = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,ref"}}]

    def test_screenshot_captured_when_root_and_images_given(self, monkeypatch, tmp_path):
        shot_path = tmp_path / "shot.png"
        shot_path.write_bytes(b"fake-png-bytes")

        def fake_capture(root, modname, **kw):
            return [shot_path]

        monkeypatch.setattr(user_gate.tester_mod, "_capture_pygame_screenshots", fake_capture)
        monkeypatch.setattr(user_gate.tester_mod, "_single_changed_script", lambda changed: "sim")

        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["user_content"] = payload["messages"][-1]["content"]
            return "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(user_gate.review_headless(
            "match the reference", "done", Verdict("PASS", "ok", ["sim.py"], None),
            model="m", root=tmp_path, images=self._IMAGES))

        assert result.approved is True
        content = seen["user_content"]
        assert isinstance(content, list)
        image_blocks = [b for b in content if b.get("type") == "image_url"]
        assert len(image_blocks) == 2  # captured screenshot + the one reference image

    def test_no_screenshot_without_root(self, monkeypatch):
        """images given but no root -- nothing to capture from, must not crash."""
        def fail_if_called(*a, **k):
            raise AssertionError("should not attempt capture without root")

        monkeypatch.setattr(user_gate.tester_mod, "_capture_pygame_screenshots", fail_if_called)

        async def fake_stream_llm(payload, printer=None):
            return "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", ["sim.py"], None),
            model="m", images=self._IMAGES))
        assert result.approved is True

    def test_screenshot_still_captured_without_reference_images(self, monkeypatch, tmp_path):
        """root given but no reference images -- the overwhelmingly
        common case (most tasks have no reference image) must STILL get
        a real screenshot, not silently skip all visual evidence."""
        shot_path = tmp_path / "shot.png"
        shot_path.write_bytes(b"fake-png-bytes")

        def fake_capture(root, modname, **kw):
            return [shot_path]

        monkeypatch.setattr(user_gate.tester_mod, "_capture_pygame_screenshots", fake_capture)
        monkeypatch.setattr(user_gate.tester_mod, "_single_changed_script", lambda changed: "sim")

        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["user_content"] = payload["messages"][-1]["content"]
            return "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", ["sim.py"], None),
            model="m", root=tmp_path))

        assert result.approved is True
        content = seen["user_content"]
        assert isinstance(content, list)
        image_blocks = [b for b in content if b.get("type") == "image_url"]
        assert len(image_blocks) == 1  # just the captured screenshot, no reference images given


class TestAskForMoreCycles:
    """
    Per the user's explicit request: when cli.squad.run_task has
    exhausted its cycle budget and Rescue-User's final look didn't
    approve, the squad honestly admits the result isn't good enough and
    asks the human how many MORE cycles to try, with a concrete
    suggestion -- rather than either silently giving up or granting a
    fixed, hidden bonus.
    """

    def test_blank_input_accepts_the_suggested_default(self, monkeypatch):
        async def fake_prompt(self, *a, **k):
            return ""

        monkeypatch.setattr("prompt_toolkit.PromptSession.prompt_async", fake_prompt)
        n = asyncio.run(user_gate.ask_for_more_cycles("try more?", default=5))
        assert n == 5

    def test_explicit_number_overrides_the_suggestion(self, monkeypatch):
        async def fake_prompt(self, *a, **k):
            return "10"

        monkeypatch.setattr("prompt_toolkit.PromptSession.prompt_async", fake_prompt)
        n = asyncio.run(user_gate.ask_for_more_cycles("try more?", default=5))
        assert n == 10

    def test_zero_means_give_up(self, monkeypatch):
        async def fake_prompt(self, *a, **k):
            return "0"

        monkeypatch.setattr("prompt_toolkit.PromptSession.prompt_async", fake_prompt)
        n = asyncio.run(user_gate.ask_for_more_cycles("try more?", default=5))
        assert n == 0

    def test_unparseable_input_gives_up_rather_than_crashing(self, monkeypatch):
        async def fake_prompt(self, *a, **k):
            return "sure, go for it"

        monkeypatch.setattr("prompt_toolkit.PromptSession.prompt_async", fake_prompt)
        n = asyncio.run(user_gate.ask_for_more_cycles("try more?", default=5))
        assert n == 0

    def test_eof_on_prompt_gives_up_instead_of_crashing(self, monkeypatch):
        """Regression coverage matching TestEditGateNonTtyStdin in
        test_new_guards.py: no interactive stdin must fail closed (give
        up), not propagate EOFError and crash the whole task."""
        async def raise_eof(self, *a, **k):
            raise EOFError()

        monkeypatch.setattr("prompt_toolkit.PromptSession.prompt_async", raise_eof)
        n = asyncio.run(user_gate.ask_for_more_cycles("try more?", default=5))
        assert n == 0

    def test_negative_number_is_clamped_to_zero(self, monkeypatch):
        async def fake_prompt(self, *a, **k):
            return "-3"

        monkeypatch.setattr("prompt_toolkit.PromptSession.prompt_async", fake_prompt)
        n = asyncio.run(user_gate.ask_for_more_cycles("try more?", default=5))
        assert n == 0
