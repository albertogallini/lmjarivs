"""
Unit tests for cli.architect (Mark2-Architect) — the solution-design
subagent that turns the task, Mark1-Gatherer's findings, FRIDAY-Spec's
Definition of Done, and a look at the real codebase (read-only tools only)
into a concrete implementation plan.

Run with: python -m pytest tests/test_architect.py -v
"""
import asyncio
import json
import sys

sys.path.insert(0, ".")

from pathlib import Path

from cli import architect, scout, spec


class TestDesign:
    def test_plan_produced_directly_without_lookups(self, monkeypatch, tmp_path):
        async def fake_stream_llm(payload, printer=None):
            return "Touch foo.py: rename bar to baz.", None, None

        monkeypatch.setattr(architect.coding_agent, "_stream_llm", fake_stream_llm)

        plan = asyncio.run(architect.design(
            "rename bar to baz", "no external research needed", "3 items + out of scope",
            "CODEBASE OVERVIEW", tmp_path, model="m"))
        assert plan == "Touch foo.py: rename bar to baz."

    def test_user_message_names_gatherer_by_its_real_codename(self, monkeypatch, tmp_path):
        """
        Regression: the prompt handed to Mark2-Architect used to say
        "MARK7-SCOUT'S FINDINGS" -- a leftover from before the gatherer
        subagent was named Mark1-Gatherer (cli.scout.CODENAME) -- an
        unexplained name mismatch against the squad roster listed in
        architect's own system prompt. Must reference scout.CODENAME.
        """
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["user_msg"] = payload["messages"][-1]["content"]
            return "plan", None, None

        monkeypatch.setattr(architect.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(architect.design("task", "some findings", "a checklist", "ctx", tmp_path, model="m"))
        assert f"{scout.CODENAME}'S FINDINGS" in seen["user_msg"]
        assert "MARK7" not in seen["user_msg"]

    def test_user_message_includes_the_definition_of_done(self, monkeypatch, tmp_path):
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["user_msg"] = payload["messages"][-1]["content"]
            return "plan", None, None

        monkeypatch.setattr(architect.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(architect.design(
            "task", "findings", "- must do X\n- Out of scope: Y", "ctx", tmp_path, model="m"))
        assert f"{spec.CODENAME}'S DEFINITION OF DONE" in seen["user_msg"]
        assert "must do X" in seen["user_msg"]
        assert "Out of scope: Y" in seen["user_msg"]

    def test_feedback_requests_a_revision(self, monkeypatch, tmp_path):
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["user_msg"] = payload["messages"][-1]["content"]
            return "revised plan", None, None

        monkeypatch.setattr(architect.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(architect.design("task", "findings", "a checklist", "ctx", tmp_path,
                                      feedback="Tester found a bug", model="m"))
        assert "DID NOT WORK OUT" in seen["user_msg"]
        assert "Tester found a bug" in seen["user_msg"]


    def test_looks_up_the_real_codebase_before_finalizing(self, monkeypatch, tmp_path):
        calls = []

        async def fake_stream_llm(payload, printer=None):
            calls.append(payload)
            if len(calls) == 1:
                return None, [{
                    "id": "r1", "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "foo.py"})},
                }], None
            tool_msgs = [m for m in payload["messages"] if m.get("role") == "tool"]
            assert tool_msgs and tool_msgs[-1]["content"] == "def bar(): ..."
            return "Touch foo.py's bar().", None, None

        monkeypatch.setattr(architect.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(architect.cli_tools, "dispatch", lambda name, args, root: "def bar(): ...")

        plan = asyncio.run(architect.design("task", "findings", "a checklist", "ctx", tmp_path, model="m"))
        assert plan == "Touch foo.py's bar()."
        assert len(calls) == 2

    def test_lookup_budget_capped_then_forced_to_finalize(self, monkeypatch, tmp_path):
        calls = []

        async def fake_stream_llm(payload, printer=None):
            calls.append(payload)
            if len(calls) <= architect._MAX_LOOKUP_CALLS:
                return None, [{
                    "id": f"r{len(calls)}", "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "f.py"})},
                }], None
            return "Final plan.", None, None

        monkeypatch.setattr(architect.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(architect.cli_tools, "dispatch", lambda name, args, root: "[contents]")

        plan = asyncio.run(architect.design("task", "findings", "a checklist", "ctx", tmp_path, model="m"))
        assert plan == "Final plan."
        assert len(calls) == architect._MAX_LOOKUP_CALLS + 1

    def test_blank_response_forces_a_followup_then_falls_back(self, monkeypatch, tmp_path):
        calls = []

        async def fake_stream_llm(payload, printer=None):
            calls.append(payload)
            return "", None, None

        monkeypatch.setattr(architect.coding_agent, "_stream_llm", fake_stream_llm)

        plan = asyncio.run(architect.design("task", "findings", "a checklist", "ctx", tmp_path, model="m"))
        assert plan == "(no plan produced -- proceed directly from the task description.)"
        assert len(calls) == 2

    def test_degrades_gracefully_if_llm_call_fails(self, monkeypatch, tmp_path):
        async def fake_stream_llm(payload, printer=None):
            raise RuntimeError("LM Studio unreachable")

        monkeypatch.setattr(architect.coding_agent, "_stream_llm", fake_stream_llm)

        plan = asyncio.run(architect.design("task", "findings", "a checklist", "ctx", tmp_path, model="m"))
        assert "failed to run" in plan
        assert "Proceed directly from the task" in plan

    def test_updates_the_live_context_counter_before_each_call(self, monkeypatch, tmp_path):
        """Regression: see cli.scout's identical test -- the footer's
        "ctx X/Y tok" counter never moved during Mark2-Architect's turn
        either, since it only ever got updated from cli.agent.run()."""
        ctx_calls = []
        monkeypatch.setattr(architect, "run_stats_update_ctx", lambda n: ctx_calls.append(n))

        async def fake_stream_llm(payload, printer=None):
            return "Final plan.", None, None

        monkeypatch.setattr(architect.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(architect.design("task", "findings", "a checklist", "ctx", tmp_path, model="m"))
        assert ctx_calls and ctx_calls[0] > 0




class TestDesignRedesignScreenshot:
    """
    Regression: diagnosed live -- Mark2-Architect was only ever told a
    reference image existed (as text or the image itself), never shown
    what the CURRENT code actually produces, so a redesign could only
    restate the target rather than naming a concrete gap against the real
    current state. On a redesign (feedback given) with a reference image
    also given, a live screenshot of the current program must now be
    captured and attached alongside it.
    """
    _IMAGES = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,ref"}}]

    def test_screenshot_captured_and_attached_on_redesign_with_images(self, monkeypatch, tmp_path):
        (tmp_path / "sim.py").write_text("print('hi')\n")
        shot_path = tmp_path / "shot.png"
        shot_path.write_bytes(b"fake-png-bytes")

        captured = {}

        def fake_capture(root, modname, timeout=8):
            captured["modname"] = modname
            return shot_path

        monkeypatch.setattr(architect.tester, "_capture_pygame_screenshot", fake_capture)

        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["user_content"] = payload["messages"][-1]["content"]
            return "revised plan", None, None

        monkeypatch.setattr(architect.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(architect.design(
            "task", "findings", "a checklist", "ctx", tmp_path,
            feedback="still far from the reference", model="m", images=self._IMAGES))

        assert captured["modname"] == "sim"
        content = seen["user_content"]
        assert isinstance(content, list)
        image_blocks = [b for b in content if b.get("type") == "image_url"]
        # one screenshot image + the one reference image given
        assert len(image_blocks) == 2

    def test_no_screenshot_attempt_on_first_pass_without_feedback(self, monkeypatch, tmp_path):
        """A fresh (non-redesign) plan has nothing meaningful to screenshot
        yet -- capture must only be attempted on a revision."""
        (tmp_path / "sim.py").write_text("print('hi')\n")

        def fail_if_called(*a, **k):
            raise AssertionError("screenshot should not be attempted without feedback")

        monkeypatch.setattr(architect.tester, "_capture_pygame_screenshot", fail_if_called)

        async def fake_stream_llm(payload, printer=None):
            return "plan", None, None

        monkeypatch.setattr(architect.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(architect.design(
            "task", "findings", "a checklist", "ctx", tmp_path, model="m", images=self._IMAGES))
        # no assertion error raised means the screenshot path was correctly skipped

    def test_skipped_gracefully_when_multiple_scripts_present(self, monkeypatch, tmp_path):
        (tmp_path / "a.py").write_text("1\n")
        (tmp_path / "b.py").write_text("2\n")

        def fail_if_called(*a, **k):
            raise AssertionError("screenshot should not be attempted with an ambiguous script set")

        monkeypatch.setattr(architect.tester, "_capture_pygame_screenshot", fail_if_called)

        async def fake_stream_llm(payload, printer=None):
            return "revised plan", None, None

        monkeypatch.setattr(architect.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(architect.design(
            "task", "findings", "a checklist", "ctx", tmp_path,
            feedback="still off", model="m", images=self._IMAGES))

class TestParseSteps:
    """
    architect.parse_steps() is the pure function cli.squad.run_task uses to
    drive BleedingEdge-Coder (small local model) through a plan one small
    step at a time instead of handing it the whole plan in one go.
    """

    def test_splits_ordered_steps(self):
        plan = (
            "Some preamble the model wrote.\n"
            "STEP 1: Add a `greeting` field to User in models.py.\n"
            "STEP 2: Update User.__init__ to accept it.\n"
            "STEP 3: Add a test in test_models.py for the new field.\n"
        )
        steps = architect.parse_steps(plan)
        assert steps == [
            "Add a `greeting` field to User in models.py.",
            "Update User.__init__ to accept it.",
            "Add a test in test_models.py for the new field.",
        ]

    def test_case_insensitive_and_tolerant_of_spacing(self):
        plan = "step 1 :   do the first thing\nStep 2:do the second thing"
        assert architect.parse_steps(plan) == ["do the first thing", "do the second thing"]

    def test_tolerates_bold_markdown_around_the_marker(self):
        """
        Regression: diagnosed live -- design()'s assistant text is rendered
        through rich.markdown.Markdown (see cli.ui.StreamPrinter), so a
        literal "**STEP 1:**" in the raw plan text displays as plain
        "STEP 1:" on screen with no visible asterisks. A cleanly-written
        8-step plan still produced a single fallback step because the
        un-rendered "**" markup broke a stricter regex -- this is exactly
        the failure mode the whole step-splitting feature exists to avoid.
        """
        plan = (
            "Here's the plan:\n\n"
            "**STEP 1:** Reshape the disk into a thin edge-on band.\n\n"
            "**STEP 2:** Add the lensing wrap-around arc.\n"
        )
        assert architect.parse_steps(plan) == [
            "Reshape the disk into a thin edge-on band.",
            "Add the lensing wrap-around arc.",
        ]

    def test_tolerates_markdown_headings_and_bullets(self):
        plan = "### STEP 1: do the first thing\n- STEP 2. do the second thing"
        assert architect.parse_steps(plan) == ["do the first thing", "do the second thing"]

    def test_also_splits_fix_and_part_markers_not_just_step(self):
        """
        Regression this directly fixes: diagnosed live -- a user-authored
        task laid out as several independently-complete "FIX 1 (...)" /
        "FIX 2 (...)" blocks (each with its own exact code to apply) still
        collapsed to one step whenever Mark2-Architect's own plan failed
        to reproduce that structure as "STEP n:" markers. FIX/PART are
        just as valid a step-boundary convention as STEP -- see
        cli.squad.run_task's task-level fallback, which re-parses the raw
        task text through this same regex when the plan itself yields
        only one step.
        """
        text = "FIX 1: Replace the color gradient.\nFIX 2: Replace the photon ring.\n"
        assert architect.parse_steps(text) == [
            "Replace the color gradient.",
            "Replace the photon ring.",
        ]
        text2 = "Part 1: do the first thing\nPART 2: do the second thing"
        assert architect.parse_steps(text2) == ["do the first thing", "do the second thing"]

    def test_splits_a_bundled_step_into_one_step_per_fix(self):
        """
        Regression this directly fixes: diagnosed live running a mixed-
        model squad (BleedingEdge-Coder on a separate, weaker coder
        model) -- STEP 1's own body bundled six independent fixes as
        separate lines instead of giving each its own STEP marker.
        BleedingEdge-Coder then got handed all six as "one step" and
        burned its whole round budget reading without ever reaching an
        edit. Each bundled line must become its OWN step.
        """
        plan = (
            "STEP 1: Fix the background - change from pure black to dark teal-black.\n"
            "Fix the event horizon - make it a sharp black circle with ~60px radius.\n"
            "Fix the photon ring - make it a thin bright white anti-aliased ring.\n"
            "STEP 2: Add a test in test_models.py.\n"
        )
        steps = architect.parse_steps(plan)
        assert steps == [
            "Fix the background - change from pure black to dark teal-black.",
            "Fix the event horizon - make it a sharp black circle with ~60px radius.",
            "Fix the photon ring - make it a thin bright white anti-aliased ring.",
            "Add a test in test_models.py.",
        ]

    def test_does_not_split_a_single_instruction_with_supporting_prose(self):
        """A step that's one instruction plus explanatory prose/code (not
        every line independently reading like its own fix) must be left
        whole -- only a step where EVERY line looks like a bundled
        "<Verb> the <thing> - ..." instruction gets split."""
        plan = (
            "STEP 1: Rewrite get_disk_color in blackhole_sim.py.\n"
            "It currently returns a blue-tinted RGB tuple.\n"
            "Return a white-to-orange gradient instead, based on `temp`.\n"
        )
        assert architect.parse_steps(plan) == [
            "Rewrite get_disk_color in blackhole_sim.py.\n"
            "It currently returns a blue-tinted RGB tuple.\n"
            "Return a white-to-orange gradient instead, based on `temp`."
        ]

    def test_max_steps_override_raises_the_cap(self):
        plan = "\n".join(f"STEP {i}: do tiny thing {i}." for i in range(1, 17))
        steps = architect.parse_steps(plan, max_steps=16)
        assert len(steps) == 16

    def test_caps_step_count_by_merging_excess_steps(self):
        """
        Regression: diagnosed live running the squad against the
        blackhole-sim task -- after being told to "split further, when in
        doubt", Mark2-Architect produced a 45-step plan for one feature.
        cli.squad's shared cycle budget (DEFAULT_MAX_CYCLES=10) is spent
        across the WHOLE run, not per step, so a 45-step plan is
        structurally unable to ever finish, even if every single step
        passed on its first try. parse_steps() must cap the step count
        deterministically -- not just rely on the model to follow the
        prompt's own step-count guidance -- by merging excess steps down
        into at most _MAX_STEPS groups.
        """
        plan = "\n".join(f"STEP {i}: do tiny thing {i}." for i in range(1, 46))
        steps = architect.parse_steps(plan)
        assert len(steps) == architect._MAX_STEPS
        # Every original step's content must still be present SOMEWHERE
        # (merged into a group), not silently dropped.
        joined = "\n".join(steps)
        for i in range(1, 46):
            assert f"do tiny thing {i}." in joined

    def test_step_count_at_or_under_the_cap_is_unaffected(self):
        plan = "\n".join(f"STEP {i}: do thing {i}." for i in range(1, architect._MAX_STEPS + 1))
        steps = architect.parse_steps(plan)
        assert len(steps) == architect._MAX_STEPS
        assert steps == [f"do thing {i}." for i in range(1, architect._MAX_STEPS + 1)]

    def test_falls_back_to_a_single_step_when_no_markers(self):
        plan = "Just touch foo.py: rename bar to baz."
        assert architect.parse_steps(plan) == [plan]

    def test_falls_back_to_a_single_step_for_degraded_plan_strings(self):
        plan = "(plan unavailable -- Mark2-Architect failed to run: boom. Proceed directly from the task.)"
        assert architect.parse_steps(plan) == [plan]


class TestParseAssetMarker:
    """
    architect.parse_asset_marker -- Mark2-Architect can mark a step as
    needing GENERATED GAME ART (an image/video asset) instead of code,
    see _SYSTEM's "GENERATED GAME ART" section. cli.squad.run_task checks
    this before its existing BleedingEdge-Coder routing.
    """

    def test_generate_image_marker_parses_kind_and_brief(self):
        result = architect.parse_asset_marker(
            "[GENERATE-IMAGE: pixel-art knight sprite, 64x64, transparent background]")
        assert result == ("image", "pixel-art knight sprite, 64x64, transparent background", None)

    def test_generate_video_marker_with_source_parses_all_three_fields(self):
        result = architect.parse_asset_marker(
            "[GENERATE-VIDEO: idle breathing animation, source=assets/knight.png]")
        assert result == ("video", "idle breathing animation", "assets/knight.png")

    def test_generate_video_marker_without_source_is_text_to_video(self):
        result = architect.parse_asset_marker(
            "[GENERATE-VIDEO: a cat walking through a rainy alley]")
        assert result == ("video", "a cat walking through a rainy alley", None)

    def test_marker_embedded_within_surrounding_step_prose_still_parses(self):
        step = ("We need new art for the player character.\n"
                "[GENERATE-IMAGE: pixel-art knight, front-facing idle pose]\n"
                "Save it for the next step to load.")
        result = architect.parse_asset_marker(step)
        assert result == ("image", "pixel-art knight, front-facing idle pose", None)

    def test_a_normal_code_step_returns_none(self):
        step = "Modify draw_event_horizon() in main.py to draw a thick photon ring."
        assert architect.parse_asset_marker(step) is None

    def test_case_insensitive_marker_keyword(self):
        result = architect.parse_asset_marker("[generate-image: a background texture]")
        assert result == ("image", "a background texture", None)

    def test_a_step_that_loads_a_generated_asset_is_not_mistaken_for_a_marker(self):
        """A plain code step that merely MENTIONS an asset file (loading
        it, not producing it) must not be mistaken for an asset-
        generation step -- only the literal [GENERATE-IMAGE:/
        GENERATE-VIDEO:] marker syntax counts."""
        step = "Load assets/knight.png in main.py and blit it at the player's position."
        assert architect.parse_asset_marker(step) is None

    def test_prose_sprite_step_without_brackets_falls_back_to_image(self):
        """Regression: diagnosed live (qwen3.5-9b, a Pong-with-spaceship-
        sprites task) -- Architect correctly DECIDED to plan a dedicated
        sprite-generation step but wrote it as plain prose ("STEP 1:
        Generate left spaceship sprite" plus style/size bullets) instead
        of reproducing the literal bracket marker. Without this fallback
        the step would silently route to BleedingEdge-Coder instead of
        Mark42-Artist, defeating the whole mechanism despite the correct
        upstream decision."""
        step = (
            "Generate left spaceship sprite\n\n"
            " • Style: Sleek, angular spaceship design in cyan/blue color\n"
            " • Size: ~60x15 pixels (vertical orientation for up/down movement)\n"
            " • Background: Transparent"
        )
        kind, brief, source = architect.parse_asset_marker(step)
        assert kind == "image"
        assert source is None
        assert "spaceship" in brief and "cyan/blue" in brief

    def test_prose_fallback_recognizes_animate_as_video(self):
        step = "Animate the knight sprite into a short idle-breathing clip."
        result = architect.parse_asset_marker(step)
        assert result is not None
        assert result[0] == "video"

    def test_prose_fallback_does_not_fire_on_a_real_code_step(self):
        """A code step whose title happens to use one of the fallback's
        creation verbs near an unrelated noun (e.g. "sprite_sheet" as a
        class attribute) must not be mistaken for an asset step."""
        step = "Create the Player class with a sprite_sheet attribute and a move() method."
        assert architect.parse_asset_marker(step) is None

    def test_prose_fallback_only_checks_the_steps_first_line(self):
        """A normal code step that merely MENTIONS 'sprite' deep in its
        body (not in the title) must not be mistaken for an asset step."""
        step = (
            "Create main game.py with complete Pong implementation\n\n"
            " • Load the three generated sprites\n"
            " • Implement two-player local controls"
        )
        assert architect.parse_asset_marker(step) is None
