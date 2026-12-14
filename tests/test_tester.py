"""
Unit tests for cli.tester (Hulkbuster-Tester) — the adversarial-QA subagent
that independently re-checks BleedingEdge-Coder's work against real
evidence (file diffs, test output, and — now that every squad role shares
one multimodal model — images/search when evidence alone can't settle a
dispute).

Run with: python -m pytest tests/test_tester.py -v
"""
import asyncio
import json
import sys

sys.path.insert(0, ".")

from pathlib import Path

from cli import tester


# ── snapshot / diff ────────────────────────────────────────────────────────────

class TestSnapshot:
    def test_hashes_py_files(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        (tmp_path / "b.py").write_text("y = 2\n")
        snap = tester.snapshot(tmp_path)
        assert set(snap.keys()) == {"a.py", "b.py"}

    def test_ignores_noise_dirs(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        venv_dir = tmp_path / "venv" / "lib"
        venv_dir.mkdir(parents=True)
        (venv_dir / "ignored.py").write_text("z = 3\n")
        snap = tester.snapshot(tmp_path)
        assert set(snap.keys()) == {"a.py"}

    def test_hashes_generated_asset_files_too(self, tmp_path):
        """
        Regression: diagnosed during the Mark42-Artist/EDITH-Animator
        integration -- snapshot() originally hashed ONLY .py files, so a
        successful asset-generation step's newly-created assets/
        knight.png was invisible to it, which then fed review()'s own
        "no files changed on disk for this step" deterministic pre-check
        -- CHALLENGING every single successful asset step as if nothing
        had happened, since no .py file was ever touched.
        """
        assets_dir = tmp_path / "assets"
        assets_dir.mkdir()
        (assets_dir / "knight.png").write_bytes(b"\x89PNG\r\n\x1a\n fake png bytes")
        (assets_dir / "clip.webm").write_bytes(b"fake webm bytes")
        snap = tester.snapshot(tmp_path)
        assert set(snap.keys()) == {"assets/knight.png", "assets/clip.webm"}

    def test_asset_file_change_is_detected_by_diff_snapshots(self, tmp_path):
        assets_dir = tmp_path / "assets"
        assets_dir.mkdir()
        img = assets_dir / "knight.png"
        img.write_bytes(b"version one")
        before = tester.snapshot(tmp_path)
        img.write_bytes(b"version two")
        after = tester.snapshot(tmp_path)
        assert tester._diff_snapshots(before, after) == ["assets/knight.png"]

    def test_irrelevant_binary_extensions_are_still_ignored(self, tmp_path):
        (tmp_path / "notes.txt").write_text("not an asset")
        (tmp_path / "data.bin").write_bytes(b"not an asset either")
        snap = tester.snapshot(tmp_path)
        assert snap == {}


class TestDiffSnapshots:
    def test_detects_changed_file(self):
        before = {"a.py": "hash1", "b.py": "hash2"}
        after = {"a.py": "hash1-changed", "b.py": "hash2"}
        assert tester._diff_snapshots(before, after) == ["a.py"]

    def test_detects_new_file(self):
        before = {"a.py": "hash1"}
        after = {"a.py": "hash1", "b.py": "hash2"}
        assert tester._diff_snapshots(before, after) == ["b.py"]

    def test_detects_deleted_file(self):
        before = {"a.py": "hash1", "b.py": "hash2"}
        after = {"a.py": "hash1"}
        assert tester._diff_snapshots(before, after) == ["b.py (deleted)"]


class TestDiscoverTestCommand:
    def test_finds_tests_dir_with_test_files(self, tmp_path):
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        (tests_dir / "test_foo.py").write_text("def test_x(): pass\n")
        cmd = tester._discover_test_command(tmp_path)
        assert cmd is not None
        assert "pytest" in cmd
        assert "tests" in cmd

    def test_no_tests_dir_returns_none(self, tmp_path):
        assert tester._discover_test_command(tmp_path) is None

    def test_does_not_pick_up_an_unrelated_packages_tests(self, tmp_path):
        for pkg in ("sorting", "sieve"):
            d = tmp_path / pkg / "tests"
            d.mkdir(parents=True)
            (d / f"test_{pkg}.py").write_text("def test_x(): pass\n")
        cmd = tester._discover_test_command(tmp_path, changed_files=["sorting/algorithms.py"])
        assert "sorting" in cmd
        assert "sieve" not in cmd


class TestRunScriptCheckFallback:
    """
    Regression: diagnosed live running the squad against a pygame black-
    hole-simulation task TWICE, with no test suite to fall back on.

    1. A script py_compiled cleanly and pygame was genuinely installed,
       but it also `import numpy`'d without ever installing it —
       py_compile is syntax-only and can't catch a runtime-only missing
       import.
    2. After fixing #1 with a plain `import <module>` check, a LATER run
       crashed with `AttributeError: 'AccretionDisk' object has no
       attribute '_r'` inside main()'s render loop — invisible to a
       plain import, since `if __name__ == "__main__":` code never runs
       on import.

    Hulkbuster-Tester had NO evidence that would have caught either case
    and nearly PASSed scripts that can't actually run.
    _single_changed_script/_run_script_command/_run_script_check give
    Hulkbuster-Tester a safe, bounded way to actually RUN a single
    standalone script (not just import it) when no pytest suite exists.
    """

    def test_single_changed_script_detected(self):
        assert tester._single_changed_script(["blackhole_simulation.py"]) == "blackhole_simulation"

    def test_multiple_changed_files_not_targeted(self):
        assert tester._single_changed_script(["a.py", "b.py"]) is None

    def test_nested_file_not_targeted(self):
        # pytest, when discoverable, already covers package-nested changes —
        # this fallback is specifically for the top-level standalone-script case.
        assert tester._single_changed_script(["pkg/module.py"]) is None

    def test_test_file_not_targeted(self):
        assert tester._single_changed_script(["test_foo.py"]) is None

    def test_deleted_file_not_targeted(self):
        assert tester._single_changed_script(["script.py (deleted)"]) is None

    def test_no_changes_returns_none(self):
        assert tester._single_changed_script([]) is None
        assert tester._single_changed_script(None) is None

    def test_run_script_command_uses_venv_python_and_dummy_driver(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tester.coding_agent, "find_venv", lambda root: None)
        cmd = tester._run_script_command(tmp_path, "blackhole_simulation")
        assert "SDL_VIDEODRIVER=dummy" in cmd
        assert "blackhole_simulation.py" in cmd

    def test_catches_missing_runtime_dependency_py_compile_cannot_see(self, tmp_path):
        """Regression #1, end to end: a module-level import that was never installed."""
        (tmp_path / "broken_script.py").write_text("import a_module_that_does_not_exist\n")
        cmd = tester._run_script_command(tmp_path, "broken_script")
        output = tester._run_script_check(tmp_path, cmd)
        assert "ModuleNotFoundError" in output or "No module named" in output
        assert "[exit 1]" in output

    def test_catches_crash_inside_main_guard_that_import_alone_would_miss(self, tmp_path):
        """
        Regression #2, end to end: imports fine on its own, but crashes
        once actually run as __main__ — exactly the AttributeError class
        diagnosed live. A plain `import` would never execute this code at
        all, since it's gated behind `if __name__ == "__main__":`.
        """
        (tmp_path / "crashy.py").write_text(
            "class Thing:\n"
            "    pass\n"
            "\n"
            "def main():\n"
            "    t = Thing()\n"
            "    print(t._r)  # AttributeError -- never set anywhere\n"
            "\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        cmd = tester._run_script_command(tmp_path, "crashy")
        output = tester._run_script_check(tmp_path, cmd)
        assert "AttributeError" in output
        assert "[exit 1]" in output

    def test_timeout_without_crash_is_not_treated_as_failure(self, tmp_path):
        """An interactive/animation program is EXPECTED to keep running
        until killed -- hitting the timeout with no crash must read as a
        good sign, not get confused with a real failure."""
        (tmp_path / "loops_forever.py").write_text(
            "import time\nwhile True:\n    time.sleep(0.1)\n")
        cmd = tester._run_script_command(tmp_path, "loops_forever")
        output = tester._run_script_check(tmp_path, cmd, timeout=1)
        assert "still running" in output
        assert "NOT evidence of failure" in output
        assert "AttributeError" not in output

    def test_review_falls_back_to_running_the_script_when_no_test_suite(self, tmp_path, monkeypatch):
        (tmp_path / "standalone.py").write_text("import a_module_that_does_not_exist\n")
        before = {}  # empty snapshot — standalone.py looks newly added

        async def fake_stream_llm(payload, printer=None):
            evidence = payload["messages"][1]["content"]
            assert "ran the program" in evidence
            assert "ModuleNotFoundError" in evidence or "No module named" in evidence
            return "CHALLENGE: the script was never actually verified to run.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review(
            "write a standalone script", "Done — standalone.py was created.",
            tmp_path, before, model="m"))
        assert result.verdict == "CHALLENGE"


# ── tester.review ──────────────────────────────────────────────────────────────

class TestRuntimeFailureGate:
    """
    _runtime_failure_reason / review()'s pre-check: a real nonzero exit
    from actually running the code is a hard compile/runtime failure,
    checked BEFORE any LLM Definition-of-Done judgment -- never something
    the LLM gets to debate or talk itself past.
    """

    def test_nonzero_exit_is_a_runtime_failure(self):
        assert tester._runtime_failure_reason("Traceback (most recent call last):\n...\n[exit 1]") is not None

    def test_zero_exit_is_not_a_runtime_failure(self):
        assert tester._runtime_failure_reason("all good\n[exit 0]") is None

    def test_still_running_timeout_is_not_a_runtime_failure(self):
        assert tester._runtime_failure_reason(
            "[program was still running after 8s with no crash -- EXPECTED for an "
            "interactive/animation program, this is NOT evidence of failure. Output so far: (none captured)]"
        ) is None

    def test_could_not_run_is_not_a_runtime_failure(self):
        assert tester._runtime_failure_reason("[could not run the program: some infra error]") is None

    def test_no_test_output_is_not_a_runtime_failure(self):
        assert tester._runtime_failure_reason(None) is None

    def test_review_short_circuits_to_challenge_without_calling_llm_on_real_crash(self, tmp_path, monkeypatch):
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("import sys\nsys.exit(1)\n")

        async def fail_if_called(payload, printer=None):
            raise AssertionError("LLM must not be consulted when a deterministic runtime failure is present")

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fail_if_called)

        result = asyncio.run(tester.review("fix a.py", "I fixed it, it's done.", tmp_path, before, model="m"))
        assert result.verdict == "CHALLENGE"
        assert "exited with code 1" in result.detail
        assert "fix the actual crash" in result.detail.lower()
        # is_runtime_error lets cli.squad.run_task give BleedingEdge-Coder an
        # ISOLATED "fix only this crash" retry instead of the broader
        # multi-issue feedback bundle -- see cli.squad._runtime_error_task_text.
        assert result.is_runtime_error is True

    def test_is_runtime_error_false_for_an_ordinary_llm_challenge(self, tmp_path, monkeypatch):
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")

        async def fake_stream_llm(payload, printer=None):
            return "CHALLENGE: this doesn't actually satisfy the task.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("fix a.py", "done", tmp_path, before, model="m"))
        assert result.verdict == "CHALLENGE"
        assert result.is_runtime_error is False

    def test_updates_the_live_context_counter_before_each_call(self, tmp_path, monkeypatch):
        """Regression: see cli.scout's identical test -- the footer's
        "ctx X/Y tok" counter never moved during Hulkbuster-Tester's turn
        either, since it only ever got updated from cli.agent.run()."""
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")

        ctx_calls = []
        monkeypatch.setattr(tester, "run_stats_update_ctx", lambda n: ctx_calls.append(n))

        async def fake_stream_llm(payload, printer=None):
            return "PASS: looks correct.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(tester.review("fix a.py", "done", tmp_path, before, model="m"))
        assert ctx_calls and ctx_calls[0] > 0

    def test_review_proceeds_to_llm_when_script_exits_cleanly(self, tmp_path, monkeypatch):
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")

        async def fake_stream_llm(payload, printer=None):
            return "PASS: runs cleanly and matches the task.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("fix a.py", "done", tmp_path, before, model="m"))
        assert result.verdict == "PASS"


class TestTesterReview:
    def test_pass_verdict_when_llm_says_pass(self, tmp_path, monkeypatch):
        (tmp_path / "a.py").write_text("x = 2\n")
        before = {"a.py": "some-old-hash"}

        async def fake_stream_llm(payload, printer=None):
            return "PASS: the file was genuinely changed as claimed.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("fix a.py", "I changed x to 2.", tmp_path, before, model="m"))
        assert result.verdict == "PASS"
        assert "a.py" in result.changed_files

    def test_challenge_verdict_when_llm_disagrees(self, tmp_path, monkeypatch):
        before = tester.snapshot(tmp_path)  # nothing changes — tmp_path stays empty

        async def fake_stream_llm(payload, printer=None):
            return ("CHALLENGE: claimed a.py was fixed but no file actually changed on disk."), None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("fix a.py", "I fixed a.py successfully.", tmp_path, before, model="m"))
        assert result.verdict == "CHALLENGE"

    def test_degrades_gracefully_if_llm_call_fails(self, tmp_path, monkeypatch):
        """Hulkbuster-Tester itself failing must not be held against the answer —
        defaults to PASS with an explanatory note, never raises."""
        async def fake_stream_llm(payload, printer=None):
            raise RuntimeError("LM Studio unreachable")

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("fix a.py", "done", tmp_path, {}, model="m"))
        assert result.verdict == "PASS"
        assert "itself failed" in result.detail

    def test_still_unparseable_after_followup_defaults_to_challenge_not_pass(self, tmp_path, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return "Thinking Process: still not concluding...", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("fix a.py", "done", tmp_path, {}, model="m"))
        assert result.verdict == "CHALLENGE"
        assert "inconclusive" in result.detail.lower()

    def test_json_wrapped_pass_is_recovered_not_discarded_as_inconclusive(self, tmp_path, monkeypatch):
        """Regression: diagnosed live (gemma-4-e4b) -- the verdict sometimes
        arrives wrapped in a JSON object instead of the required plain
        "PASS: .../CHALLENGE: ..." text, even after the forced plain-text
        follow-up. The real PASS must still be recovered rather than
        defaulting to an unverified CHALLENGE and burning an extra coder
        cycle re-doing work that was already correctly verified."""
        async def fake_stream_llm(payload, printer=None):
            return (
                '{ "verdict": "PASS: The function was successfully replaced with the '
                'tapered version, satisfying all structural requirements and matching '
                'the expected visual output shown in the provided screenshot." }',
                None, None,
            )

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("fix a.py", "done", tmp_path, {}, model="m"))
        assert result.verdict == "PASS"

    def test_good_verdict_not_discarded_when_a_gratuitous_tool_call_follows_it(self, tmp_path, monkeypatch):
        """Regression this directly fixes: diagnosed live (a Pong-sprite
        asset-generation step) -- the model's FIRST response already ended
        in a clean '{"result": "PASS", ...}', but ALSO attached a tool
        call, so the evidence loop continued to a second round whose
        response then rambled into something unparseable -- silently
        discarding the already-correct PASS instead of keeping it. A
        verdict found in a round's response is now authoritative even if
        a tool call was also requested alongside it."""
        calls = [
            ('{ "result": "PASS", "explanation": "matches the brief." }',
             [{"id": "tc1", "type": "function",
               "function": {"name": "view_image", "arguments": "{}"}}], None),
            ("Thinking Process: still reasoning, never concluding...", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        async def fake_dispatch(tc, root):
            return [{"role": "tool", "tool_call_id": "tc1", "content": "ok"}]

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(tester.cli_tools, "dispatch_tool_call", fake_dispatch)

        result = asyncio.run(tester.review("fix a.py", "done", tmp_path, {}, model="m"))
        assert result.verdict == "PASS"
        assert len(calls) == 1  # the second (ramble) response was never even consulted

    def test_json_wrapped_challenge_is_recovered_too(self, tmp_path, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return (
                '{ "verdict": "CHALLENGE: the band width was changed without being asked." }',
                None, None,
            )

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("fix a.py", "done", tmp_path, {}, model="m"))
        assert result.verdict == "CHALLENGE"

    def test_can_view_an_image_before_ruling(self, tmp_path, monkeypatch):
        """Per the squad's remit, Hulkbuster-Tester can look at a produced
        image (not just text evidence) before ruling on a visual dispute."""
        calls = []

        async def fake_stream_llm(payload, printer=None):
            calls.append(payload)
            if len(payload["messages"]) == 2:
                return None, [{
                    "id": "v1", "type": "function",
                    "function": {"name": "view_image", "arguments": json.dumps({"path": "plot.png"})},
                }], None
            tool_user_msgs = [m for m in payload["messages"]
                              if m.get("role") == "user" and isinstance(m.get("content"), list)]
            assert tool_user_msgs, "image content block must be in context before ruling"
            return "PASS: the plot looks correct.", None, None

        def fake_dispatch(name, args, root):
            return tester.cli_tools.VIEW_IMAGE_MARKER + "image/png|QUJD"

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(tester.cli_tools, "dispatch", fake_dispatch)

        result = asyncio.run(tester.review("plot something", "done, see plot.png", tmp_path, {}, model="m"))
        assert result.verdict == "PASS"

    def test_done_spec_is_included_in_the_evidence_when_given(self, tmp_path, monkeypatch):
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["evidence"] = payload["messages"][-1]["content"]
            return "PASS: satisfies the checklist.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(tester.review(
            "fix a.py", "done", tmp_path, {}, model="m",
            done_spec="- must do X\n- Out of scope: Y"))
        assert f"DEFINITION OF DONE (from {tester.spec.CODENAME})" in seen["evidence"]
        assert "must do X" in seen["evidence"]

    def test_no_done_spec_omits_the_definition_of_done_block(self, tmp_path, monkeypatch):
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["evidence"] = payload["messages"][-1]["content"]
            return "PASS: fine.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(tester.review("fix a.py", "done", tmp_path, {}, model="m"))
        assert "DEFINITION OF DONE" not in seen["evidence"]

    def test_step_desc_included_and_full_done_spec_not_required_mid_plan(self, tmp_path, monkeypatch):
        """
        cli.squad.run_task now drives BleedingEdge-Coder through
        Mark2-Architect's plan one step at a time -- a non-final step's
        review must name the CURRENT STEP and must NOT present the full
        Definition of Done as something this step alone must satisfy.
        """
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["evidence"] = payload["messages"][-1]["content"]
            return "PASS: this step is done.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(tester.review(
            "fix a.py", "done", tmp_path, before, model="m",
            done_spec="- must do X\n- Out of scope: Y",
            step_desc="Add the `greeting` field to User.", is_final_step=False))
        assert "CURRENT STEP OF THE PLAN YOU ARE REVIEWING" in seen["evidence"]
        assert "Add the `greeting` field to User." in seen["evidence"]
        assert f"DEFINITION OF DONE (from {tester.spec.CODENAME}) -- judge against THIS" not in seen["evidence"]
        assert "NOT the last step" in seen["evidence"]

    def test_final_step_still_requires_the_full_done_spec(self, tmp_path, monkeypatch):
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["evidence"] = payload["messages"][-1]["content"]
            return "PASS: all done.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(tester.review(
            "fix a.py", "done", tmp_path, before, model="m",
            done_spec="- must do X\n- Out of scope: Y",
            step_desc="Add a test for the new field.", is_final_step=True))
        assert "CURRENT STEP OF THE PLAN YOU ARE REVIEWING" in seen["evidence"]
        assert f"DEFINITION OF DONE (from {tester.spec.CODENAME}) -- judge against THIS" in seen["evidence"]
        assert "must do X" in seen["evidence"]

    def test_step_with_no_changed_files_challenges_without_calling_llm(self, tmp_path, monkeypatch):
        """
        Regression: diagnosed live running the squad against the blackhole-sim
        task -- a per-step review whose own prose said "the current step...
        was not completed" and "no files were changed on disk" still answered
        with the literal verdict "PASS", because the LLM's token choice
        contradicted its own stated reasoning. squad.run_task trusts that
        literal verdict to advance to the NEXT step, so this silently
        advanced through two fake "done" steps with zero real code changes
        across the whole run. A step whose job is to make some change cannot
        be genuinely done while before/after snapshots are identical --
        skip the LLM entirely, same as a nonzero exit code (see
        test_review_short_circuits_to_challenge_without_calling_llm_on_real_crash).
        """
        before = tester.snapshot(tmp_path)  # nothing changes -- tmp_path stays empty

        async def fail_if_called(payload, printer=None):
            raise AssertionError("LLM must not be consulted when zero files changed for a step")

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fail_if_called)

        result = asyncio.run(tester.review(
            "fix a.py", "Step done, see above.", tmp_path, before, model="m",
            step_desc="Add the `greeting` field to User.", is_final_step=False))
        assert result.verdict == "CHALLENGE"
        assert "no files were changed on disk" in result.detail

    def test_non_step_review_is_unaffected_by_the_no_changed_files_gate(self, tmp_path, monkeypatch):
        """The gate above is scoped to step_desc reviews only -- a plain
        (non-step) review with no changed files still goes to the LLM as
        before, unaffected."""
        before = tester.snapshot(tmp_path)

        async def fake_stream_llm(payload, printer=None):
            return "PASS: nothing needed to change.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("fix a.py", "already correct", tmp_path, before, model="m"))
        assert result.verdict == "PASS"

    def test_search_budget_capped_then_forced_to_rule(self, tmp_path, monkeypatch):
        stream_calls = []

        def make_search_tool_call(i):
            return None, [{
                "id": f"s{i}", "type": "function",
                "function": {"name": "search_web", "arguments": json.dumps({"query": f"q{i}"})},
            }], None

        async def fake_stream_llm(payload, printer=None):
            stream_calls.append(payload)
            if len(stream_calls) <= tester._MAX_EVIDENCE_CALLS + 1:
                return make_search_tool_call(len(stream_calls))
            assert "tools" not in payload or True  # final call may or may not carry tools param
            return "PASS: enough was gathered.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(tester.cli_tools, "dispatch", lambda name, args, root: "[result]")

        result = asyncio.run(tester.review("fix a.py", "done", tmp_path, {}, model="m"))
        assert result.verdict == "PASS"
        assert len(stream_calls) == tester._MAX_EVIDENCE_CALLS + 2


class TestReviewComparesAgainstReferenceImages:
    """
    Regression this directly fixes: diagnosed live -- a captured screenshot
    was already shown to Hulkbuster-Tester as evidence, but with no actual
    target image to compare it against, it could only judge visual
    correctness against a TEXT description (done_spec). Per the user's
    explicit request, the squad must compare the real rendered output
    against the original reference image(s) directly before ever reporting
    done -- not leave that comparison for the user to do by hand.
    """

    _FAKE_PNG = b"\x89PNG\r\n\x1a\nnot a real png but read_bytes() works fine"

    def _mock_screenshot_path(self, monkeypatch, tmp_path):
        shot = tmp_path / "shot.png"
        shot.write_bytes(self._FAKE_PNG)
        monkeypatch.setattr(tester, "_discover_test_command", lambda root, changed_files=None: None)
        monkeypatch.setattr(tester, "_single_changed_script", lambda changed_files: "a")
        monkeypatch.setattr(tester, "_run_script_command", lambda root, modname: "true")
        monkeypatch.setattr(tester, "_run_script_check", lambda root, cmd, timeout=8: "[exit 0]")
        monkeypatch.setattr(tester, "_capture_pygame_screenshots",
                             lambda root, modname, **kw: [shot])
        return shot

    def _ref_images(self):
        return [{"type": "image_url", "image_url": {"url": "data:image/png;base64,dGFyZ2V0"}}]

    def test_final_step_with_screenshot_and_images_compares_directly(self, tmp_path, monkeypatch):
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")
        self._mock_screenshot_path(monkeypatch, tmp_path)
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["messages"] = payload["messages"]
            return "PASS: matches the target.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(tester.review(
            "fix a.py to match the target", "done", tmp_path, before, model="m",
            images=self._ref_images(),
        ))
        # One message carries the live screenshot, a LATER one carries the
        # original reference image(s) -- both must actually be present.
        image_bearing = [m for m in seen["messages"]
                          if isinstance(m.get("content"), list)
                          and any(b.get("type") == "image_url" for b in m["content"])]
        assert len(image_bearing) == 2
        texts = " ".join(
            b["text"] for m in image_bearing for b in m["content"] if b.get("type") == "text"
        )
        assert "ORIGINAL reference image" in texts
        assert "compare the screenshot frame(s) above against these DIRECTLY" in texts

    def test_non_final_step_withholds_the_reference_image_comparison(self, tmp_path, monkeypatch):
        """An early step legitimately doesn't look like the finished target
        yet -- comparing against it mid-plan would produce spurious
        challenges, the same reason done_spec is withheld mid-plan."""
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")
        self._mock_screenshot_path(monkeypatch, tmp_path)
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["messages"] = payload["messages"]
            return "PASS: this step is done.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(tester.review(
            "fix a.py to match the target", "done", tmp_path, before, model="m",
            images=self._ref_images(), step_desc="Fix the background color.", is_final_step=False,
        ))
        image_bearing = [m for m in seen["messages"]
                          if isinstance(m.get("content"), list)
                          and any(b.get("type") == "image_url" for b in m["content"])]
        # Only the live screenshot -- NOT the reference images.
        assert len(image_bearing) == 1

    def test_no_images_given_behaves_exactly_as_before(self, tmp_path, monkeypatch):
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")
        self._mock_screenshot_path(monkeypatch, tmp_path)
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["messages"] = payload["messages"]
            return "PASS: fine.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(tester.review("fix a.py", "done", tmp_path, before, model="m"))
        image_bearing = [m for m in seen["messages"]
                          if isinstance(m.get("content"), list)
                          and any(b.get("type") == "image_url" for b in m["content"])]
        assert len(image_bearing) == 1  # just the screenshot, no crash/regression from the new param


class TestReviewLooksAtGeneratedAsset:
    """
    generated_asset_path -- regression this directly fixes: diagnosed live
    (a "ball sprite with reflection/highlight" GENERATE-IMAGE step) --
    _capture_pygame_screenshot only ever fires for a changed .py SCRIPT, so
    a step whose only changed file is a .png/.mp4 asset got NO visual
    evidence at all. Hulkbuster-Tester PASSED a genuinely blurry, washed-
    out, incoherent generated image purely because a plausibly-named file
    existed on disk -- the exact kind of quality failure only looking at
    the actual pixels can catch.
    """

    _FAKE_PNG = b"\x89PNG\r\n\x1a\nnot a real png but read_bytes() works fine"

    def _no_script_evidence(self, monkeypatch):
        # An asset-generation step's only changed file is an image, never a
        # .py script -- no test suite, no discoverable script, no screenshot.
        monkeypatch.setattr(tester, "_discover_test_command", lambda root, changed_files=None: None)
        monkeypatch.setattr(tester, "_single_changed_script", lambda changed_files: None)

    def test_generated_asset_image_is_attached_even_on_a_non_final_step(self, tmp_path, monkeypatch):
        before = tester.snapshot(tmp_path)
        asset = tmp_path / "assets" / "ball-sprite.png"
        asset.parent.mkdir()
        asset.write_bytes(self._FAKE_PNG)
        self._no_script_evidence(monkeypatch)
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["messages"] = payload["messages"]
            return "PASS: looks right.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(tester.review(
            "make a pong game", "assets/ball-sprite.png", tmp_path, before, model="m",
            step_desc="[GENERATE-IMAGE: ball sprite with reflection]", is_final_step=False,
            generated_asset_path=asset,
        ))
        image_bearing = [m for m in seen["messages"]
                          if isinstance(m.get("content"), list)
                          and any(b.get("type") == "image_url" for b in m["content"])]
        assert len(image_bearing) == 1
        texts = " ".join(
            b["text"] for m in image_bearing for b in m["content"] if b.get("type") == "text"
        )
        assert "generated for THIS step" in texts
        assert "blurry" in texts or "incoherent" in texts

    def test_no_generated_asset_path_behaves_exactly_as_before(self, tmp_path, monkeypatch):
        before = tester.snapshot(tmp_path)
        self._no_script_evidence(monkeypatch)
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["messages"] = payload["messages"]
            return "PASS: fine.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        (tmp_path / "a.py").write_text("x = 1\n")
        asyncio.run(tester.review("fix a.py", "done", tmp_path, before, model="m"))
        image_bearing = [m for m in seen["messages"]
                          if isinstance(m.get("content"), list)
                          and any(b.get("type") == "image_url" for b in m["content"])]
        assert image_bearing == []  # no crash/regression, no spurious image attached

    def test_non_image_asset_path_is_not_attached(self, tmp_path, monkeypatch):
        """EDITH-Animator produces .mp4 files -- not every generated asset
        is a still image this code path can attach as an image_url."""
        before = tester.snapshot(tmp_path)
        asset = tmp_path / "assets" / "clip.mp4"
        asset.parent.mkdir()
        asset.write_bytes(b"not a real mp4")
        self._no_script_evidence(monkeypatch)
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["messages"] = payload["messages"]
            return "PASS: fine.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(tester.review(
            "animate it", "assets/clip.mp4", tmp_path, before, model="m",
            step_desc="[GENERATE-VIDEO: idle clip]", is_final_step=False,
            generated_asset_path=asset,
        ))
        image_bearing = [m for m in seen["messages"]
                          if isinstance(m.get("content"), list)
                          and any(b.get("type") == "image_url" for b in m["content"])]
        assert image_bearing == []


class TestReviewMultiFrameScreenshots:
    """
    Regression this directly fixes: diagnosed live -- the user actually
    PLAYED a generated Pong game and found the ball flew out of bounds
    almost immediately (missing wall-bounce logic). A SINGLE screenshot
    (always the very first frame) can never catch this: everything looks
    fine before anything has had time to move. review() now captures
    several frames spaced across real elapsed time (see
    tester._capture_pygame_screenshots) and asks Hulkbuster-Tester to
    compare them for exactly this class of bug.
    """

    _FAKE_PNG = b"\x89PNG\r\n\x1a\nnot a real png but read_bytes() works fine"

    def _mock_multi_frame(self, monkeypatch, tmp_path, n: int):
        shots = []
        for i in range(n):
            p = tmp_path / f"shot{i}.png"
            p.write_bytes(self._FAKE_PNG)
            shots.append(p)
        monkeypatch.setattr(tester, "_discover_test_command", lambda root, changed_files=None: None)
        monkeypatch.setattr(tester, "_single_changed_script", lambda changed_files: "a")
        monkeypatch.setattr(tester, "_run_script_command", lambda root, modname: "true")
        monkeypatch.setattr(tester, "_run_script_check", lambda root, cmd, timeout=8: "[exit 0]")
        monkeypatch.setattr(tester, "_capture_pygame_screenshots", lambda root, modname, **kw: shots)
        return shots

    def _run_and_collect_images(self, monkeypatch, tmp_path, n: int):
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")
        self._mock_multi_frame(monkeypatch, tmp_path, n=n)
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["messages"] = payload["messages"]
            return "PASS: fine.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)
        asyncio.run(tester.review("build a game", "done", tmp_path, before, model="m"))
        return [m for m in seen["messages"]
                if isinstance(m.get("content"), list)
                and any(b.get("type") == "image_url" for b in m["content"])]

    def test_multiple_frames_are_all_attached_to_one_evidence_message(self, tmp_path, monkeypatch):
        image_bearing = self._run_and_collect_images(monkeypatch, tmp_path, n=3)
        assert len(image_bearing) == 1  # still one MESSAGE, carrying all 3 frames
        images_in_message = [b for b in image_bearing[0]["content"] if b.get("type") == "image_url"]
        assert len(images_in_message) == 3

    def test_multi_frame_note_asks_to_compare_frames_for_drift(self, tmp_path, monkeypatch):
        image_bearing = self._run_and_collect_images(monkeypatch, tmp_path, n=3)
        texts = " ".join(b["text"] for b in image_bearing[0]["content"] if b.get("type") == "text")
        assert "disappear or fly off" in texts

    def test_single_frame_omits_the_multi_frame_comparison_note(self, tmp_path, monkeypatch):
        image_bearing = self._run_and_collect_images(monkeypatch, tmp_path, n=1)
        texts = " ".join(b["text"] for b in image_bearing[0]["content"] if b.get("type") == "text")
        assert "disappear or fly off" not in texts

    def test_no_frames_captured_attaches_no_images(self, tmp_path, monkeypatch):
        image_bearing = self._run_and_collect_images(monkeypatch, tmp_path, n=0)
        assert image_bearing == []


class TestCapturePygameScreenshots:
    """
    tester._capture_pygame_screenshots -- the multi-frame capture harness
    itself (not review()'s use of it). A real pygame subprocess capture
    is exercised elsewhere in this session's manual verification; this
    covers the function's own contract around missing/partial frames.
    """

    def test_returns_only_frames_that_actually_exist_and_are_nonempty(self, tmp_path, monkeypatch):
        """A crash/timeout partway through means later frame paths were
        never written -- the function must filter those out, not return
        paths to nonexistent/empty files."""
        existing = tmp_path / "frame0.png"
        existing.write_bytes(b"real bytes")
        missing = tmp_path / "frame1.png"  # never written
        empty = tmp_path / "frame2.png"
        empty.write_bytes(b"")  # written but empty

        def fake_mktemp(suffix=""):
            idx = fake_mktemp.calls
            fake_mktemp.calls += 1
            return str([existing, missing, empty][idx])
        fake_mktemp.calls = 0

        monkeypatch.setattr(tester.tempfile, "mktemp", fake_mktemp)
        monkeypatch.setattr(tester.subprocess, "run", lambda *a, **kw: None)

        result = tester._capture_pygame_screenshots(tmp_path, "main", num_frames=3)
        assert result == [existing]
