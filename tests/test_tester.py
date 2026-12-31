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


class TestReviewSystemPromptOneIssueAtATime:
    """
    Prompt-text-only change, not otherwise testable as logic -- confirms
    the one-issue-at-a-time instruction (per the user's explicit request:
    a bundled multi-issue CHALLENGE causes a weaker local coder model to
    get confused or hallucinate a fix) is actually present, so an
    accidental revert of this specific wording would be caught.
    """

    def test_review_system_instructs_a_single_issue_per_challenge(self):
        assert "ONLY the single most important" in tester._REVIEW_SYSTEM
        assert "not bundle several issues" in tester._REVIEW_SYSTEM


class TestFoundationalViolationDetection:
    """
    Per the user's explicit request: a CHALLENGE meaning "the coder ignored
    a FOUNDATIONAL instruction from the plan" (a different approach/
    structure entirely) must be distinguishable from an ordinary CHALLENGE,
    so cli.squad can delete the offending files and force a fresh start
    instead of handing back an isolated single-issue patch retry.
    """

    def test_review_system_instructs_the_marker(self):
        assert "FOUNDATIONAL VIOLATION" in tester._REVIEW_SYSTEM

    def test_marker_detected_case_insensitively(self):
        assert tester._is_foundational_violation(
            "CHALLENGE: foundational violation -- built the wrong thing")
        assert tester._is_foundational_violation(
            "CHALLENGE: FOUNDATIONAL VIOLATION -- built the wrong thing")

    def test_ordinary_challenge_text_is_not_flagged(self):
        assert not tester._is_foundational_violation(
            "CHALLENGE: the score never increments past 1")

    def test_review_sets_foundational_violation_when_llm_flags_it(self, tmp_path, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return ("CHALLENGE: FOUNDATIONAL VIOLATION -- built an unrelated particle "
                     "simulation instead of the specified disk."), None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("build a disk", "done", tmp_path, {}, model="m"))
        assert result.verdict == "CHALLENGE"
        assert result.foundational_violation is True

    def test_review_leaves_foundational_violation_false_for_ordinary_challenge(self, tmp_path, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return "CHALLENGE: the score never increments.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("build a game", "done", tmp_path, {}, model="m"))
        assert result.verdict == "CHALLENGE"
        assert result.foundational_violation is False

    def test_review_leaves_foundational_violation_false_on_pass(self, tmp_path, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return "PASS: everything matches, FOUNDATIONAL VIOLATION is not a real risk here.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("build a game", "done", tmp_path, {}, model="m"))
        assert result.verdict == "PASS"
        assert result.foundational_violation is False


class TestDecisionModelWiring:
    """
    Per the user's own suggestion: an optional, fast secondary classifier
    role (cli.decision, e.g. Intern-Decision-4B) can be consulted at two
    points where review() otherwise has no real signal of its own -- a
    CHALLENGE with no "FOUNDATIONAL VIOLATION" marker in its text, and a
    verdict that's still unparseable after the forced follow-up. Fully
    optional: decision_model/decision_base_url default to None, and
    cli.decision.classify must never even be called in that case.
    """

    def test_not_configured_never_calls_classify(self, tmp_path, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return "CHALLENGE: the score never increments.", None, None

        async def fail_if_called(*a, **kw):
            raise AssertionError("decision.classify should not be called when not configured")

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(tester.decision, "classify", fail_if_called)

        result = asyncio.run(tester.review("build a game", "done", tmp_path, {}, model="m"))
        assert result.verdict == "CHALLENGE"
        assert result.foundational_violation is False

    def test_corroborates_foundational_violation_when_marker_absent(self, tmp_path, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return "CHALLENGE: built a completely different thing than specified.", None, None

        async def fake_classify(evidence, candidates, *, model, base_url, max_tokens=16):
            assert candidates == ["ORDINARY ISSUE", "FOUNDATIONAL VIOLATION"]
            assert model == "decider" and base_url == "http://d"
            # Regression: without this grounding, a classifier sees only two bare
            # labels next to a real problem and has every reason to pick whichever
            # sounds more serious -- live-diagnosed to misfire on ordinary bugs.
            assert tester.decision.FOUNDATIONAL_VIOLATION_CRITERIA in evidence
            return "FOUNDATIONAL VIOLATION"

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(tester.decision, "classify", fake_classify)

        result = asyncio.run(tester.review(
            "build a game", "done", tmp_path, {}, model="m",
            decision_model="decider", decision_base_url="http://d"))
        assert result.verdict == "CHALLENGE"
        assert result.foundational_violation is True

    def test_does_not_flip_an_ordinary_challenge_when_decision_model_disagrees(self, tmp_path, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return "CHALLENGE: the score never increments.", None, None

        async def fake_classify(evidence, candidates, *, model, base_url, max_tokens=16):
            return "ORDINARY ISSUE"

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(tester.decision, "classify", fake_classify)

        result = asyncio.run(tester.review(
            "build a game", "done", tmp_path, {}, model="m",
            decision_model="decider", decision_base_url="http://d"))
        assert result.foundational_violation is False

    def test_never_consulted_when_marker_already_present(self, tmp_path, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return "CHALLENGE: FOUNDATIONAL VIOLATION -- wrong approach entirely.", None, None

        async def fail_if_called(*a, **kw):
            raise AssertionError("decision.classify should not be called when the marker is already present")

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(tester.decision, "classify", fail_if_called)

        result = asyncio.run(tester.review(
            "build a game", "done", tmp_path, {}, model="m",
            decision_model="decider", decision_base_url="http://d"))
        assert result.foundational_violation is True

    def test_rescues_an_unparseable_verdict(self, tmp_path, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return "I'm really not sure about this one, hard to say either way.", None, None

        async def fake_classify(evidence, candidates, *, model, base_url, max_tokens=16):
            assert candidates == ["PASS", "CHALLENGE"]
            return "PASS"

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(tester.decision, "classify", fake_classify)

        result = asyncio.run(tester.review(
            "build a game", "done", tmp_path, {}, model="m",
            decision_model="decider", decision_base_url="http://d"))
        assert result.verdict == "PASS"
        assert tester.decision.CODENAME in result.detail

    def test_unparseable_verdict_without_decision_model_keeps_old_default(self, tmp_path, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return "I'm really not sure about this one, hard to say either way.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("build a game", "done", tmp_path, {}, model="m"))
        assert result.verdict == "CHALLENGE"
        assert "inconclusive" in result.detail


class TestSkillsWiring:
    def test_read_skill_tool_is_available(self):
        names = {t["function"]["name"] for t in tester._EVIDENCE_TOOLS}
        assert "read_skill" in names

    def test_discovery_block_for_squad_tester_is_injected_into_system_message(self, monkeypatch, tmp_path):
        from cli import skills

        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()
        (skills_dir / "a.md").write_text(
            "---\nname: a-skill\ndescription: Does A\ntriggers: alpha\n"
            "applies_to: squad:tester\n---\n\nBody.\n"
        )
        monkeypatch.setattr(skills, "SKILLS_ROOT", skills_dir)

        captured = {}

        async def fake_stream_llm(payload, printer=None):
            captured["system"] = payload["messages"][0]["content"]
            return "PASS: fine.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        before = tester.snapshot(tmp_path)
        asyncio.run(tester.review("task", "done", tmp_path, before, model="m"))
        assert "a-skill" in captured["system"]

    def test_read_skill_call_does_not_count_against_the_evidence_budget(self, monkeypatch, tmp_path):
        calls = []

        async def fake_stream_llm(payload, printer=None):
            calls.append(payload)
            if len(calls) <= tester._MAX_EVIDENCE_CALLS + 1:
                return None, [{
                    "id": f"c{len(calls)}", "type": "function",
                    "function": {"name": "read_skill", "arguments": json.dumps({"name": "x"})},
                }], None
            return "PASS: fine.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(tester.cli_tools, "dispatch", lambda name, args, root: "[skill text]")

        before = tester.snapshot(tmp_path)
        result = asyncio.run(tester.review("task", "done", tmp_path, before, model="m"))
        assert result.verdict == "PASS"
        # every round called read_skill (never counted toward evidence_calls),
        # so it took MAX_EVIDENCE_CALLS + 2 rounds to finally get the plain PASS
        assert len(calls) == tester._MAX_EVIDENCE_CALLS + 2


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
        Regression: diagnosed during the Mark42-Artist integration --
        snapshot() originally hashed ONLY .py files, so a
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
        (tmp_path / "data.bin").write_bytes(b"not tracked")
        (tmp_path / "app.exe").write_bytes(b"not tracked either")
        snap = tester.snapshot(tmp_path)
        assert snap == {}

    def test_hashes_misc_text_project_files_too(self, tmp_path):
        """
        Regression: diagnosed live during a Breakout-game squad challenge
        (fresh, non-git project dir) -- step 1 was "create requirements.txt",
        BleedingEdge-Coder's write_file genuinely succeeded, but snapshot()
        didn't track .txt at all, so review()'s "no files changed on disk
        for this step" deterministic pre-check CHALLENGEd a completed step
        for 2 wasted coder cycles until an unrelated .py file happened to
        be created in the same cycle too.
        """
        (tmp_path / "requirements.txt").write_text("pygame==2.5.2\n")
        (tmp_path / "package.json").write_text("{}")
        (tmp_path / "README.md").write_text("# hi")
        (tmp_path / "config.yaml").write_text("a: 1")
        snap = tester.snapshot(tmp_path)
        assert set(snap.keys()) == {"requirements.txt", "package.json", "README.md", "config.yaml"}

    def test_misc_text_file_change_is_detected_by_diff_snapshots(self, tmp_path):
        reqs = tmp_path / "requirements.txt"
        reqs.write_text("pygame==2.5.2\n")
        before = tester.snapshot(tmp_path)
        reqs.write_text("pygame==2.6.0\n")
        after = tester.snapshot(tmp_path)
        assert tester._diff_snapshots(before, after) == ["requirements.txt"]

    def test_hashes_web_source_files_too(self, tmp_path):
        """
        Regression: diagnosed live running a browser-based (HTML5 Canvas)
        game challenge end to end -- snapshot() originally hashed ONLY
        .py files and binary asset extensions, so index.html (the actual
        deliverable, edited every cycle) was INVISIBLE to it. A real
        missing feature (no win-state) and a dead button both passed
        review with "files actually changed on disk: none" in the
        evidence shown to the judge, on a cycle that genuinely rewrote
        the page.
        """
        (tmp_path / "index.html").write_text("<html></html>")
        (tmp_path / "app.js").write_text("console.log(1);")
        (tmp_path / "style.css").write_text("body { color: red; }")
        (tmp_path / "icon.svg").write_text("<svg></svg>")
        snap = tester.snapshot(tmp_path)
        assert set(snap.keys()) == {"index.html", "app.js", "style.css", "icon.svg"}

    def test_web_source_file_change_is_detected_by_diff_snapshots(self, tmp_path):
        html = tmp_path / "index.html"
        html.write_text("<html>v1</html>")
        before = tester.snapshot(tmp_path)
        html.write_text("<html>v2</html>")
        after = tester.snapshot(tmp_path)
        assert tester._diff_snapshots(before, after) == ["index.html"]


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

    def test_finds_flat_layout_test_file_at_project_root(self, tmp_path):
        (tmp_path / "test_existing.py").write_text("def test_x(): pass\n")
        cmd = tester._discover_test_command(tmp_path)
        assert cmd is not None
        assert "pytest" in cmd
        assert "test_existing.py" in cmd

    def test_flat_layout_test_file_does_not_pick_up_nested_packages_tests(self, tmp_path):
        (tmp_path / "test_existing.py").write_text("def test_x(): pass\n")
        d = tmp_path / "vendored" / "tests"
        d.mkdir(parents=True)
        (d / "test_vendored.py").write_text("def test_x(): pass\n")
        cmd = tester._discover_test_command(tmp_path)
        assert "test_existing.py" in cmd
        assert "vendored" not in cmd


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


class TestHtmlFallback:
    """
    _single_changed_html/_check_html_page/_capture_html_screenshots --
    browser-project equivalent of TestRunScriptCheckFallback, for a
    deliverable with no .py entrypoint at all (HTML5 Canvas/SVG game).
    Diagnosed live: without these, a browser-based challenge got NEITHER
    a runtime check NOR any play evidence -- see _WEB_SOURCE_EXTS's own
    comment for the concrete bugs (missing win-state, a dead button) that
    slipped through review as a result. Uses a real headless Chromium
    (Playwright) -- same realism level as TestRunScriptCheckFallback's
    own real python subprocess runs, not a mocked browser.
    """

    def test_single_changed_html_detected(self):
        assert tester._single_changed_html(["index.html"]) == "index.html"

    def test_multiple_changed_files_not_targeted(self):
        assert tester._single_changed_html(["a.html", "b.html"]) is None

    def test_nested_file_not_targeted(self):
        assert tester._single_changed_html(["pkg/index.html"]) is None

    def test_deleted_file_not_targeted(self):
        assert tester._single_changed_html(["index.html (deleted)"]) is None

    def test_no_changes_returns_none(self):
        assert tester._single_changed_html([]) is None
        assert tester._single_changed_html(None) is None

    def test_non_html_file_not_targeted(self):
        assert tester._single_changed_html(["app.js"]) is None

    def test_check_html_page_reports_clean_load(self, tmp_path):
        (tmp_path / "index.html").write_text("<html><body>Hello</body></html>")
        output = tester._check_html_page(tmp_path, "index.html")
        assert "no console/JS errors on load" in output
        assert "[exit 0]" in output

    def test_check_html_page_catches_uncaught_js_exception(self, tmp_path):
        """Regression this directly targets: diagnosed live -- a button's
        onclick handler that referenced an undefined function failed
        silently in the browser with NO evidence gathered at all before
        this existed (jarvis only ever loaded this page, not via a real
        browser, so a JS runtime error had nowhere to surface)."""
        (tmp_path / "index.html").write_text(
            "<html><body><script>thisFunctionDoesNotExist();</script></body></html>")
        output = tester._check_html_page(tmp_path, "index.html")
        assert "uncaught exception" in output
        assert "[exit 1]" in output

    def test_check_html_page_catches_console_error(self, tmp_path):
        (tmp_path / "index.html").write_text(
            "<html><body><script>console.error('something broke');</script></body></html>")
        output = tester._check_html_page(tmp_path, "index.html")
        assert "console.error: something broke" in output
        assert "[exit 1]" in output

    def test_check_html_page_missing_file_is_inconclusive_not_a_crash(self, tmp_path):
        output = tester._check_html_page(tmp_path, "index.html")
        assert "[could not load the page" in output
        assert "[exit" not in output

    def test_capture_html_screenshots_returns_real_frames(self, tmp_path):
        (tmp_path / "index.html").write_text("<html><body>Hello</body></html>")
        frames = tester._capture_html_screenshots(tmp_path, "index.html", num_frames=2, interval=0.05)
        assert len(frames) == 2
        for f in frames:
            assert f.is_file() and f.stat().st_size > 0

    def test_review_falls_back_to_loading_the_page_when_no_py_script(self, tmp_path, monkeypatch):
        (tmp_path / "index.html").write_text(
            "<html><body><script>thisFunctionDoesNotExist();</script></body></html>")
        before = {}  # empty snapshot — index.html looks newly added

        async def fake_stream_llm(payload, printer=None):
            raise AssertionError("runtime-failure gate should short-circuit before any LLM call")

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review(
            "build a web game", "Done — index.html was created.", tmp_path, before, model="m"))
        assert result.verdict == "CHALLENGE"
        assert result.is_runtime_error is True
        assert "uncaught exception" in result.test_output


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

    def test_degrades_to_challenge_on_final_step_if_llm_call_fails(self, tmp_path, monkeypatch):
        """Regression this directly fixes: diagnosed live on a Pong run --
        this used to ALWAYS fail open to PASS, even on the final step. A
        transient infra error (the external play-testing server returning
        a "Compute error" 500) during the FINAL review silently rubber-
        stamped the whole task as done, with zero actual verification
        ever having run -- a real bug (both spaceship paddles on the same
        side) slipped through exactly this gap. A failed-to-even-run
        review is not confirmation the task is done; CHALLENGE instead so
        it re-enters the squad's existing redesign/max_cycles bounds."""
        async def fake_stream_llm(payload, printer=None):
            raise RuntimeError("LM Studio unreachable")

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("fix a.py", "done", tmp_path, {}, model="m", is_final_step=True))
        assert result.verdict == "CHALLENGE"
        assert "could not actually run this review" in result.detail

    def test_degrades_to_pass_on_non_final_step_if_llm_call_fails(self, tmp_path, monkeypatch):
        """Blocking a cheap intermediate asset-generation step on a flaky
        review call isn't worth it -- the old lenient PASS is still right
        when it's not the squad's actual completion gate."""
        async def fake_stream_llm(payload, printer=None):
            raise RuntimeError("LM Studio unreachable")

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review(
            "fix a.py", "done", tmp_path, {}, model="m", is_final_step=False))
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

    def test_stalled_verdict_is_not_trusted_even_though_it_parses(self, tmp_path, monkeypatch):
        """Regression this directly fixes: diagnosed live -- Hulkbuster-
        Tester's CHALLENGE verdict degenerated into "The text is 250
        pixels from the top... 260 pixels... 400 pixels..." forever, and
        because the response still technically STARTED with "CHALLENGE:
        ", the old code happily accepted that garbled, cut-off ramble as
        the final answer purely because it parsed. Per the user's
        explicit request: on a detected stall, force ONE clean follow-up
        asking for a brief, unambiguous bullet-point summary first, then
        the verdict -- and pass THAT forward, not the truncated fragment
        of the runaway text."""
        calls = []

        async def fake_stream_llm(payload, printer=None):
            calls.append(payload)
            if len(calls) == 1:
                # A verdict that only "parses" because the repetition
                # detector cut it short mid-ramble.
                return ("CHALLENGE: The text is 250 pixels from the top, but the halo is 20 "
                         "pixels from the top. The text is 260 pixels from the top, but the "
                         "halo is 10 pixels from the", None, "repetition")
            return (
                "- The halo is not centered behind the title text.\n"
                "- Everything else matches the brief.\n"
                "CHALLENGE: the halo is off-center relative to the title text.",
                None, None,
            )

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        result = asyncio.run(tester.review("fix a.py", "done", tmp_path, {}, model="m"))
        assert result.verdict == "CHALLENGE"
        assert "halo is off-center" in result.detail
        assert "250 pixels" not in result.detail  # the garbled first attempt must not leak through
        assert len(calls) == 2
        nudge = calls[1]["messages"][-1]["content"]
        assert "bullet points" in nudge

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


class TestReviewInteractivePlay:
    """
    review()'s interactive_play/user_play_model/user_play_base_url params
    -- Rescue-User's own configured model actually PLAYING the final-step
    pygame program (see cli.user_gate.play_and_report) and reporting what
    it found as evidence, instead of only passively watching it run. The
    import is local/lazy inside review() (cli.user_gate already imports
    cli.tester at module top, so the reverse import must not happen at
    module load time) -- monkeypatch the real cli.user_gate module
    object's play_and_report attribute directly; review()'s lazy import
    picks up the patch.
    """

    def _mock_screenshot_path(self, monkeypatch, tmp_path):
        shot = tmp_path / "shot.png"
        shot.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        monkeypatch.setattr(tester, "_discover_test_command", lambda root, changed_files=None: None)
        monkeypatch.setattr(tester, "_single_changed_script", lambda changed_files: "a")
        monkeypatch.setattr(tester, "_run_script_command", lambda root, modname: "true")
        monkeypatch.setattr(tester, "_run_script_check", lambda root, cmd, timeout=8: "[exit 0]")
        monkeypatch.setattr(tester, "_capture_pygame_screenshots", lambda root, modname, **kw: [shot])

    def _fake_stream_llm_capturing(self, seen):
        async def fake_stream_llm(payload, printer=None):
            seen["messages"] = payload["messages"]
            return "PASS: fine.", None, None
        return fake_stream_llm

    def test_interactive_play_true_calls_play_and_report_and_folds_in_the_result(self, tmp_path, monkeypatch):
        from cli import user_gate
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")
        self._mock_screenshot_path(monkeypatch, tmp_path)
        play_calls = []

        async def fake_play_and_report(root, modname, *, model, base_url, **kw):
            play_calls.append((modname, model, base_url, kw.get("task_desc"), kw.get("done_spec")))
            return "Step 1: pressed up arrow -- paddle moved up.", None

        monkeypatch.setattr(user_gate, "play_and_report", fake_play_and_report)
        seen = {}
        monkeypatch.setattr(tester.coding_agent, "_stream_llm", self._fake_stream_llm_capturing(seen))

        verdict = asyncio.run(tester.review(
            "build a game", "done", tmp_path, before, model="m", done_spec="Ball must bounce off walls.",
            interactive_play=True, user_play_model="ui-tars", user_play_base_url="http://127.0.0.1:8092",
        ))

        # Regression this covers: task_desc/done_spec were NEVER actually
        # passed to play_and_report before this fix -- the harness's own
        # prompt silently rendered an empty task description every time.
        assert play_calls == [("a", "ui-tars", "http://127.0.0.1:8092", "build a game",
                                "Ball must bounce off walls.")]
        assert verdict.play_report == "Step 1: pressed up arrow -- paddle moved up."
        assert verdict.play_required is True
        assert verdict.play_verification_failed is False
        evidence_text = seen["messages"][1]["content"]
        assert "Rescue-User actually played the game" in evidence_text
        assert "pressed up arrow" in evidence_text

    def _mock_html_screenshot_path(self, monkeypatch, tmp_path):
        shot = tmp_path / "shot.png"
        shot.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        monkeypatch.setattr(tester, "_discover_test_command", lambda root, changed_files=None: None)
        monkeypatch.setattr(tester, "_single_changed_script", lambda changed_files: None)
        monkeypatch.setattr(tester, "_single_changed_html", lambda changed_files: "index.html")
        monkeypatch.setattr(tester, "_check_html_page", lambda root, html, timeout=8: "[exit 0]")
        monkeypatch.setattr(tester, "_capture_html_screenshots", lambda root, html, **kw: [shot])

    def test_interactive_play_with_html_entry_calls_the_browser_play_path(self, tmp_path, monkeypatch):
        """
        Same regression as the pygame test right above, for a browser-
        based deliverable (no .py entrypoint): review() must dispatch to
        user_gate.play_and_report_browser, not the pygame-only
        play_and_report, once _single_changed_html applies.
        """
        from cli import user_gate
        (tmp_path / "index.html").write_text("<html>v1</html>")
        before = tester.snapshot(tmp_path)
        (tmp_path / "index.html").write_text("<html>v2</html>")
        self._mock_html_screenshot_path(monkeypatch, tmp_path)
        pygame_play_calls = []
        browser_play_calls = []

        async def fake_play_and_report(root, modname, *, model, base_url, **kw):
            pygame_play_calls.append(modname)
            return "should not be called", None

        async def fake_play_and_report_browser(root, html_rel_path, *, model, base_url, **kw):
            browser_play_calls.append((html_rel_path, model, base_url, kw.get("task_desc"), kw.get("done_spec")))
            return "Step 1: click at (60, 30) -- New Game button clicked.", None

        monkeypatch.setattr(user_gate, "play_and_report", fake_play_and_report)
        monkeypatch.setattr(user_gate, "play_and_report_browser", fake_play_and_report_browser)
        seen = {}
        monkeypatch.setattr(tester.coding_agent, "_stream_llm", self._fake_stream_llm_capturing(seen))

        verdict = asyncio.run(tester.review(
            "build a web game", "done", tmp_path, before, model="m",
            done_spec="There must be a win-state.",
            interactive_play=True, user_play_model="qwen-vl", user_play_base_url="http://127.0.0.1:8093",
        ))

        assert pygame_play_calls == []
        assert browser_play_calls == [("index.html", "qwen-vl", "http://127.0.0.1:8093",
                                        "build a web game", "There must be a win-state.")]
        assert verdict.play_report == "Step 1: click at (60, 30) -- New Game button clicked."
        assert verdict.play_required is True
        assert verdict.play_verification_failed is False

    def test_interactive_play_false_never_calls_play_and_report(self, tmp_path, monkeypatch):
        from cli import user_gate
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")
        self._mock_screenshot_path(monkeypatch, tmp_path)
        play_calls = []

        async def fake_play_and_report(root, modname, *, model, base_url, **kw):
            play_calls.append(True)
            return "should never see this", None

        monkeypatch.setattr(user_gate, "play_and_report", fake_play_and_report)
        seen = {}
        monkeypatch.setattr(tester.coding_agent, "_stream_llm", self._fake_stream_llm_capturing(seen))

        verdict = asyncio.run(tester.review("build a game", "done", tmp_path, before, model="m"))

        assert play_calls == []
        assert verdict.play_report is None
        assert verdict.play_required is False
        assert verdict.play_verification_failed is False

    def test_play_and_report_failure_degrades_without_crashing_review(self, tmp_path, monkeypatch):
        """Belt-and-suspenders: play_and_report already has its own
        best-effort contract (returns None on failure), but review() must
        also survive an unexpected exception from it, not just a None
        return -- it must NOT crash, but per the user's explicit "make
        this mandatory" request, a required-but-failed play attempt is a
        deterministic CHALLENGE (within MAX_PLAY_VERIFICATION_RETRIES),
        never a silent PASS -- an inconclusive "we never actually played
        it" is not evidence the Definition of Done was honored."""
        from cli import user_gate
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")
        self._mock_screenshot_path(monkeypatch, tmp_path)

        async def fake_play_and_report(root, modname, *, model, base_url, **kw):
            raise RuntimeError("the play subprocess blew up")

        monkeypatch.setattr(user_gate, "play_and_report", fake_play_and_report)
        seen = {}
        monkeypatch.setattr(tester.coding_agent, "_stream_llm", self._fake_stream_llm_capturing(seen))

        verdict = asyncio.run(tester.review(
            "build a game", "done", tmp_path, before, model="m",
            interactive_play=True, user_play_model="ui-tars", user_play_base_url="http://127.0.0.1:8092",
        ))

        assert verdict.play_report is None
        assert verdict.verdict == "CHALLENGE"
        assert verdict.play_required is True
        assert verdict.play_verification_failed is True
        # The LLM must never even be consulted for this deterministic gate --
        # same "cheap, before any LLM call" philosophy as the other gates.
        assert "messages" not in seen

    def test_non_final_step_skips_interactive_play(self, tmp_path, monkeypatch):
        """Mirrors _capture_pygame_screenshots' own final-step-only scope
        -- an early step legitimately isn't the finished game yet."""
        from cli import user_gate
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")
        self._mock_screenshot_path(monkeypatch, tmp_path)
        play_calls = []

        async def fake_play_and_report(root, modname, *, model, base_url, **kw):
            play_calls.append(True)
            return "should never see this", None

        monkeypatch.setattr(user_gate, "play_and_report", fake_play_and_report)
        seen = {}
        monkeypatch.setattr(tester.coding_agent, "_stream_llm", self._fake_stream_llm_capturing(seen))

        asyncio.run(tester.review(
            "build a game", "done", tmp_path, before, model="m",
            interactive_play=True, user_play_model="ui-tars", user_play_base_url="http://127.0.0.1:8092",
            step_desc="an early step", is_final_step=False,
        ))

        assert play_calls == []

    def _failing_play(self, monkeypatch):
        from cli import user_gate
        async def fake_play_and_report(root, modname, *, model, base_url, **kw):
            return None, None  # play_and_report's own best-effort "failed" contract
        monkeypatch.setattr(user_gate, "play_and_report", fake_play_and_report)

    def test_streak_below_cap_hard_challenges_without_consulting_the_llm(self, tmp_path, monkeypatch):
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")
        self._mock_screenshot_path(monkeypatch, tmp_path)
        self._failing_play(monkeypatch)
        seen = {}
        monkeypatch.setattr(tester.coding_agent, "_stream_llm", self._fake_stream_llm_capturing(seen))

        for streak in range(tester.MAX_PLAY_VERIFICATION_RETRIES):
            verdict = asyncio.run(tester.review(
                "build a game", "done", tmp_path, before, model="m",
                interactive_play=True, user_play_model="ui-tars", user_play_base_url="http://127.0.0.1:8092",
                play_verification_failures=streak,
            ))
            assert verdict.verdict == "CHALLENGE"
            assert verdict.play_verification_failed is True
            assert "messages" not in seen

    def test_streak_at_cap_falls_through_to_llm_judgment(self, tmp_path, monkeypatch):
        """Regression this directly fixes: diagnosed-by-design -- a flat
        'play failed -> always CHALLENGE' would loop the squad's whole
        escalation cascade forever against a dead/misconfigured play
        server, which no amount of redesigning or re-gathering can fix.
        Once the streak is exhausted, a genuinely-fine result must still
        be able to PASS on the remaining evidence."""
        (tmp_path / "a.py").write_text("x = 1\n")
        before = tester.snapshot(tmp_path)
        (tmp_path / "a.py").write_text("x = 2\n")
        self._mock_screenshot_path(monkeypatch, tmp_path)
        self._failing_play(monkeypatch)
        seen = {}
        monkeypatch.setattr(tester.coding_agent, "_stream_llm", self._fake_stream_llm_capturing(seen))

        verdict = asyncio.run(tester.review(
            "build a game", "done", tmp_path, before, model="m",
            interactive_play=True, user_play_model="ui-tars", user_play_base_url="http://127.0.0.1:8092",
            play_verification_failures=tester.MAX_PLAY_VERIFICATION_RETRIES,
        ))

        # The LLM WAS consulted this time (streak exhausted, gate stood down).
        assert "messages" in seen
        assert verdict.verdict == "PASS"  # the fake LLM above always says PASS
        assert verdict.play_required is True
        assert verdict.play_verification_failed is True
        evidence_text = seen["messages"][1]["content"]
        assert "repeatedly failed to run" in evidence_text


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

    def test_generated_asset_evidence_tells_reviewer_not_to_reject_on_raw_pixel_size(self, tmp_path, monkeypatch):
        """Regression this directly fixes: diagnosed live -- Mark42-Artist
        deliberately generates at a larger working resolution than any
        "NxN" mentioned in the brief (see cli.artist._generation_size_
        from_brief), but Hulkbuster-Tester didn't know that, and
        CHALLENGEd a correctly-generated "32x32 pixel ball sprite" step
        purely because the raw file wasn't literally 32x32 -- an
        unwinnable, self-inflicted loop (resizing is a later CODE step's
        job, never the generation step's)."""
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
            step_desc="[GENERATE-IMAGE: a 32x32 pixel ball sprite]", is_final_step=False,
            generated_asset_path=asset,
        ))
        image_bearing = [m for m in seen["messages"]
                          if isinstance(m.get("content"), list)
                          and any(b.get("type") == "image_url" for b in m["content"])]
        texts = " ".join(
            b["text"] for m in image_bearing for b in m["content"] if b.get("type") == "text"
        )
        assert "don't match an 'NxN' mentioned in the brief" in texts
        assert "pixel count" in texts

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

    def test_unreadable_video_asset_path_is_not_attached(self, tmp_path, monkeypatch):
        """A corrupted/unreadable video file (ffmpeg frame-extraction
        fails) must degrade to no image attached, not a crash -- this
        code path is format-agnostic (see cli_tools.view_image), so it's
        the CONTENT, not the extension, that must gate the attach here."""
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
            "generate a clip", "assets/clip.mp4", tmp_path, before, model="m",
            step_desc="[GENERATE-IMAGE: idle clip]", is_final_step=False,
            generated_asset_path=asset,
        ))
        image_bearing = [m for m in seen["messages"]
                          if isinstance(m.get("content"), list)
                          and any(b.get("type") == "image_url" for b in m["content"])]
        assert image_bearing == []


class TestAlphaTransparencySummary:
    """
    _alpha_transparency_summary -- regression this directly fixes:
    diagnosed live -- a generated sprite with a genuinely, correctly
    transparent background (confirmed from the file's own alpha channel)
    was repeatedly CHALLENGEd as having a solid visible background color,
    because the vision reviewer's own encoder drops alpha and shows
    whatever meaningless RGB a diffusion model painted into the
    fully-transparent pixels. This computes ground truth directly from the
    file instead of relying on a vision model's necessarily-blind guess.
    """

    def _rgba(self, tmp_path, name, corner_alpha, fill_alpha=None):
        from PIL import Image
        img = Image.new("RGBA", (8, 8), (120, 60, 180, fill_alpha if fill_alpha is not None else 255))
        img.putpixel((0, 0), (120, 60, 180, corner_alpha))
        img.putpixel((7, 0), (120, 60, 180, corner_alpha))
        img.putpixel((0, 7), (120, 60, 180, corner_alpha))
        img.putpixel((7, 7), (120, 60, 180, corner_alpha))
        path = tmp_path / name
        img.save(path)
        return path

    def test_genuinely_transparent_corners_reported_as_such(self, tmp_path):
        path = self._rgba(tmp_path, "sprite.png", corner_alpha=0)
        summary = tester._alpha_transparency_summary(path)
        assert summary is not None
        assert "ARE genuinely fully transparent" in summary
        assert "do NOT challenge" in summary.lower() or "do not challenge" in summary.lower()

    def test_opaque_background_reported_as_genuine_failure(self, tmp_path):
        path = self._rgba(tmp_path, "sprite.png", corner_alpha=255)
        summary = tester._alpha_transparency_summary(path)
        assert summary is not None
        assert "NOT fully transparent" in summary
        assert "genuine transparency failure" in summary

    def test_fully_invisible_image_reported_distinctly(self, tmp_path):
        path = self._rgba(tmp_path, "sprite.png", corner_alpha=0, fill_alpha=0)
        summary = tester._alpha_transparency_summary(path)
        assert summary is not None
        assert "entire image is invisible" in summary

    def test_no_alpha_channel_reported_as_opaque(self, tmp_path):
        from PIL import Image
        path = tmp_path / "sprite.png"
        Image.new("RGB", (8, 8), (120, 60, 180)).save(path)
        summary = tester._alpha_transparency_summary(path)
        assert summary is not None
        assert "NO alpha channel at all" in summary

    def test_unreadable_file_returns_none_without_raising(self, tmp_path):
        path = tmp_path / "sprite.png"
        path.write_bytes(b"not a real png")
        assert tester._alpha_transparency_summary(path) is None


class TestReviewAppendsAlphaCheckOnlyWhenTransparencyIsRequired:
    """review() wiring for _alpha_transparency_summary: only injected when
    the step's own brief actually requires a transparent background --
    otherwise it's irrelevant noise risking a false "genuine failure"
    read on an asset that was never supposed to be transparent."""

    def _no_script_evidence(self, monkeypatch):
        monkeypatch.setattr(tester, "_discover_test_command", lambda root, changed_files=None: None)
        monkeypatch.setattr(tester, "_single_changed_script", lambda changed_files: None)

    def _rgba_asset(self, tmp_path, corner_alpha=0):
        from PIL import Image
        img = Image.new("RGBA", (8, 8), (120, 60, 180, 255))
        for xy in ((0, 0), (7, 0), (0, 7), (7, 7)):
            img.putpixel(xy, (120, 60, 180, corner_alpha))
        asset = tmp_path / "assets" / "sprite.png"
        asset.parent.mkdir()
        img.save(asset)
        return asset

    def test_alpha_check_injected_when_brief_requires_transparency(self, tmp_path, monkeypatch):
        before = tester.snapshot(tmp_path)
        asset = self._rgba_asset(tmp_path, corner_alpha=0)
        self._no_script_evidence(monkeypatch)
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["messages"] = payload["messages"]
            return "PASS: looks right.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(tester.review(
            "make a pong game", "assets/sprite.png", tmp_path, before, model="m",
            step_desc="[GENERATE-IMAGE: sprite, transparent background]", is_final_step=False,
            generated_asset_path=asset,
        ))
        texts = [m["content"] for m in seen["messages"] if isinstance(m.get("content"), str)]
        assert any("ALPHA CHANNEL CHECK" in t for t in texts)

    def test_alpha_check_not_injected_when_brief_does_not_mention_transparency(self, tmp_path, monkeypatch):
        before = tester.snapshot(tmp_path)
        asset = self._rgba_asset(tmp_path, corner_alpha=0)
        self._no_script_evidence(monkeypatch)
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["messages"] = payload["messages"]
            return "PASS: looks right.", None, None

        monkeypatch.setattr(tester.coding_agent, "_stream_llm", fake_stream_llm)

        asyncio.run(tester.review(
            "make a pong game", "assets/sprite.png", tmp_path, before, model="m",
            step_desc="[GENERATE-IMAGE: a gold coin sprite]", is_final_step=False,
            generated_asset_path=asset,
        ))
        texts = [m["content"] for m in seen["messages"] if isinstance(m.get("content"), str)]
        assert not any("ALPHA CHANNEL CHECK" in t for t in texts)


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
