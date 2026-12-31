"""
Unit tests for cli.user_gate (Rescue-User) — the human-in-the-loop gate,
plus its moondream-backed screenshot captioning: a pasted/mentioned image
in the feedback text should be replaced with a grounded caption from the
small VLM before being cascaded back to Hulkbuster-Tester/BleedingEdge-
Coder (both text-only consumers of that feedback).

Run with: python -m pytest tests/test_user_gate.py -v
"""
import asyncio
import json
import subprocess
import sys

sys.path.insert(0, ".")

from cli import user_gate
from cli.tester import Verdict


class TestAiPersonaSystemPromptOneIssueAtATime:
    """
    Prompt-text-only change, not otherwise testable as logic -- confirms
    the one-issue-at-a-time instruction (per the user's explicit request:
    a bundled multi-issue rejection causes a weaker local coder model to
    get confused or hallucinate a fix) is actually present in the
    headless persona's own system prompt, mirroring cli.tester.
    _REVIEW_SYSTEM's own equivalent addition.
    """

    def test_ai_persona_instructs_a_single_issue_per_rejection(self):
        assert "ONLY the single most important" in user_gate._AI_PERSONA_SYSTEM
        assert "do not bundle several issues" in user_gate._AI_PERSONA_SYSTEM

    def test_ai_persona_instructs_the_foundational_violation_marker(self):
        assert "FOUNDATIONAL VIOLATION" in user_gate._AI_PERSONA_SYSTEM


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

    def test_foundational_violation_marker_sets_the_flag(self):
        """
        Per the user's explicit request: a rejection meaning "the result
        ignores a FOUNDATIONAL instruction" (a different approach/structure
        entirely) must be distinguishable from an ordinary rejection, same
        concept as cli.tester.Verdict.foundational_violation, so cli.squad
        can delete the offending files and force a fresh start.
        """
        result = user_gate._parse_structured_verdict(
            "Approve: No\nRequest changes: FOUNDATIONAL VIOLATION -- renders particle trails "
            "instead of the required disk.\nAdditional comments: N/A")
        assert result.foundational_violation is True

    def test_ordinary_rejection_does_not_set_the_flag(self):
        result = user_gate._parse_structured_verdict(
            "Approve: No\nRequest changes: the score is never shown.\nAdditional comments: N/A")
        assert result.foundational_violation is False

    def test_approval_never_sets_the_flag_even_if_marker_present_elsewhere(self):
        result = user_gate._parse_structured_verdict(
            "Approve: Yes\nRequest changes: N/A\n"
            "Additional comments: no FOUNDATIONAL VIOLATION risk here.")
        assert result.approved is True
        assert result.foundational_violation is False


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

    def setup_method(self):
        user_gate._launched_viewer_proc = None

    teardown_method = setup_method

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

    def test_launched_in_its_own_session_not_the_parent_s_process_group(self, tmp_path, monkeypatch):
        """Regression this directly supports: diagnosed live -- a launched
        window with no process group of its own gets swept into whatever
        signal eventually ends jarvis-code's own session (closing the
        terminal, Ctrl+C), an ABRUPT kill rather than a clean one. See
        _stop_launched_viewer's own module-level comment for the macOS
        "MallocStackLogging" notice this chain of fixes eliminates."""
        kwargs_seen = {}

        def fake_popen(cmd, **kwargs):
            kwargs_seen.update(kwargs)
            return object()

        monkeypatch.setattr(user_gate.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(user_gate.coding_agent, "find_venv", lambda root: None)
        user_gate._launch_for_viewing(tmp_path, ["sim.py"])
        assert kwargs_seen.get("start_new_session") is True

    def test_a_still_running_previous_window_is_terminated_before_a_new_one_launches(self, tmp_path, monkeypatch):
        """Regression this directly fixes: diagnosed live -- a task stuck
        failing review for many cycles (e.g. "Try more cycles?" repeatedly)
        calls review_interactive, and therefore _launch_for_viewing, ONCE
        PER CYCLE -- each opening a brand new real window with no tracking
        of the previous one, leaving every earlier cycle's window running
        as an orphan. At most ONE live launched window should ever exist
        at a time."""
        class FakeProc:
            def __init__(self):
                self.terminated = False
                self.waited = False
            def poll(self):
                return None if not self.terminated else 0
            def terminate(self):
                self.terminated = True
            def wait(self, timeout=None):
                self.waited = True

        procs = [FakeProc(), FakeProc()]
        calls = iter(procs)

        def fake_popen(cmd, **kwargs):
            return next(calls)

        monkeypatch.setattr(user_gate.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(user_gate.coding_agent, "find_venv", lambda root: None)

        user_gate._launch_for_viewing(tmp_path, ["sim.py"])
        first_proc = user_gate._launched_viewer_proc
        assert first_proc is procs[0]
        assert not first_proc.terminated

        user_gate._launch_for_viewing(tmp_path, ["sim.py"])
        assert first_proc.terminated and first_proc.waited
        assert user_gate._launched_viewer_proc is procs[1]

    def test_stop_launched_viewer_is_a_noop_when_nothing_is_running(self):
        user_gate._launched_viewer_proc = None
        user_gate._stop_launched_viewer()  # must not raise
        assert user_gate._launched_viewer_proc is None

    def test_stop_launched_viewer_skips_an_already_exited_process(self):
        class FakeExitedProc:
            def poll(self):
                return 0  # already exited
            def terminate(self):
                raise AssertionError("must not terminate an already-exited process")

        user_gate._launched_viewer_proc = FakeExitedProc()
        user_gate._stop_launched_viewer()
        assert user_gate._launched_viewer_proc is None

    def test_stop_launched_viewer_falls_back_to_kill_on_terminate_failure(self):
        class FakeStubbornProc:
            def __init__(self):
                self.killed = False
            def poll(self):
                return None
            def terminate(self):
                pass
            def wait(self, timeout=None):
                raise TimeoutError("still running")
            def kill(self):
                self.killed = True

        proc = FakeStubbornProc()
        user_gate._launched_viewer_proc = proc
        user_gate._stop_launched_viewer()  # must not raise
        assert proc.killed is True
        assert user_gate._launched_viewer_proc is None


class TestBuildPlayHarness:
    """
    _build_play_harness -- pure string builder (no subprocess), mirroring
    cli.tester._capture_pygame_screenshots' own harness-construction
    style. The grammar it embeds is UI-TARS's own real, documented action
    space (confirmed against ByteDance's codes/ui_tars/prompt.py before
    writing this): a single key press is `hotkey(key='up')`, not a
    dedicated "press" action.
    """

    def test_harness_is_valid_python(self, tmp_path):
        harness = user_gate._build_play_harness(
            tmp_path / "game.py", max_steps=3, interval=0.5, base_url="http://127.0.0.1:8092",
            model="ui-tars", task_desc="a pong game", transcript_path=tmp_path / "t.json",
            frame_dir=tmp_path,
        )
        import ast
        ast.parse(harness)  # must not raise -- a syntax error here would only ever surface live, mid-run

    def test_harness_embeds_the_real_script_path_and_base_url(self, tmp_path):
        script = tmp_path / "pong.py"
        harness = user_gate._build_play_harness(
            script, max_steps=4, interval=0.5, base_url="http://127.0.0.1:8092", model="ui-tars",
            task_desc="task", transcript_path=tmp_path / "t.json", frame_dir=tmp_path,
        )
        assert str(script) in harness
        assert "http://127.0.0.1:8092" in harness
        assert "'ui-tars'" in harness

    def test_harness_hotkey_action_uses_pygame_event_post(self, tmp_path):
        """The core input-synthesis mechanism -- must inject via pygame's
        own event queue (KEYDOWN/KEYUP), not any OS-level automation."""
        harness = user_gate._build_play_harness(
            tmp_path / "game.py", max_steps=3, interval=0.5, base_url="http://x", model="m",
            task_desc="t", transcript_path=tmp_path / "t.json", frame_dir=tmp_path,
        )
        assert "pygame.event.post" in harness
        assert "pygame.KEYDOWN" in harness
        assert "pygame.KEYUP" in harness
        assert "pygame.K_UP" in harness  # at least the up-arrow mapping must be present

    def test_harness_recognizes_finished_action_as_an_early_stop(self, tmp_path):
        harness = user_gate._build_play_harness(
            tmp_path / "game.py", max_steps=5, interval=0.5, base_url="http://x", model="m",
            task_desc="t", transcript_path=tmp_path / "t.json", frame_dir=tmp_path,
        )
        assert "'finished'" in harness
        assert "done = True" in harness

    def test_max_steps_is_embedded_as_the_loop_bound(self, tmp_path):
        harness = user_gate._build_play_harness(
            tmp_path / "game.py", max_steps=7, interval=0.5, base_url="http://x", model="m",
            task_desc="t", transcript_path=tmp_path / "t.json", frame_dir=tmp_path,
        )
        assert "_MAX_STEPS = 7" in harness

    def test_done_spec_steers_the_prompt_toward_the_actual_requirements(self, tmp_path):
        """Per the user's explicit request: actions should be targeted at
        verifying FRIDAY-Spec's Definition of Done, not generic poking."""
        harness = user_gate._build_play_harness(
            tmp_path / "game.py", max_steps=3, interval=0.5, base_url="http://x", model="m",
            task_desc="t", transcript_path=tmp_path / "t.json", frame_dir=tmp_path,
            done_spec="Ball must bounce off top and bottom walls.",
        )
        assert "Definition of Done requires" in harness
        assert "Ball must bounce off top and bottom walls" in harness

    def test_no_done_spec_falls_back_to_generic_prompt(self, tmp_path):
        harness = user_gate._build_play_harness(
            tmp_path / "game.py", max_steps=3, interval=0.5, base_url="http://x", model="m",
            task_desc="t", transcript_path=tmp_path / "t.json", frame_dir=tmp_path,
        )
        assert "Definition of Done requires" not in harness
        assert "decide ONE action to try next" in harness


class TestPlayAndReport:
    """
    play_and_report -- runs the harness via subprocess.run (mirroring
    cli.tester._capture_pygame_screenshots' own blocking-call convention,
    NOT _launch_for_viewing's fire-and-forget Popen), reads back the JSON
    transcript it wrote, and formats it into a readable report. Never
    raises; returns None on any failure -- same best-effort posture as
    every other sub-agent's own-failure handling in this codebase.
    """

    def test_successful_play_returns_a_formatted_report(self, tmp_path, monkeypatch):
        captured = {}

        def fake_run(cmd, **kwargs):
            # Simulate the harness having written its transcript before
            # exiting -- find the transcript path the harness embedded by
            # re-deriving it the same way play_and_report does (captured
            # via the harness-builder call below instead, simpler).
            transcript_path = captured["transcript_path"]
            transcript_path.write_text(json.dumps([
                {"step": 0, "action_taken": "pressed up key", "frame_path": "f0.png"},
                {"step": 1, "action_taken": "pressed down key", "frame_path": "f1.png"},
            ]))
            class FakeCompletedProcess:
                returncode = 0
            return FakeCompletedProcess()

        real_builder = user_gate._build_play_harness
        def capturing_builder(*args, **kwargs):
            captured["transcript_path"] = kwargs["transcript_path"]
            return real_builder(*args, **kwargs)

        monkeypatch.setattr(user_gate, "_build_play_harness", capturing_builder)
        monkeypatch.setattr(user_gate.subprocess, "run", fake_run)
        monkeypatch.setattr(user_gate.coding_agent, "find_venv", lambda root: None)

        report, _play_frame = asyncio.run(user_gate.play_and_report(
            tmp_path, "game", model="ui-tars", base_url="http://127.0.0.1:8092"))

        assert report == "Step 1: pressed up key\nStep 2: pressed down key"

    def _capture_harness_base_url(self, monkeypatch):
        """Shared setup: intercepts _build_play_harness's own kwargs (the
        EXACT values play_and_report decided to pass through) without
        needing a real subprocess run at all."""
        captured = {}

        def fake_build_play_harness(*args, **kwargs):
            captured.update(kwargs)
            return "import sys\nsys.exit(0)\n"  # trivial, does nothing

        def fake_run(cmd, **kwargs):
            class FakeCompletedProcess:
                returncode = 0
            return FakeCompletedProcess()  # no transcript written -- fine, we only check the URL

        monkeypatch.setattr(user_gate, "_build_play_harness", fake_build_play_harness)
        monkeypatch.setattr(user_gate.subprocess, "run", fake_run)
        monkeypatch.setattr(user_gate.coding_agent, "find_venv", lambda root: None)
        return captured

    def test_bare_server_root_gets_the_chat_completions_path_appended(self, tmp_path, monkeypatch):
        """Regression this directly fixes: diagnosed live -- a role
        configured with a bare "base_url" (Mark42-Artist's own
        convention) hit a literal 404 POSTing to that bare root,
        since this module's own harness used to append the path ON TOP
        of whatever was passed in blindly."""
        captured = self._capture_harness_base_url(monkeypatch)
        asyncio.run(user_gate.play_and_report(
            tmp_path, "game", model="ui-tars", base_url="http://127.0.0.1:8092"))
        assert captured["base_url"] == "http://127.0.0.1:8092/v1/chat/completions"

    def test_bare_server_root_with_trailing_slash_is_handled(self, tmp_path, monkeypatch):
        captured = self._capture_harness_base_url(monkeypatch)
        asyncio.run(user_gate.play_and_report(
            tmp_path, "game", model="ui-tars", base_url="http://127.0.0.1:8092/"))
        assert captured["base_url"] == "http://127.0.0.1:8092/v1/chat/completions"

    def test_already_full_chat_completions_url_is_used_as_is(self, tmp_path, monkeypatch):
        """The OTHER real shape "user"'s own base_url can be configured
        in: the full "/v1/chat/completions" URL review_headless's shared
        cli.agent.set_endpoint_override path requires (see --coder-
        base-url's own documented convention). Must NOT be mangled into
        a doubled-up ".../v1/v1/chat/completions" by a naive strip-then-
        reappend."""
        captured = self._capture_harness_base_url(monkeypatch)
        asyncio.run(user_gate.play_and_report(
            tmp_path, "game", model="ui-tars", base_url="http://127.0.0.1:8092/v1/chat/completions"))
        assert captured["base_url"] == "http://127.0.0.1:8092/v1/chat/completions"

    def test_done_spec_is_passed_through_to_the_harness_builder(self, tmp_path, monkeypatch):
        captured = self._capture_harness_base_url(monkeypatch)
        asyncio.run(user_gate.play_and_report(
            tmp_path, "game", model="ui-tars", base_url="http://127.0.0.1:8092",
            done_spec="Ball must bounce off walls."))
        assert captured["done_spec"] == "Ball must bounce off walls."

    def test_missing_transcript_returns_none(self, tmp_path, monkeypatch):
        def fake_run(cmd, **kwargs):
            class FakeCompletedProcess:
                returncode = 0
            return FakeCompletedProcess()  # harness never wrote a transcript (crashed before exit)

        monkeypatch.setattr(user_gate.subprocess, "run", fake_run)
        monkeypatch.setattr(user_gate.coding_agent, "find_venv", lambda root: None)

        report, _play_frame = asyncio.run(user_gate.play_and_report(
            tmp_path, "game", model="ui-tars", base_url="http://127.0.0.1:8092"))
        assert report is None

    def test_empty_transcript_returns_none(self, tmp_path, monkeypatch):
        captured = {}
        def fake_run(cmd, **kwargs):
            captured["transcript_path"].write_text("[]")
            class FakeCompletedProcess:
                returncode = 0
            return FakeCompletedProcess()

        real_builder = user_gate._build_play_harness
        def capturing_builder(*args, **kwargs):
            captured["transcript_path"] = kwargs["transcript_path"]
            return real_builder(*args, **kwargs)

        monkeypatch.setattr(user_gate, "_build_play_harness", capturing_builder)
        monkeypatch.setattr(user_gate.subprocess, "run", fake_run)
        monkeypatch.setattr(user_gate.coding_agent, "find_venv", lambda root: None)

        report, _play_frame = asyncio.run(user_gate.play_and_report(
            tmp_path, "game", model="ui-tars", base_url="http://127.0.0.1:8092"))
        assert report is None

    def test_subprocess_timeout_returns_none_not_raises(self, tmp_path, monkeypatch):
        def fake_run(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd="x", timeout=90)

        monkeypatch.setattr(user_gate.subprocess, "run", fake_run)
        monkeypatch.setattr(user_gate.coding_agent, "find_venv", lambda root: None)

        report, _play_frame = asyncio.run(user_gate.play_and_report(
            tmp_path, "game", model="ui-tars", base_url="http://127.0.0.1:8092"))
        assert report is None

    def test_corrupt_transcript_json_returns_none_not_raises(self, tmp_path, monkeypatch):
        captured = {}
        def fake_run(cmd, **kwargs):
            captured["transcript_path"].write_text("not valid json {{{")
            class FakeCompletedProcess:
                returncode = 0
            return FakeCompletedProcess()

        real_builder = user_gate._build_play_harness
        def capturing_builder(*args, **kwargs):
            captured["transcript_path"] = kwargs["transcript_path"]
            return real_builder(*args, **kwargs)

        monkeypatch.setattr(user_gate, "_build_play_harness", capturing_builder)
        monkeypatch.setattr(user_gate.subprocess, "run", fake_run)
        monkeypatch.setattr(user_gate.coding_agent, "find_venv", lambda root: None)

        report, _play_frame = asyncio.run(user_gate.play_and_report(
            tmp_path, "game", model="ui-tars", base_url="http://127.0.0.1:8092"))
        assert report is None


class TestExtractPoint:
    """
    _extract_point's coordinate convention and parsing robustness --
    diagnosed live against the real qwen/qwen3-vl-4b model used for the
    "user" role: it reports coordinates on a 0-1000 normalized scale
    regardless of the prompt's "ABSOLUTE PIXEL" instruction, sometimes
    drops the "key=" wrapper entirely, and (for drag) its two points used
    to get truncated by a non-greedy action regex before ever reaching
    this function.
    """

    def test_rescales_start_box_from_normalized_to_real_pixels(self):
        pt = user_gate._extract_point("start_box='(500,500)'", "start_box", 1024, 768)
        assert pt == (512, 384)

    def test_rescales_bounding_box_center_from_normalized_to_real_pixels(self):
        pt = user_gate._extract_point("start_box='(0,0,1000,1000)'", "start_box", 1024, 768)
        assert pt == (512, 384)

    def test_no_width_height_returns_raw_unscaled_numbers(self):
        pt = user_gate._extract_point("start_box='(60,30)'", "start_box")
        assert pt == (60, 30)

    def test_bare_positional_pair_with_no_key_wrapper(self):
        pt = user_gate._extract_point("500, 500", "start_box", 1024, 768)
        assert pt == (512, 384)

    def test_bare_positional_pair_picks_second_pair_for_end_box(self):
        pt = user_gate._extract_point("100, 100, 500, 500", "end_box", 1024, 768)
        assert pt == (512, 384)

    def test_missing_point_returns_none(self):
        assert user_gate._extract_point("nothing here", "start_box", 1024, 768) is None

    def test_browser_action_regex_captures_full_drag_args_not_truncated(self):
        m = user_gate._BROWSER_ACTION_RE.search(
            "Action: drag(start_box='(100,200)', end_box='(300,400)')")
        assert m is not None
        assert m.group(1) == "drag"
        p1 = user_gate._extract_point(m.group(2), "start_box", 1024, 768)
        p2 = user_gate._extract_point(m.group(2), "end_box", 1024, 768)
        assert p1 is not None and p2 is not None
        assert p1 != p2


class TestPlayAndReportBrowser:
    """
    play_and_report_browser -- browser-project equivalent of
    TestPlayAndReport, for a deliverable with no .py/pygame entrypoint at
    all. Runs against a REAL headless Chromium (Playwright, already
    installed for this project) rather than a mocked browser -- same
    realism level TestPlayAndReport's own real subprocess.run calls use
    for the pygame path; only the VLM's HTTP response is faked (same
    monkeypatch pattern test_agent_vision_fallback.py already uses for
    httpx.AsyncClient).
    """

    def _fake_vlm_client(self, responses: list[str]):
        """Returns each of `responses` in order (one per .post() call,
        matching one play-step each), as a real-shaped chat-completions
        JSON body."""
        calls = []

        class FakeResponse:
            def __init__(self, text):
                self._text = text

            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {"content": self._text}}]}

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, url, json=None):
                calls.append((url, json))
                return FakeResponse(responses[len(calls) - 1])

        return FakeClient(), calls

    def test_missing_page_returns_none(self, tmp_path, monkeypatch):
        fake_client, _ = self._fake_vlm_client(["Thought: x\nAction: finished(content='x')"])
        monkeypatch.setattr(user_gate.httpx, "AsyncClient", lambda *a, **kw: fake_client)

        report, frame = asyncio.run(user_gate.play_and_report_browser(
            tmp_path, "index.html", model="qwen-vl", base_url="http://127.0.0.1:8093"))
        assert report is None
        assert frame is None

    def test_successful_play_clicks_a_real_button_and_reports_it(self, tmp_path, monkeypatch):
        (tmp_path / "index.html").write_text(
            "<html><body><button id='btn' style='position:absolute;left:10px;top:10px;"
            "width:100px;height:40px;'>Click me</button></body></html>")
        # The model reports coordinates normalized to a 0-1000 scale (confirmed
        # live against the real qwen/qwen3-vl-4b), not raw pixels -- (59, 39)
        # here rescales to (60, 30) on the real 1024x768 viewport, landing
        # inside the button at left:10/top:10/width:100/height:40.
        fake_client, calls = self._fake_vlm_client([
            "Thought: click the button\nAction: click(start_box='(59,39)')",
            "Thought: done\nAction: finished(content='button clicked fine')",
        ])
        monkeypatch.setattr(user_gate.httpx, "AsyncClient", lambda *a, **kw: fake_client)

        report, frame = asyncio.run(user_gate.play_and_report_browser(
            tmp_path, "index.html", model="qwen-vl", base_url="http://127.0.0.1:8093",
            max_steps=3))

        assert report is not None
        assert "click at (60, 30)" in report

    def test_hotkey_presses_a_real_key_and_reports_it(self, tmp_path, monkeypatch):
        (tmp_path / "index.html").write_text(
            "<html><body><div id='out'>none</div><script>"
            "document.addEventListener('keydown', e => { document.getElementById('out').textContent = e.code; });"
            "</script></body></html>")
        fake_client, calls = self._fake_vlm_client([
            "Thought: move left\nAction: hotkey(key='left')",
            "Thought: done\nAction: finished(content='pressed left')",
        ])
        monkeypatch.setattr(user_gate.httpx, "AsyncClient", lambda *a, **kw: fake_client)

        report, frame = asyncio.run(user_gate.play_and_report_browser(
            tmp_path, "index.html", model="qwen-vl", base_url="http://127.0.0.1:8093",
            max_steps=3))

        assert report is not None
        assert "pressed left key" in report
        assert "model ended session" in report
        assert len(calls) == 2
        assert frame is not None and frame.is_file() and frame.stat().st_size > 0

    def test_unparseable_point_is_recorded_not_raised(self, tmp_path, monkeypatch):
        (tmp_path / "index.html").write_text("<html><body>hi</body></html>")
        fake_client, _ = self._fake_vlm_client([
            "Thought: hmm\nAction: click(start_box='nonsense')",
        ])
        monkeypatch.setattr(user_gate.httpx, "AsyncClient", lambda *a, **kw: fake_client)

        report, _frame = asyncio.run(user_gate.play_and_report_browser(
            tmp_path, "index.html", model="qwen-vl", base_url="http://127.0.0.1:8093",
            max_steps=1))
        assert report is not None
        assert "unparseable point" in report

    def test_bare_server_root_gets_the_chat_completions_path_appended(self, tmp_path, monkeypatch):
        (tmp_path / "index.html").write_text("<html><body>hi</body></html>")
        fake_client, calls = self._fake_vlm_client([
            "Thought: done\nAction: finished(content='x')",
        ])
        monkeypatch.setattr(user_gate.httpx, "AsyncClient", lambda *a, **kw: fake_client)

        asyncio.run(user_gate.play_and_report_browser(
            tmp_path, "index.html", model="qwen-vl", base_url="http://127.0.0.1:8093", max_steps=1))
        assert calls[0][0] == "http://127.0.0.1:8093/v1/chat/completions"

    def test_done_spec_is_included_in_the_prompt(self, tmp_path, monkeypatch):
        (tmp_path / "index.html").write_text("<html><body>hi</body></html>")
        fake_client, calls = self._fake_vlm_client([
            "Thought: done\nAction: finished(content='x')",
        ])
        monkeypatch.setattr(user_gate.httpx, "AsyncClient", lambda *a, **kw: fake_client)

        asyncio.run(user_gate.play_and_report_browser(
            tmp_path, "index.html", model="qwen-vl", base_url="http://127.0.0.1:8093",
            max_steps=1, done_spec="There must be a win-state with a reset button."))
        prompt_text = calls[0][1]["messages"][0]["content"][0]["text"]
        assert "win-state with a reset button" in prompt_text

    def test_no_playwright_returns_none(self, tmp_path, monkeypatch):
        import builtins
        real_import = builtins.__import__

        def fake_import(name, *a, **kw):
            if name == "playwright.async_api":
                raise ImportError("no playwright")
            return real_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        (tmp_path / "index.html").write_text("<html></html>")
        report, frame = asyncio.run(user_gate.play_and_report_browser(
            tmp_path, "index.html", model="qwen-vl", base_url="http://127.0.0.1:8093"))
        assert report is None and frame is None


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

    def test_degrades_to_not_approved_if_llm_call_fails(self, monkeypatch):
        """Regression this directly fixes: diagnosed live on a Pong run --
        this used to fail OPEN (approved=True) on any exception here,
        which meant a transient infra error during the FINAL review
        silently rubber-stamped the task as done with zero actual
        verification. A real bug (both spaceship paddles on the same
        side) slipped through exactly this gap. An infra failure here is
        not confirmation the task is broken, but it's also not
        confirmation it's fine -- match the same conservative default
        already used for an unparseable response."""
        async def fake_stream_llm(payload, printer=None):
            raise RuntimeError("down")

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))
        assert result.approved is False
        assert "down" in result.feedback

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

    def test_second_nudge_retry_can_still_resolve_to_approve(self, monkeypatch):
        """Regression this directly fixes: diagnosed live -- a single
        nudge retry wasn't always enough to break this model's repeated
        self-doubt loops ("Wait, I should check...") even on an already-
        correct result, costing a whole squad cycle every time it
        defaulted to NOT approved. review_headless now gives the stalled
        model up to _HEADLESS_NUDGE_RETRIES nudges before giving up."""
        calls = [
            "Thinking Process:\nstill reasoning, no decision yet...",
            "Wait, I should check this again...\nWait, one more check...",
            "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A",
        ]
        seen_temperatures = []

        async def fake_stream_llm(payload, printer=None):
            seen_temperatures.append(payload["temperature"])
            return calls.pop(0), None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))

        assert result.approved is True
        assert seen_temperatures == [0.2, 0.0, 0.0]

    def test_gives_up_as_not_approved_after_exhausting_all_nudge_retries(self, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return "Wait, I should check this again... still no decision.", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))

        assert result.approved is False
        assert "inconclusive/truncated" in result.feedback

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

    def test_play_report_is_included_in_the_prompt_when_given(self, monkeypatch):
        """play_report -- the SAME cycle's already-gathered interactive-
        play evidence (see cli.user_gate.play_and_report), threaded
        through rather than re-played a second time for this review."""
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["user_msg"] = payload["messages"][-1]["content"]
            return "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m",
            play_report="Step 1: pressed up arrow -- paddle moved up correctly."))
        assert "ACTUALLY PLAYED" in seen["user_msg"]
        assert "paddle moved up correctly" in seen["user_msg"]

    def test_no_play_report_behaves_exactly_as_before(self, monkeypatch):
        seen = {}

        async def fake_stream_llm(payload, printer=None):
            seen["user_msg"] = payload["messages"][-1]["content"]
            return "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))
        assert "ACTUALLY PLAYED" not in seen["user_msg"]

    def test_play_required_without_a_report_is_a_hard_rejection(self, monkeypatch):
        """Regression this directly fixes: per the user's explicit "make
        this mandatory" request -- in a fully unattended run, there is no
        real human to independently verify, so this persona must never
        approve a step it has zero confirmation was actually exercised by
        real input. Deterministic, checked BEFORE any prompt is built or
        the LLM consulted at all."""
        llm_calls = []

        async def fake_stream_llm(payload, printer=None):
            llm_calls.append(payload)
            return "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        ruling = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m",
            play_required=True, play_report=None))

        assert ruling.approved is False
        assert "did not actually run" in ruling.feedback
        assert llm_calls == []

    def test_play_required_with_a_report_proceeds_normally(self, monkeypatch):
        """The gate must only fire on the ABSENCE of a report, not simply
        because play was required -- a successful play attempt should
        reach the LLM exactly like today."""
        llm_calls = []

        async def fake_stream_llm(payload, printer=None):
            llm_calls.append(payload)
            return "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        ruling = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m",
            play_required=True, play_report="Step 1: pressed up -- it moved."))

        assert ruling.approved is True
        assert len(llm_calls) == 1

    def test_still_unparseable_after_follow_up_defaults_to_not_approved(self, monkeypatch):
        """Conservative default, matching cli.tester.review's own asymmetric-
        risk choice: an inconclusive verdict must never silently resolve as
        approval — a false REQUEST CHANGES costs one extra round, a false
        APPROVE ships broken work."""
        calls = [
            ("Thinking Process:\nstill reasoning with no conclusion in sight...", None, None),
            ("Thinking Process:\nstill reasoning, forced follow-up ignored...", None, None),
            ("Thinking Process:\nstill reasoning, second nudge also ignored...", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))
        assert result.approved is False
        assert "inconclusive" in result.feedback.lower()


class TestReviewHeadlessDecisionModelWiring:
    """
    Mirrors cli.tester's own TestDecisionModelWiring (tests/test_tester.py)
    for Rescue-User's headless persona: the same optional, fast secondary
    classifier (cli.decision, e.g. Intern-Decision-4B) is consulted at the
    same two points -- a rejection with no "FOUNDATIONAL VIOLATION" marker,
    and a verdict that's still unparseable after the forced follow-up.
    decision_model/decision_base_url default to None, and cli.decision.
    classify must never be called in that case.
    """

    def test_not_configured_never_calls_classify(self, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return ("Approve: No\nRequest changes: the button is the wrong color.\n"
                     "Additional comments: N/A"), None, None

        async def fail_if_called(*a, **kw):
            raise AssertionError("decision.classify should not be called when not configured")

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(user_gate.decision, "classify", fail_if_called)

        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m"))
        assert result.approved is False
        assert result.foundational_violation is False

    def test_corroborates_foundational_violation_when_marker_absent(self, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return ("Approve: No\nRequest changes: built a completely different thing "
                     "than requested.\nAdditional comments: N/A"), None, None

        async def fake_classify(evidence, candidates, *, model, base_url, max_tokens=16):
            assert candidates == ["ORDINARY ISSUE", "FOUNDATIONAL VIOLATION"]
            assert model == "decider" and base_url == "http://d"
            # Regression: without this grounding, a classifier sees only two bare
            # labels next to a real problem and has every reason to pick whichever
            # sounds more serious -- live-diagnosed to misfire on ordinary bugs.
            assert user_gate.decision.FOUNDATIONAL_VIOLATION_CRITERIA in evidence
            return "FOUNDATIONAL VIOLATION"

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(user_gate.decision, "classify", fake_classify)

        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m",
            decision_model="decider", decision_base_url="http://d"))
        assert result.approved is False
        assert result.foundational_violation is True

    def test_does_not_flip_an_ordinary_rejection_when_decision_model_disagrees(self, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return ("Approve: No\nRequest changes: the button is the wrong color.\n"
                     "Additional comments: N/A"), None, None

        async def fake_classify(evidence, candidates, *, model, base_url, max_tokens=16):
            return "ORDINARY ISSUE"

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(user_gate.decision, "classify", fake_classify)

        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m",
            decision_model="decider", decision_base_url="http://d"))
        assert result.foundational_violation is False

    def test_never_consulted_on_approval(self, monkeypatch):
        async def fake_stream_llm(payload, printer=None):
            return "Approve: Yes\nRequest changes: N/A\nAdditional comments: N/A", None, None

        async def fail_if_called(*a, **kw):
            raise AssertionError("decision.classify should not be called on an approval")

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(user_gate.decision, "classify", fail_if_called)

        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m",
            decision_model="decider", decision_base_url="http://d"))
        assert result.approved is True

    def test_rescues_an_unparseable_verdict(self, monkeypatch):
        calls = [
            ("Thinking Process:\nstill reasoning with no conclusion in sight...", None, None),
            ("Thinking Process:\nstill reasoning, forced follow-up ignored...", None, None),
            ("Thinking Process:\nstill reasoning, second nudge also ignored...", None, None),
        ]

        async def fake_stream_llm(payload, printer=None):
            return calls.pop(0)

        async def fake_classify(evidence, candidates, *, model, base_url, max_tokens=16):
            assert candidates == ["APPROVE", "REJECT"]
            return "APPROVE"

        monkeypatch.setattr(user_gate.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(user_gate.decision, "classify", fake_classify)

        result = asyncio.run(user_gate.review_headless(
            "add a button", "added it", Verdict("PASS", "ok", [], None), model="m",
            decision_model="decider", decision_base_url="http://d"))
        assert result.approved is True

    def test_unparseable_verdict_without_decision_model_keeps_old_default(self, monkeypatch):
        calls = [
            ("Thinking Process:\nstill reasoning with no conclusion in sight...", None, None),
            ("Thinking Process:\nstill reasoning, forced follow-up ignored...", None, None),
            ("Thinking Process:\nstill reasoning, second nudge also ignored...", None, None),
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


class TestOfferToSaveSkillDuringInteractiveReview:
    """
    Squad-side Consolidation (see cli.skills), gated on a real human
    rejecting a result and explaining why during review_interactive --
    deliberately NOT wired to Hulkbuster-Tester's own CHALLENGE verdict,
    since that verdict has been wrong in practice this session; a real
    person's own correction is the one squad-side signal trusted enough
    to write a persistent, cross-session skill from.
    """

    def _prompts(self, monkeypatch, answers):
        it = iter(answers)

        async def fake_prompt(self, *a, **k):
            return next(it)

        monkeypatch.setattr("prompt_toolkit.PromptSession.prompt_async", fake_prompt)

    def test_approving_never_offers_to_save_a_skill(self, monkeypatch, tmp_path):
        from cli import skills
        monkeypatch.setattr(skills, "SKILLS_ROOT", tmp_path)
        self._prompts(monkeypatch, ["y"])  # approves immediately -- no feedback, no skill prompt

        result = asyncio.run(user_gate.review_interactive(
            "add a button", "added it", Verdict("PASS", "ok", [], None), tmp_path, vlm_model=None))
        assert result.approved is True
        assert not (tmp_path / "drafts").exists()

    def test_rejecting_then_declining_to_save_skips_the_skill_file(self, monkeypatch, tmp_path):
        from cli import skills
        monkeypatch.setattr(skills, "SKILLS_ROOT", tmp_path)
        self._prompts(monkeypatch, ["the paddle never actually bounced the ball", ""])

        result = asyncio.run(user_gate.review_interactive(
            "build breakout", "done", Verdict("CHALLENGE", "bad", [], None), tmp_path, vlm_model=None))
        assert result.approved is False
        assert "paddle" in result.feedback
        assert not (tmp_path / "drafts").exists()

    def test_rejecting_naming_a_skill_then_confirming_makes_it_live(self, monkeypatch, tmp_path):
        from cli import skills
        monkeypatch.setattr(skills, "SKILLS_ROOT", tmp_path)
        self._prompts(monkeypatch, [
            "the paddle never actually bounced the ball",
            "paddle-collision",
            "y",
        ])

        result = asyncio.run(user_gate.review_interactive(
            "build breakout", "done", Verdict("CHALLENGE", "bad", [], None), tmp_path, vlm_model=None))
        assert result.approved is False
        assert (tmp_path / "paddle-collision.md").is_file()
        assert not (tmp_path / "drafts" / "paddle-collision.md").exists()
        assert "paddle never actually bounced" in skills.read_skill("paddle-collision", root=tmp_path)

    def test_rejecting_naming_a_skill_then_declining_confirmation_discards_the_draft(self, monkeypatch, tmp_path):
        from cli import skills
        monkeypatch.setattr(skills, "SKILLS_ROOT", tmp_path)
        self._prompts(monkeypatch, [
            "the paddle never actually bounced the ball",
            "paddle-collision",
            "n",
        ])

        asyncio.run(user_gate.review_interactive(
            "build breakout", "done", Verdict("CHALLENGE", "bad", [], None), tmp_path, vlm_model=None))
        assert not (tmp_path / "paddle-collision.md").exists()
        assert not (tmp_path / "drafts" / "paddle-collision.md").exists()

    def test_eof_while_asking_for_a_skill_name_just_skips_saving(self, monkeypatch, tmp_path):
        from cli import skills
        monkeypatch.setattr(skills, "SKILLS_ROOT", tmp_path)
        answers = iter(["the paddle never actually bounced the ball"])

        async def fake_prompt(self, *a, **k):
            try:
                return next(answers)
            except StopIteration:
                raise EOFError()

        monkeypatch.setattr("prompt_toolkit.PromptSession.prompt_async", fake_prompt)

        result = asyncio.run(user_gate.review_interactive(
            "build breakout", "done", Verdict("CHALLENGE", "bad", [], None), tmp_path, vlm_model=None))
        assert result.approved is False
        assert not (tmp_path / "drafts").exists()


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
