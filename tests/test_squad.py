"""
Unit tests for cli.squad — the six-stage pipeline (Mark1-Gatherer →
FRIDAY-Spec → Mark2-Architect → BleedingEdge-Coder → Hulkbuster-Tester →
Rescue-User) that replaced the old single Jarvis/Ultron/Vision loop. Every
subagent is mocked at its module boundary (squad.scout.gather,
squad.spec.define, squad.architect.design, squad.coder.implement,
squad.tester.review, squad.user_gate.review_*) so these tests exercise
only the orchestration/escalation logic in squad.py — specifically the
single shared max_cycles budget and the one-hop-at-a-time backward
escalation (coder → architect → scout, with spec re-deriving alongside
scout, never on every architect redesign).

Run with: python -m pytest tests/test_squad.py -v
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, ".")

from cli import squad
from cli import tester as tester_mod
from cli import user_gate as user_gate_mod


def _verdict(verdict="PASS", detail="ok", *, is_runtime_error=False, test_output=None,
              foundational_violation=False, changed_files=None):
    return tester_mod.Verdict(verdict=verdict, detail=detail, changed_files=changed_files or ["a.py"],
                               test_output=test_output, is_runtime_error=is_runtime_error,
                               foundational_violation=foundational_violation)


def _config(**overrides):
    cfg = {"model": "m", "max_tokens": 100, "max_rounds": 5, "context_budget": 1000}
    # Test-only convenience: translate the old flat coder_model/
    # coder_model_context kwargs into the current role_models structure
    # (see cli.squad.ROLE_NAMES/_role_model) so every existing call site
    # below keeps working unchanged.
    coder_model = overrides.pop("coder_model", None)
    coder_model_context = overrides.pop("coder_model_context", None)
    cfg.update(overrides)
    if coder_model:
        cfg.setdefault("role_models", {})["coder"] = {"model": coder_model, "context": coder_model_context}
    return cfg


def _run(monkeypatch, *, scout_results=None, spec_results=None, architect_results=None,
          coder_results=None, tester_results=None, user_results=None, cycles_results=None,
          interactive=True, task="fix a.py", config=None, conversation=None, root=None):
    scout_calls, spec_calls, architect_calls, coder_calls, tester_calls, user_calls, cycles_calls = (
        [], [], [], [], [], [], [])
    conversation = [] if conversation is None else conversation

    async def fake_gather(task, feedback, *, model, max_tokens, root=None):
        scout_calls.append(feedback)
        return (scout_results or ["no research needed"] * 10).pop(0)

    async def fake_define(task, findings, codebase_ctx, root, *, model, max_tokens, images=None):
        spec_calls.append(findings)
        return (spec_results or ["Definition of Done"] * 10).pop(0)

    async def fake_design(task, findings, done_spec, codebase_ctx, root, *, feedback=None, model, max_tokens,
                           images=None):
        architect_calls.append(feedback)
        return (architect_results or ["plan"] * 10).pop(0)

    async def fake_implement(task, codebase_ctx, root, language, conversation, *, model, max_tokens,
                              max_rounds, context_budget, confirm_edit=None, images=None, protected_files=None):
        coder_calls.append(task)
        # Real coder.implement()/cli.agent.run() appends real tool-call
        # history into `conversation` as a side effect -- simulate that so
        # tests can check whether conversation.clear() actually ran.
        conversation.append({"role": "assistant", "content": f"attempt #{len(coder_calls)}"})
        return (coder_results or ["done"] * 10).pop(0)

    async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model, max_tokens,
                           done_spec=None, step_desc=None, is_final_step=True, images=None,
                               generated_asset_path=None, **kw):
        tester_calls.append((answer, step_desc, is_final_step))
        return (tester_results or [_verdict()] * 10).pop(0)

    async def fake_review_interactive(task, answer, verdict, root, *, vlm_model=None, done_spec=None, **kw):
        user_calls.append(answer)
        return (user_results or [user_gate_mod.UserRuling(approved=True)] * 10).pop(0)

    async def fake_review_headless(task, answer, verdict, *, model, max_tokens, done_spec=None, root=None, images=None, **kw):
        user_calls.append(answer)
        return (user_results or [user_gate_mod.UserRuling(approved=True)] * 10).pop(0)

    async def fake_ask_for_more_cycles(suggestion, default):
        cycles_calls.append((suggestion, default))
        # Default: give up immediately (0 more cycles) -- matches every
        # pre-existing test's expectation of an honest, prompt give-up
        # unless a test explicitly wants to exercise the "keep going" path
        # via cycles_results.
        return (cycles_results or [0] * 10).pop(0)

    monkeypatch.setattr(squad.scout, "gather", fake_gather)
    monkeypatch.setattr(squad.spec, "define", fake_define)
    monkeypatch.setattr(squad.architect, "design", fake_design)
    monkeypatch.setattr(squad.coder, "implement", fake_implement)
    monkeypatch.setattr(squad.tester, "review", fake_review)
    monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
    monkeypatch.setattr(squad.user_gate, "review_interactive", fake_review_interactive)
    monkeypatch.setattr(squad.user_gate, "review_headless", fake_review_headless)
    monkeypatch.setattr(squad.user_gate, "ask_for_more_cycles", fake_ask_for_more_cycles)

    answer = asyncio.run(squad.run_task(
        task, "codebase ctx", root or Path("/tmp"), "Python", conversation, None, config or _config(),
        interactive=interactive,
    ))
    return answer, dict(scout=scout_calls, spec=spec_calls, architect=architect_calls,
                         coder=coder_calls, tester=tester_calls, user=user_calls,
                         cycles=cycles_calls, conversation=conversation)


class TestHappyPath:
    def test_pass_first_try_runs_every_stage_once(self, monkeypatch):
        answer, calls = _run(monkeypatch)
        assert answer == "done"
        assert len(calls["scout"]) == 1
        assert len(calls["architect"]) == 1
        assert len(calls["coder"]) == 1
        assert len(calls["tester"]) == 1
        assert len(calls["user"]) == 1
        assert len(calls["spec"]) == 1

    def test_question_skips_the_whole_pipeline(self, monkeypatch):
        answer, calls = _run(monkeypatch, coder_results=["42"], task="what is 6*7?")
        assert answer == "42"
        assert calls["scout"] == []
        assert calls["spec"] == []
        assert calls["architect"] == []
        assert calls["tester"] == []
        assert calls["user"] == []

    def test_tester_disabled_skips_the_whole_pipeline(self, monkeypatch):
        scout_calls = []

        async def fake_gather(*a, **k):
            scout_calls.append(1)
            return "x"

        monkeypatch.setattr(squad.scout, "gather", fake_gather)

        async def fake_implement(task, codebase_ctx, root, language, conversation, **kw):
            return "done without review"

        monkeypatch.setattr(squad.coder, "implement", fake_implement)

        answer = asyncio.run(squad.run_task(
            "refactor the parser", "ctx", Path("/tmp"), "Python", [], None, _config(),
            tester_enabled=False,
        ))
        assert answer == "done without review"
        assert scout_calls == []


class TestCoderRetry:
    def test_tester_challenge_then_pass_retries_coder_not_architect(self, monkeypatch):
        answer, calls = _run(
            monkeypatch,
            coder_results=["wrong attempt", "fixed it"],
            tester_results=[_verdict("CHALLENGE", "no file changed"), _verdict("PASS", "now correct")],
        )
        assert answer == "fixed it"
        assert len(calls["coder"]) == 2
        assert len(calls["architect"]) == 1  # architect never had to redesign

    def test_runtime_error_gets_an_isolated_bugfix_retry_not_the_feedback_bundle(self, monkeypatch):
        """
        Per the user's own request: a retry after a real interpreter crash
        must be scoped to ONLY fixing that crash -- not mixed in with the
        broader _feedback_task_text bundle (which also restates other
        outstanding known_issues and invites BleedingEdge-Coder to keep
        working on unrelated plan items while the code doesn't even run).
        """
        answer, calls = _run(
            monkeypatch,
            coder_results=["crashed attempt", "fixed it"],
            tester_results=[
                _verdict("CHALLENGE", "CHALLENGE: exited with code 1 ...",
                         is_runtime_error=True, test_output="Traceback ...\n[exit 1]"),
                _verdict("PASS", "now correct"),
            ],
        )
        assert answer == "fixed it"
        retry_task = calls["coder"][1]
        assert "ISOLATED BUGFIX" in retry_task
        assert "Traceback ...\n[exit 1]" in retry_task
        assert "also still outstanding" not in retry_task.lower()

    def test_ordinary_challenge_also_gets_an_isolated_fix_not_a_known_issues_bundle(self, monkeypatch):
        """
        Per the user's explicit request: EVERY same-step retry -- not just
        a hard runtime crash -- must be maximally incremental, scoped to
        the ONE problem Hulkbuster-Tester just found. An LLM-judged
        (non-crash) CHALLENGE must get the same "fix ONLY this" framing,
        not a "also still outstanding from earlier review(s)" bundle.
        """
        answer, calls = _run(
            monkeypatch,
            coder_results=["wrong attempt", "fixed it"],
            tester_results=[_verdict("CHALLENGE", "doesn't satisfy the task"), _verdict("PASS", "now correct")],
        )
        assert answer == "fixed it"
        retry_task = calls["coder"][1]
        assert "ISOLATED BUGFIX" not in retry_task  # that framing is crash-specific
        assert "ISOLATED FIX" in retry_task
        assert "doesn't satisfy the task" in retry_task
        assert "also still outstanding" not in retry_task.lower()

    def test_multiple_challenges_never_pile_known_issues_into_the_retry_text(self, monkeypatch):
        """Each retry must stay scoped to the LATEST finding only -- earlier
        challenges must not accumulate into the task text across repeated
        same-step retries."""
        tester_sequence = [_verdict("CHALLENGE", "issue A"), _verdict("CHALLENGE", "issue B"),
                            _verdict("PASS", "now correct")]
        answer, calls = _run(
            monkeypatch,
            coder_results=["attempt 1", "attempt 2", "fixed it"],
            tester_results=tester_sequence,
        )
        assert answer == "fixed it"
        # The retry after "issue A" must mention ONLY issue A.
        assert "issue A" in calls["coder"][1]
        assert "issue B" not in calls["coder"][1]
        # The retry after "issue B" must mention ONLY issue B, not issue A again.
        assert "issue B" in calls["coder"][2]
        assert "issue A" not in calls["coder"][2]


class TestArchitectEscalation:
    def test_coder_retries_exhausted_escalates_to_architect(self, monkeypatch):
        # CODER_ATTEMPTS_PER_PLAN attempts against the first plan, always
        # CHALLENGE, then a redesign whose first coder attempt passes.
        tester_sequence = [_verdict("CHALLENGE", f"issue {i}")
                            for i in range(squad.CODER_ATTEMPTS_PER_PLAN)]
        tester_sequence.append(_verdict("PASS", "now correct"))
        answer, calls = _run(
            monkeypatch,
            coder_results=["attempt"] * (squad.CODER_ATTEMPTS_PER_PLAN + 1),
            tester_results=tester_sequence,
        )
        assert answer == "attempt"
        assert len(calls["architect"]) == 2  # one redesign happened
        assert calls["architect"][1] is not None  # the second call carried feedback

    def test_conversation_reset_on_redesign_not_on_same_plan_retry(self, monkeypatch):
        """
        Regression: diagnosed live -- a redesigned plan explicitly said
        "change disk.r to disk._r", but BleedingEdge-Coder's very next
        tool call did the OPPOSITE, reproducing an EARLIER cycle's own
        (already-disproven) fix direction instead of following the fresh
        instruction. The conversation still held that earlier cycle's
        real tool calls going the other way, and the model anchored on
        the familiar pattern over the explicit new one. A redesign must
        clear BleedingEdge-Coder's conversation (task/plan/known_issues
        are carried forward explicitly in task_text regardless) -- but a
        same-plan retry (no redesign) must NOT clear it, since there
        BleedingEdge-Coder's own recent tool calls are legitimately useful
        context for its next attempt.
        """
        tester_sequence = [_verdict("CHALLENGE", f"issue {i}")
                            for i in range(squad.CODER_ATTEMPTS_PER_PLAN)]
        tester_sequence.append(_verdict("PASS", "now correct"))
        conv: list[dict] = []
        answer, calls = _run(
            monkeypatch,
            coder_results=["attempt"] * (squad.CODER_ATTEMPTS_PER_PLAN + 1),
            tester_results=tester_sequence,
            conversation=conv,
        )
        # Only the LAST (post-redesign) attempt's entry should survive --
        # everything from the pre-redesign attempts must be gone.
        assert conv == [{"role": "assistant", "content": f"attempt #{squad.CODER_ATTEMPTS_PER_PLAN + 1}"}]

    def test_conversation_not_cleared_within_the_same_plan(self, monkeypatch):
        answer, calls = _run(
            monkeypatch,
            coder_results=["wrong attempt", "fixed it"],
            tester_results=[_verdict("CHALLENGE", "no file changed"), _verdict("PASS", "now correct")],
        )
        # Two same-plan attempts (no redesign) -- BOTH entries must still
        # be there, since nothing should have cleared the conversation.
        assert calls["conversation"] == [
            {"role": "assistant", "content": "attempt #1"},
            {"role": "assistant", "content": "attempt #2"},
        ]

    def test_confirmed_issues_survive_the_redesign(self, monkeypatch):
        """
        Regression: diagnosed live -- after escalating to Mark2-Architect,
        the fresh plan-based task text used to carry only the original
        request + new plan, silently dropping the SPECIFIC bugs
        Hulkbuster-Tester had already confirmed (e.g. a named
        AttributeError). The post-redesign coder call must still mention
        every earlier confirmed issue, not just the latest one.
        """
        tester_sequence = [_verdict("CHALLENGE", f"issue {i}")
                            for i in range(squad.CODER_ATTEMPTS_PER_PLAN)]
        tester_sequence.append(_verdict("PASS", "now correct"))
        answer, calls = _run(
            monkeypatch,
            coder_results=["attempt"] * (squad.CODER_ATTEMPTS_PER_PLAN + 1),
            tester_results=tester_sequence,
        )
        post_redesign_task = calls["coder"][squad.CODER_ATTEMPTS_PER_PLAN]
        for i in range(squad.CODER_ATTEMPTS_PER_PLAN):
            assert f"issue {i}" in post_redesign_task, (
                f"issue {i} missing from the post-redesign coder task:\n{post_redesign_task}")


class TestStepByStepPlan:
    """
    Mark2-Architect splits a plan into small "STEP n:" steps so
    BleedingEdge-Coder (a small local model) is only ever given ONE step
    at a time -- see architect.parse_steps and cli.squad.run_task.
    """

    def test_coder_and_tester_driven_one_step_at_a_time(self, monkeypatch):
        plan = "STEP 1: add the field.\nSTEP 2: add the test."
        answer, calls = _run(
            monkeypatch,
            architect_results=[plan],
            coder_results=["step1 done", "step2 done"],
            tester_results=[_verdict("PASS", "step 1 ok"), _verdict("PASS", "step 2 ok")],
        )
        assert answer == "step2 done"
        assert len(calls["coder"]) == 2
        assert "add the field." in calls["coder"][0]
        assert "add the test." in calls["coder"][1]
        # Each step's coder task names which step it is, out of how many.
        assert "step 1 of 2" in calls["coder"][0]
        assert "step 2 of 2" in calls["coder"][1]
        # Rescue-User only gets consulted once, after the FINAL step passes.
        assert len(calls["user"]) == 1
        # Tester reviews each step individually and only requires the full
        # Definition of Done on the final one.
        assert calls["tester"][0][1] == "add the field."
        assert calls["tester"][0][2] is False
        assert calls["tester"][1][1] == "add the test."
        assert calls["tester"][1][2] is True

    def test_step_challenge_retries_only_that_step_not_the_whole_plan(self, monkeypatch):
        plan = "STEP 1: add the field.\nSTEP 2: add the test."
        answer, calls = _run(
            monkeypatch,
            architect_results=[plan],
            coder_results=["step1 wrong", "step1 fixed", "step2 done"],
            tester_results=[
                _verdict("CHALLENGE", "field missing"),
                _verdict("PASS", "step 1 ok"),
                _verdict("PASS", "step 2 ok"),
            ],
        )
        assert answer == "step2 done"
        assert len(calls["architect"]) == 1  # never had to redesign the whole plan
        assert len(calls["coder"]) == 3

    def test_long_plan_auto_extends_a_too_small_max_cycles(self, monkeypatch):
        # Regression this directly fixes: diagnosed live -- a 9-step plan
        # against the flat DEFAULT_MAX_CYCLES ran out of budget partway
        # through, through no fault of the later steps, which never even
        # got attempted. A genuinely multi-step plan must not be starved
        # by an explicitly-small max_cycles either -- the budget should
        # grow to cover at least one attempt per step.
        plan = "\n".join(f"STEP {i}: do part {i}." for i in range(1, 7))  # 6 steps
        answer, calls = _run(
            monkeypatch,
            architect_results=[plan],
            coder_results=[f"step{i} done" for i in range(1, 7)],
            tester_results=[_verdict("PASS", f"step {i} ok") for i in range(1, 7)],
            config=_config(max_cycles=3),  # too small for 6 steps on its own
        )
        assert answer == "step6 done"
        assert len(calls["coder"]) == 6

    def test_short_plan_does_not_extend_an_explicit_max_cycles(self, monkeypatch):
        # The flip side of the above: a single-step (fallback) plan must
        # keep honoring an explicitly small max_cycles exactly as before --
        # the auto-extension is scoped to genuinely multi-step plans only.
        tester_sequence = [_verdict("CHALLENGE", "nope")] * 2
        answer, calls = _run(
            monkeypatch,
            coder_results=["attempt"] * 2,
            tester_results=tester_sequence,
            user_results=[user_gate_mod.UserRuling(approved=False, feedback="")],
            config=_config(max_cycles=2),
        )
        assert "Not actually completed" in answer
        assert len(calls["coder"]) == 2

    def test_redesign_restarts_from_the_first_step_of_the_new_plan(self, monkeypatch):
        old_plan = "STEP 1: wrong approach."
        new_plan = "STEP 1: right approach part A.\nSTEP 2: right approach part B."
        tester_sequence = [_verdict("CHALLENGE", f"issue {i}")
                            for i in range(squad.CODER_ATTEMPTS_PER_PLAN)]
        tester_sequence += [_verdict("PASS", "part A ok"), _verdict("PASS", "part B ok")]
        answer, calls = _run(
            monkeypatch,
            architect_results=[old_plan, new_plan],
            coder_results=["attempt"] * squad.CODER_ATTEMPTS_PER_PLAN + ["part A done", "part B done"],
            tester_results=tester_sequence,
        )
        assert answer == "part B done"
        assert len(calls["architect"]) == 2  # exactly one redesign
        assert "part A" in calls["coder"][-2]
        assert "part B" in calls["coder"][-1]


class TestScoutEscalation:
    def test_architect_redesigns_exhausted_escalates_to_scout(self, monkeypatch):
        # (ARCHITECT_REDESIGNS_PER_FINDINGS + 1) plans, each given
        # CODER_ATTEMPTS_PER_PLAN failing attempts, before Mark1-Gatherer
        # is asked to re-gather and the NEXT plan's first attempt passes.
        total_coder_attempts = (squad.ARCHITECT_REDESIGNS_PER_FINDINGS + 1) * squad.CODER_ATTEMPTS_PER_PLAN
        tester_sequence = [_verdict("CHALLENGE", "still wrong")] * total_coder_attempts
        tester_sequence.append(_verdict("PASS", "finally correct"))
        answer, calls = _run(
            monkeypatch,
            coder_results=["attempt"] * (total_coder_attempts + 1),
            tester_results=tester_sequence,
            config=_config(max_cycles=total_coder_attempts + 1),
        )
        assert answer == "attempt"
        assert len(calls["scout"]) == 2  # one re-gather happened
        assert calls["scout"][1] is not None  # fed the stuck reason as feedback
        # FRIDAY-Spec re-derives the Definition of Done alongside Mark1-
        # Gatherer's re-gather (fresh findings may change what "done" means)
        # -- but NOT on either of the architect redesigns in between.
        assert len(calls["spec"]) == 2

    def test_gives_up_honestly_when_fully_exhausted(self, monkeypatch):
        # Rescue-User also rejects the final "one last look" (see
        # TestFinalUserLook) WITHOUT feedback -- a plain "no" the squad has
        # nothing new to act on, not a bug in the give-up path itself. (A
        # rejection WITH feedback instead earns a bonus extension -- see
        # TestFinalUserLook.test_rejected_final_look_with_feedback_gets_one_bonus_extension.)
        tester_sequence = [_verdict("CHALLENGE", "nope")] * squad.DEFAULT_MAX_CYCLES
        answer, calls = _run(
            monkeypatch,
            coder_results=["last real attempt"] * squad.DEFAULT_MAX_CYCLES,
            tester_results=tester_sequence,
            user_results=[user_gate_mod.UserRuling(approved=False, feedback="")],
        )
        assert "Not actually completed" in answer
        assert "last real attempt" in answer

    def test_max_cycles_is_configurable(self, monkeypatch):
        # With max_cycles=2, the squad must give up after 2 cycles even
        # though the default budget (10) would have kept going.
        tester_sequence = [_verdict("CHALLENGE", "nope")] * 2
        answer, calls = _run(
            monkeypatch,
            coder_results=["attempt"] * 2,
            tester_results=tester_sequence,
            user_results=[user_gate_mod.UserRuling(approved=False, feedback="")],
            config=_config(max_cycles=2),
        )
        assert "Not actually completed" in answer
        assert len(calls["coder"]) == 2

    def test_give_up_path_stops_any_window_rescue_user_had_launched(self, monkeypatch):
        """Regression this directly fixes: diagnosed live -- a task stuck
        failing review for the full cycle budget calls review_interactive
        (and therefore cli.user_gate._launch_for_viewing, opening a real
        game window) once per cycle with no cleanup, leaving every earlier
        cycle's window running as an orphan that eventually gets swept up
        by an abrupt session-ending signal (see cli.user_gate._stop_
        launched_viewer's own docstring for the macOS "MallocStackLogging"
        notice this was observed to produce). The give-up path must stop
        the final one before returning."""
        stop_calls = []
        monkeypatch.setattr(squad.user_gate, "_stop_launched_viewer", lambda: stop_calls.append(True))

        _run(
            monkeypatch,
            coder_results=["attempt"] * 2,
            tester_results=[_verdict("CHALLENGE", "nope")] * 2,
            user_results=[user_gate_mod.UserRuling(approved=False, feedback="")],
            config=_config(max_cycles=2),
        )
        assert stop_calls == [True]


class TestFinalUserLook:
    """
    Regression: diagnosed live -- Rescue-User only ever got a turn when
    Hulkbuster-Tester actually PASSed. On a run where Tester never once
    agrees, the human never got a chance to look at the actual result
    themselves (including Rescue-User launching the app for them, see
    cli.user_gate._launch_for_viewing) before the squad silently reported
    failure. The squad now gives Rescue-User one final look before giving
    up, when interactive and the last verdict was a CHALLENGE.
    """

    def test_human_can_override_a_challenge_on_the_final_look(self, monkeypatch):
        tester_sequence = [_verdict("CHALLENGE", "nope")] * squad.DEFAULT_MAX_CYCLES
        answer, calls = _run(
            monkeypatch,
            coder_results=["good enough"] * squad.DEFAULT_MAX_CYCLES,
            tester_results=tester_sequence,
            user_results=[user_gate_mod.UserRuling(approved=True)],
        )
        assert answer == "good enough"
        assert len(calls["user"]) == 1  # exactly the one final look, nothing earlier

    def test_rejected_final_look_without_feedback_gives_up_immediately(self, monkeypatch):
        tester_sequence = [_verdict("CHALLENGE", "nope")] * squad.DEFAULT_MAX_CYCLES
        answer, calls = _run(
            monkeypatch,
            coder_results=["attempt"] * squad.DEFAULT_MAX_CYCLES,
            tester_results=tester_sequence,
            user_results=[user_gate_mod.UserRuling(approved=False, feedback="")],
        )
        assert "Not actually completed" in answer
        assert len(calls["user"]) == 1  # nothing to act on -- no bonus extension

    def test_rejected_final_look_with_feedback_and_chosen_cycles_redesigns(self, monkeypatch):
        """
        Regression: diagnosed live -- the human's final-look feedback
        ("check, take a screenshot and judge yourself") was being folded
        into the give-up MESSAGE but never actually acted on -- the squad
        just stopped instead of trying again with genuinely new
        information (e.g. a visual judgment call no automated check could
        make) a human just supplied. Per the user's later, explicit
        request, the squad now honestly admits the result isn't good
        enough and asks how many MORE cycles to try (see
        user_gate.ask_for_more_cycles) -- choosing to continue carries
        that feedback forward as a real Mark2-Architect redesign input.
        """
        tester_sequence = [_verdict("CHALLENGE", "nope")] * squad.DEFAULT_MAX_CYCLES
        tester_sequence.append(_verdict("PASS", "fixed after the human's screenshot feedback"))
        answer, calls = _run(
            monkeypatch,
            coder_results=["attempt"] * squad.DEFAULT_MAX_CYCLES + ["fixed per feedback"],
            tester_results=tester_sequence,
            user_results=[
                user_gate_mod.UserRuling(approved=False, feedback="the disk looks wrong, see screenshot"),
                user_gate_mod.UserRuling(approved=True),
            ],
            cycles_results=[3],
        )
        assert answer == "fixed per feedback"
        assert len(calls["coder"]) == squad.DEFAULT_MAX_CYCLES + 1
        # The chosen extra cycle(s)' redesign must have actually carried
        # the human's feedback forward, not discarded it.
        assert any(fb and "see screenshot" in fb for fb in calls["architect"] if fb)
        assert len(calls["cycles"]) == 1

    def test_declining_more_cycles_gives_up_for_real(self, monkeypatch):
        """Choosing 0 more cycles (the default in _run's mock) gives up
        honestly -- no silent/implicit extension happens on its own."""
        tester_sequence = [_verdict("CHALLENGE", "nope")] * squad.DEFAULT_MAX_CYCLES
        answer, calls = _run(
            monkeypatch,
            coder_results=["attempt"] * squad.DEFAULT_MAX_CYCLES,
            tester_results=tester_sequence,
            user_results=[user_gate_mod.UserRuling(approved=False, feedback="still wrong, try again")],
            cycles_results=[0],
        )
        assert "Not actually completed" in answer
        assert len(calls["user"]) == 1
        assert len(calls["cycles"]) == 1

    def test_can_be_asked_more_than_once_per_run(self, monkeypatch):
        """Unlike the old fixed one-time bonus, choosing to continue may
        happen repeatedly across the same run -- each time the (now
        larger) budget runs out again, the human is asked again."""
        total = squad.DEFAULT_MAX_CYCLES + 2 + 2  # two separate +2 extensions granted below
        tester_sequence = [_verdict("CHALLENGE", "nope")] * total
        answer, calls = _run(
            monkeypatch,
            coder_results=["attempt"] * total,
            tester_results=tester_sequence,
            user_results=[user_gate_mod.UserRuling(approved=False, feedback="still wrong, try again")] * 3,
            cycles_results=[2, 2, 0],
        )
        assert "Not actually completed" in answer
        assert len(calls["user"]) == 3  # asked again each time the budget ran out
        assert len(calls["cycles"]) == 3
        assert len(calls["coder"]) == total

    def test_skipped_when_headless(self, monkeypatch):
        tester_sequence = [_verdict("CHALLENGE", "nope")] * squad.DEFAULT_MAX_CYCLES
        headless_calls = []

        async def fake_headless(task, answer, verdict, *, model, max_tokens, done_spec=None, root=None, images=None, **kw):
            headless_calls.append(1)
            return user_gate_mod.UserRuling(approved=False, feedback="still broken")

        monkeypatch.setattr(squad.user_gate, "review_headless", fake_headless)
        answer, calls = _run(
            monkeypatch,
            coder_results=["attempt"] * squad.DEFAULT_MAX_CYCLES,
            tester_results=tester_sequence,
            interactive=False,
        )
        assert "Not actually completed" in answer
        assert calls["user"] == []  # review_interactive never called when headless
        # Tester never once PASSed in this scenario, so review_headless
        # (only invoked on a PASS) never fires either -- and headless mode
        # gets no bonus "final look" call, by design.
        assert headless_calls == []


class TestInteractivePlayWiring:
    """
    cli.squad._role_interactive_play and the resulting play_report --
    confirms the WHOLE round trip: the "user" role's interactive_play/
    model/base_url config actually reaches tester.review()'s new kwargs,
    and the play_report that comes back on the Verdict actually reaches
    Rescue-User's own review afterward (reusing the SAME cycle's
    evidence, not re-playing a second time).
    """

    def _config_with_interactive_play(self, **overrides):
        cfg = _config(**overrides)
        cfg.setdefault("role_models", {})
        cfg["role_models"]["user"] = {
            "model": "ui-tars", "base_url": "http://127.0.0.1:8092", "interactive_play": True,
        }
        return cfg

    async def _fake_ensure_role(self, cfg, role):
        pass  # "user" is configured with base_url/start_command here -- never actually spawn anything in a test

    def test_tester_review_receives_the_interactive_play_config(self, monkeypatch):
        config = self._config_with_interactive_play()
        seen = {}

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model, max_tokens,
                               done_spec=None, step_desc=None, is_final_step=True, images=None,
                               generated_asset_path=None, **kw):
            seen.update(kw)
            return _verdict("PASS", "ok")

        async def fake_review_headless(task, answer, verdict, *, model, max_tokens, done_spec=None,
                                        root=None, images=None, **kw):
            return user_gate_mod.UserRuling(approved=True)

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async_str("findings"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async_str("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", lambda *a, **k: _async_str("Apply the fix."))
        monkeypatch.setattr(squad.coder, "implement", lambda *a, **k: _async_str("done"))
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad.user_gate, "review_headless", fake_review_headless)
        monkeypatch.setattr(squad, "_ensure_role", self._fake_ensure_role)

        asyncio.run(squad.run_task(
            "fix a.py", "ctx", Path("/tmp"), "Python", [], None, config, interactive=False,
        ))

        assert seen["interactive_play"] is True
        assert seen["user_play_model"] == "ui-tars"
        assert seen["user_play_base_url"] == "http://127.0.0.1:8092"

    def test_play_report_from_tester_reaches_the_users_own_review(self, monkeypatch):
        """The round trip's other half: a play_report set on the Verdict
        tester.review() returns must reach review_headless/
        review_interactive afterward -- the SAME cycle's already-gathered
        evidence, not a fresh replay."""
        config = self._config_with_interactive_play()
        seen = {}

        async def fake_review_headless(task, answer, verdict, *, model, max_tokens, done_spec=None,
                                        root=None, images=None, play_report=None, **kw):
            seen["play_report"] = play_report
            return user_gate_mod.UserRuling(approved=True)

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async_str("findings"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async_str("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", lambda *a, **k: _async_str("Apply the fix."))
        monkeypatch.setattr(squad.coder, "implement", lambda *a, **k: _async_str("done"))
        monkeypatch.setattr(squad.tester, "review",
                             lambda *a, **k: _async(tester_mod.Verdict(
                                 verdict="PASS", detail="ok", changed_files=["a.py"], test_output=None,
                                 play_report="Step 1: pressed up arrow -- paddle moved up.")))
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad.user_gate, "review_headless", fake_review_headless)
        monkeypatch.setattr(squad, "_ensure_role", self._fake_ensure_role)

        asyncio.run(squad.run_task(
            "fix a.py", "ctx", Path("/tmp"), "Python", [], None, config, interactive=False,
        ))

        assert seen["play_report"] == "Step 1: pressed up arrow -- paddle moved up."

    def test_interactive_play_off_by_default_reaches_tester_as_false(self, monkeypatch):
        """Every existing project (no "interactive_play" in its config at
        all) must keep getting False -- no behavior change."""
        config = _config()  # no role_models["user"] override at all
        seen = {}

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model, max_tokens,
                               done_spec=None, step_desc=None, is_final_step=True, images=None,
                               generated_asset_path=None, **kw):
            seen.update(kw)
            return _verdict("PASS", "ok")

        async def fake_review_headless(task, answer, verdict, *, model, max_tokens, done_spec=None,
                                        root=None, images=None, **kw):
            return user_gate_mod.UserRuling(approved=True)

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async_str("findings"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async_str("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", lambda *a, **k: _async_str("Apply the fix."))
        monkeypatch.setattr(squad.coder, "implement", lambda *a, **k: _async_str("done"))
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad.user_gate, "review_headless", fake_review_headless)
        monkeypatch.setattr(squad, "_ensure_role", self._fake_ensure_role)

        asyncio.run(squad.run_task(
            "fix a.py", "ctx", Path("/tmp"), "Python", [], None, config, interactive=False,
        ))

        assert seen["interactive_play"] is False

    def test_play_verification_failures_streak_increments_across_cycles_and_resets_on_pass(self, monkeypatch):
        """cli.squad owns the streak counter tester.review() compares
        against MAX_PLAY_VERIFICATION_RETRIES -- confirms it actually
        increments cycle-over-cycle (so review() eventually stands down
        its hard gate rather than looping forever on a broken play
        server) and is reset back to 0 once a step genuinely advances."""
        config = self._config_with_interactive_play()
        seen_streaks = []

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model, max_tokens,
                               done_spec=None, step_desc=None, is_final_step=True, images=None,
                               generated_asset_path=None, **kw):
            seen_streaks.append(kw["play_verification_failures"])
            if len(seen_streaks) <= 2:
                return tester_mod.Verdict(verdict="CHALLENGE", detail="play failed", changed_files=["a.py"],
                                           test_output=None, play_required=True, play_verification_failed=True)
            return tester_mod.Verdict(verdict="PASS", detail="ok", changed_files=["a.py"], test_output=None)

        async def fake_review_headless(task, answer, verdict, *, model, max_tokens, done_spec=None,
                                        root=None, images=None, **kw):
            return user_gate_mod.UserRuling(approved=True)

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async_str("findings"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async_str("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", lambda *a, **k: _async_str("Apply the fix."))
        monkeypatch.setattr(squad.coder, "implement", lambda *a, **k: _async_str("attempt"))
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad.user_gate, "review_headless", fake_review_headless)
        monkeypatch.setattr(squad, "_ensure_role", self._fake_ensure_role)

        asyncio.run(squad.run_task(
            "fix a.py", "ctx", Path("/tmp"), "Python", [], None, config, interactive=False,
        ))

        # Cycle 1 sees the streak at 0 (nothing failed yet), cycle 2 sees it
        # at 1 (one prior failure), cycle 3 sees it at 2 (two prior failures).
        assert seen_streaks == [0, 1, 2]


class TestMoreCyclesSuggestion:
    """
    _more_cycles_suggestion's two distinct cases: unfinished plan steps
    (more cycles plausibly help) vs. the same check failing repeatedly on
    the last/only step (more cycles alone may not fix it) -- see
    TestFinalUserLook for the end-to-end behavior this feeds into.
    """

    def test_unfinished_steps_suggest_roughly_one_cycle_per_step(self):
        verdict = _verdict("CHALLENGE", "still wrong")
        suggestion, n = squad._more_cycles_suggestion(verdict, steps=["s1", "s2", "s3", "s4"], step_index=1)
        assert "3 of 4" in suggestion
        assert n == 3

    def test_suggestion_is_capped_for_a_very_long_plan(self):
        verdict = _verdict("CHALLENGE", "still wrong")
        steps = [f"s{i}" for i in range(20)]
        suggestion, n = squad._more_cycles_suggestion(verdict, steps=steps, step_index=0)
        assert n == squad._MAX_SUGGESTED_EXTRA_CYCLES

    def test_recurring_failure_on_the_last_step_does_not_oversell_more_cycles(self):
        verdict = _verdict("CHALLENGE", "disk is not asymmetric")
        suggestion, n = squad._more_cycles_suggestion(verdict, steps=["only step"], step_index=0)
        assert "may not fix" in suggestion
        assert "disk is not asymmetric" in suggestion
        assert n == 5


class TestUserGate:
    def test_user_rejects_then_approves_after_fix(self, monkeypatch):
        answer, calls = _run(
            monkeypatch,
            coder_results=["first cut", "adjusted per feedback"],
            tester_results=[_verdict("PASS", "ok"), _verdict("PASS", "still ok")],
            user_results=[user_gate_mod.UserRuling(approved=False, feedback="wrong tone"),
                          user_gate_mod.UserRuling(approved=True)],
        )
        assert answer == "adjusted per feedback"
        assert len(calls["user"]) == 2

    def test_headless_uses_ai_persona_not_interactive_prompt(self, monkeypatch):
        interactive_called = []
        headless_called = []

        async def fake_interactive(task, answer, verdict, root, *, vlm_model=None, done_spec=None, **kw):
            interactive_called.append(1)
            return user_gate_mod.UserRuling(approved=True)

        async def fake_headless(task, answer, verdict, *, model, max_tokens, done_spec=None, root=None, images=None, **kw):
            headless_called.append(1)
            return user_gate_mod.UserRuling(approved=True)

        monkeypatch.setattr(squad.user_gate, "review_interactive", fake_interactive)
        monkeypatch.setattr(squad.user_gate, "review_headless", fake_headless)
        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async("findings"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", lambda *a, **k: _async("plan"))
        monkeypatch.setattr(squad.coder, "implement", lambda *a, **k: _async("done"))
        monkeypatch.setattr(squad.tester, "review", lambda *a, **k: _async(_verdict()))
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})

        asyncio.run(squad.run_task(
            "fix a.py", "ctx", Path("/tmp"), "Python", [], None, _config(), interactive=False,
        ))
        assert headless_called == [1]
        assert interactive_called == []


async def _async(value):
    return value


class TestStepsCap:
    def test_default_cap_when_no_separate_coder_model(self):
        from cli import architect
        assert squad._steps_cap(_config()) == architect._MAX_STEPS

    def test_default_cap_when_coder_model_equals_model(self):
        from cli import architect
        assert squad._steps_cap(_config(coder_model="m")) == architect._MAX_STEPS

    def test_doubled_cap_when_a_separate_coder_model_is_configured(self):
        from cli import architect
        assert squad._steps_cap(_config(coder_model="coder-m")) == architect._MAX_STEPS * 2


class TestCoderContextBudget:
    """
    cli.squad._coder_context_budget -- diagnosed live: the squad's
    context_budget (config["context_budget"], from --context) was
    completely independent of whatever ctx window an externally-managed
    coder server was actually started with (-c/--ctx-size in its own
    start_command). A conversation allowed to keep growing toward the
    squad's own (often much larger) budget eventually exceeded what the
    server could literally accept, and every further request was flatly
    rejected with a 500 "exceeds the available context size" error --
    which jarvis correctly reports as unrecoverable for an externally-
    managed server, but the squad then just retried the IDENTICAL
    oversized conversation every subsequent cycle, burning the whole
    max_cycles budget with zero progress (observed live: 15 of 20 cycles
    spent stuck re-failing the exact same step this exact way).
    """

    def _config_with_start_command(self, ctx_flag_value: str | None, context_budget: int = 1_000_000):
        cfg = {"model": "m", "max_tokens": 100, "max_rounds": 5, "context_budget": context_budget}
        start_command = ["llama-server", "-m", "model.gguf"]
        if ctx_flag_value is not None:
            start_command += ["-c", ctx_flag_value]
        cfg["role_models"] = {"coder": {
            "model": "coder-external",
            "base_url": "http://127.0.0.1:8089/v1/chat/completions",
            "start_command": start_command,
        }}
        return cfg

    def test_no_start_command_keeps_the_default_budget(self):
        config = _config(context_budget=262144)
        assert squad._coder_context_budget(config) == 262144

    def test_start_command_with_no_ctx_flag_keeps_the_default_budget(self):
        config = self._config_with_start_command(ctx_flag_value=None, context_budget=262144)
        assert squad._coder_context_budget(config) == 262144

    def test_caps_to_the_external_servers_own_ctx_window_minus_margin(self):
        # -c 16384 tokens, minus the safety margin, in CHARS (×4) -- must
        # be LESS than the squad's own much larger default budget.
        config = self._config_with_start_command(ctx_flag_value="16384", context_budget=262144)
        expected = (16384 - squad._EXTERNAL_CTX_SAFETY_MARGIN_TOKENS) * 4
        assert squad._coder_context_budget(config) == expected
        assert squad._coder_context_budget(config) < config["context_budget"]

    def test_never_exceeds_the_squads_own_default_even_if_server_ctx_is_larger(self):
        # A generously large external ctx window (bigger than the
        # squad's own default) must not INCREASE the budget beyond what
        # --context itself asked for.
        config = self._config_with_start_command(ctx_flag_value="999999", context_budget=10000)
        assert squad._coder_context_budget(config) == 10000

    def test_run_task_actually_passes_the_capped_budget_to_the_coder(self, monkeypatch):
        """End-to-end: the capped value (not config["context_budget"]
        verbatim) must be what coder.implement() actually receives."""
        config = self._config_with_start_command(ctx_flag_value="16384", context_budget=262144)
        expected = (16384 - squad._EXTERNAL_CTX_SAFETY_MARGIN_TOKENS) * 4

        context_budgets_seen = []

        async def fake_implement(task, codebase_ctx, root, language, conversation, *, model,
                                  max_tokens, max_rounds, context_budget, confirm_edit=None, images=None, protected_files=None):
            context_budgets_seen.append(context_budget)
            return "done"

        async def fake_ensure_role(cfg, role):
            return None

        monkeypatch.setattr(squad.coder, "implement", fake_implement)
        monkeypatch.setattr(squad, "_ensure_role", fake_ensure_role)
        monkeypatch.setattr(squad.coding_agent, "_looks_like_question", lambda task: True)

        asyncio.run(squad.run_task(
            "what is 2+2?", "ctx", Path("/tmp"), "Python", [], None, config,
        ))

        assert context_budgets_seen == [expected]
        assert context_budgets_seen[0] < config["context_budget"]


class TestRoleModelResolution:
    """
    cli.squad._role_model/_has_role_overrides -- the user's explicit
    request that the model-to-agent association be a general
    configuration of jarvis (any of the six squad roles, not just
    BleedingEdge-Coder, can be given its own model).
    """

    def test_role_with_no_override_falls_back_to_the_default_model(self):
        config = _config()
        assert squad._role_model(config, "gatherer") == ("m", None)
        assert squad._role_model(config, "tester") == ("m", None)

    def test_role_with_an_override_resolves_to_its_own_model_and_context(self):
        config = _config(role_models={"tester": {"model": "tester-model", "context": 32000}})
        assert squad._role_model(config, "tester") == ("tester-model", 32000)
        # An unrelated role is untouched by another role's override.
        assert squad._role_model(config, "gatherer") == ("m", None)

    def test_override_with_no_context_resolves_to_none(self):
        config = _config(role_models={"architect": {"model": "arch-model", "context": None}})
        assert squad._role_model(config, "architect") == ("arch-model", None)

    def test_has_role_overrides_false_when_role_models_absent_or_empty(self):
        assert squad._has_role_overrides(_config()) is False
        assert squad._has_role_overrides(_config(role_models={})) is False

    def test_has_role_overrides_false_when_every_entry_matches_the_default(self):
        """An entry explicitly naming the SAME model as the default is not
        a real override -- no swap should ever be attempted for it."""
        assert squad._has_role_overrides(_config(role_models={"gatherer": {"model": "m"}})) is False

    def test_has_role_overrides_true_when_any_role_differs(self):
        assert squad._has_role_overrides(_config(role_models={"spec": {"model": "spec-model"}})) is True

    def test_ensure_role_is_a_complete_noop_with_no_overrides(self, monkeypatch):
        calls = []

        async def fake_ensure(*a, **k):
            calls.append((a, k))

        monkeypatch.setattr(squad.coding_agent, "ensure_role_model", fake_ensure)
        asyncio.run(squad._ensure_role(_config(), "gatherer"))
        assert calls == []

    def test_multiple_non_coder_roles_can_each_have_their_own_model(self, monkeypatch):
        """Regression this guards: an earlier version of this mechanism
        only ever supported swapping BleedingEdge-Coder to a separate
        model -- the user explicitly asked for this to generalize to any
        role (e.g. Mark1-Gatherer and Hulkbuster-Tester each on their own
        model, with Mark2-Architect and the rest staying on the default)."""
        calls = []

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model,
                               max_tokens, done_spec=None, step_desc=None, is_final_step=True,
                               images=None, generated_asset_path=None, **kw):
            calls.append(("tester.review", model))
            return _verdict()

        async def fake_gather(task, feedback, *, model, max_tokens, root=None):
            calls.append(("scout.gather", model))
            return "findings"

        monkeypatch.setattr(squad.coding_agent, "ensure_role_model",
                             lambda *a, **k: _async(None))
        monkeypatch.setattr(squad.scout, "gather", fake_gather)
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", lambda *a, **k: _async("plan"))
        monkeypatch.setattr(squad.coder, "implement", lambda *a, **k: _async("done"))
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad.user_gate, "review_headless",
                             lambda *a, **k: _async(user_gate_mod.UserRuling(approved=True)))

        config = _config(role_models={
            "gatherer": {"model": "gatherer-model"},
            "tester": {"model": "tester-model"},
        })
        asyncio.run(squad.run_task(
            "fix a.py", "ctx", Path("/tmp"), "Python", [], None, config, interactive=False,
        ))
        assert ("scout.gather", "gatherer-model") in calls
        assert ("tester.review", "tester-model") in calls


class TestDecisionRole:
    """
    cli.squad._decision_role -- the optional, fast secondary classifier
    role (cli.decision, e.g. Intern-Decision-4B, per the user's own
    suggestion) consulted by cli.tester.review/cli.user_gate.
    review_headless. Unlike every other role, there is deliberately no
    default-model fallback: it must be explicitly configured with BOTH a
    "model" and a "base_url", or it's treated as entirely absent.
    """

    def test_absent_when_role_models_has_no_decision_entry(self):
        assert squad._decision_role(_config()) is None

    def test_absent_when_model_given_without_base_url(self):
        config = _config(role_models={"decision": {"model": "intern-decision-4b"}})
        assert squad._decision_role(config) is None

    def test_absent_when_base_url_given_without_model(self):
        config = _config(role_models={"decision": {"base_url": "http://127.0.0.1:8099"}})
        assert squad._decision_role(config) is None

    def test_resolves_to_model_and_base_url_when_both_given(self):
        config = _config(role_models={
            "decision": {"model": "intern-decision-4b", "base_url": "http://127.0.0.1:8099"}})
        assert squad._decision_role(config) == ("intern-decision-4b", "http://127.0.0.1:8099")

    def test_decision_is_a_recognized_role_name(self):
        assert "decision" in squad.ROLE_NAMES

    def test_never_goes_through_ensure_role_swap_machinery(self, monkeypatch):
        """Unlike every other configured role, "decision" must never
        trigger the shared one-model-resident-at-a-time swap dance -- its
        whole point is to run resident ALONGSIDE the squad's primary
        model. _ensure_role must never even be called for it."""
        config = _config(role_models={
            "decision": {"model": "intern-decision-4b", "base_url": "http://127.0.0.1:8099"}})

        async def fail_if_called(cfg, role):
            if role == "decision":
                raise AssertionError("_ensure_role must never be called for the decision role")
            return "m"

        monkeypatch.setattr(squad, "_ensure_role", fail_if_called)
        # Calling the resolver alone (what every real call site does) must
        # not reach _ensure_role at all.
        assert squad._decision_role(config) == ("intern-decision-4b", "http://127.0.0.1:8099")

    def test_threaded_into_tester_review_and_review_headless(self, monkeypatch):
        """End-to-end: a configured "decision" role's (model, base_url)
        must actually reach both cli.tester.review and cli.user_gate.
        review_headless's own decision_model/decision_base_url params,
        not just resolve correctly in isolation."""
        captured = {}

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model,
                               max_tokens, done_spec=None, step_desc=None, is_final_step=True,
                               images=None, generated_asset_path=None,
                               decision_model=None, decision_base_url=None, **kw):
            captured["tester"] = (decision_model, decision_base_url)
            return _verdict()

        async def fake_review_headless(task, answer, verdict, *, model, max_tokens, done_spec=None,
                                        root=None, images=None, decision_model=None,
                                        decision_base_url=None, **kw):
            captured["user"] = (decision_model, decision_base_url)
            return user_gate_mod.UserRuling(approved=True)

        monkeypatch.setattr(squad.coding_agent, "ensure_role_model", lambda *a, **k: _async(None))
        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async("findings"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", lambda *a, **k: _async("plan"))
        monkeypatch.setattr(squad.coder, "implement", lambda *a, **k: _async("done"))
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad.user_gate, "review_headless", fake_review_headless)

        config = _config(role_models={
            "decision": {"model": "intern-decision-4b", "base_url": "http://127.0.0.1:8099"}})
        asyncio.run(squad.run_task(
            "fix a.py", "ctx", Path("/tmp"), "Python", [], None, config, interactive=False,
        ))
        assert captured["tester"] == ("intern-decision-4b", "http://127.0.0.1:8099")
        assert captured["user"] == ("intern-decision-4b", "http://127.0.0.1:8099")

    def test_none_passed_through_when_not_configured(self, monkeypatch):
        captured = {}

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model,
                               max_tokens, done_spec=None, step_desc=None, is_final_step=True,
                               images=None, generated_asset_path=None,
                               decision_model=None, decision_base_url=None, **kw):
            captured["tester"] = (decision_model, decision_base_url)
            return _verdict()

        async def fake_review_headless(task, answer, verdict, *, model, max_tokens, done_spec=None,
                                        root=None, images=None, decision_model=None,
                                        decision_base_url=None, **kw):
            captured["user"] = (decision_model, decision_base_url)
            return user_gate_mod.UserRuling(approved=True)

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async("findings"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", lambda *a, **k: _async("plan"))
        monkeypatch.setattr(squad.coder, "implement", lambda *a, **k: _async("done"))
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad.user_gate, "review_headless", fake_review_headless)

        asyncio.run(squad.run_task(
            "fix a.py", "ctx", Path("/tmp"), "Python", [], None, _config(), interactive=False,
        ))
        assert captured["tester"] == (None, None)
        assert captured["user"] == (None, None)


class TestRoleBaseUrlOverride:
    """
    cli.squad._role_base_url/_role_start_command/_ensure_role's handling
    of a role with its own externally-managed inference server (e.g.
    BleedingEdge-Coder on a raw llama-server instance, for -cmoe/--lazy-
    mode flags lms load doesn't expose). Without "start_command", that
    server is assumed already running (jarvis just points _stream_llm at
    it). WITH "start_command", jarvis fully owns its lifecycle -- started
    via agent.ensure_external_server (which unloads any LM-Studio model
    FIRST) and stopped via agent.stop_external_server before any OTHER
    role's model loads -- enforcing the user's explicit, standing
    requirement that jarvis never has two models resident at once.
    Regression this whole class guards: an earlier design left a "base_url"
    server resident for the WHOLE session regardless of what else was
    loaded, which on a 24GB machine caused severe page-cache thrashing
    (diagnosed live: a 2048-token prompt took 2.5+ hours at 0.23 tokens/
    sec, running alongside LM Studio's own resident model for other roles).
    """

    def test_role_base_url_resolves_from_role_models(self):
        config = _config(role_models={"coder": {"model": "c", "context": None,
                                                  "base_url": "http://127.0.0.1:8089/v1/chat/completions"}})
        assert squad._role_base_url(config, "coder") == "http://127.0.0.1:8089/v1/chat/completions"
        assert squad._role_base_url(config, "tester") is None

    def test_role_start_command_resolves_from_role_models(self):
        config = _config(role_models={"coder": {"model": "c", "context": None,
                                                  "base_url": "http://127.0.0.1:8089/v1/chat/completions",
                                                  "start_command": ["llama-server", "-m", "model.gguf"]}})
        assert squad._role_start_command(config, "coder") == ["llama-server", "-m", "model.gguf"]

    def test_role_download_url_resolves_from_role_models(self):
        config = _config(role_models={"artist": {"model": "a",
                                                   "download_url": "https://example.com/flux.gguf"}})
        assert squad._role_download_url(config, "artist") == "https://example.com/flux.gguf"
        assert squad._role_download_url(config, "coder") is None

    def test_role_health_check_url_resolves_from_role_models(self):
        config = _config(role_models={"artist": {"model": "a",
                                                   "health_check_url": "http://127.0.0.1:8090/sdcpp/v1/capabilities"}})
        assert squad._role_health_check_url(config, "artist") == "http://127.0.0.1:8090/sdcpp/v1/capabilities"
        assert squad._role_health_check_url(config, "coder") is None
        assert squad._role_start_command(config, "tester") is None

    def test_role_with_base_url_but_no_start_command_skips_ensure_role_model(self, monkeypatch):
        """The "assumed already running, managed by you" case -- no
        lifecycle calls on either side."""
        ensure_calls = []
        ensure_ext_calls = []
        endpoint_calls = []
        monkeypatch.setattr(squad.coding_agent, "ensure_role_model",
                             lambda *a, **k: ensure_calls.append((a, k)) or _async(None))
        monkeypatch.setattr(squad.coding_agent, "ensure_external_server",
                             lambda *a, **k: ensure_ext_calls.append((a, k)) or _async(True))
        monkeypatch.setattr(squad.coding_agent, "set_endpoint_override",
                             lambda url: endpoint_calls.append(url))

        config = _config(role_models={"coder": {"model": "c", "context": None,
                                                  "base_url": "http://127.0.0.1:8089/v1/chat/completions"}})
        asyncio.run(squad._ensure_role(config, "coder"))

        assert ensure_calls == []
        assert ensure_ext_calls == []
        assert endpoint_calls == ["http://127.0.0.1:8089/v1/chat/completions"]

    def test_role_with_start_command_starts_the_external_server(self, monkeypatch):
        """With "start_command" given, jarvis DOES manage this role's
        server lifecycle -- ensure_external_server must be called with
        exactly the configured base_url/start_command."""
        ensure_ext_calls = []
        monkeypatch.setattr(squad.coding_agent, "ensure_role_model", lambda *a, **k: _async(None))
        monkeypatch.setattr(squad.coding_agent, "ensure_external_server",
                             lambda url, cmd, **kw: ensure_ext_calls.append((url, cmd, kw)) or _async(True))
        monkeypatch.setattr(squad.coding_agent, "set_endpoint_override", lambda url: None)

        config = _config(role_models={"coder": {
            "model": "c", "context": None,
            "base_url": "http://127.0.0.1:8089/v1/chat/completions",
            "start_command": ["llama-server", "-m", "model.gguf", "-cmoe"],
        }})
        asyncio.run(squad._ensure_role(config, "coder"))

        assert ensure_ext_calls == [("http://127.0.0.1:8089/v1/chat/completions",
                                      ["llama-server", "-m", "model.gguf", "-cmoe"],
                                      {"download_url": None, "health_check_url": None})]

    def test_role_without_base_url_restores_default_endpoint_and_stops_external_server(self, monkeypatch):
        """A DIFFERENT role than the one with base_url must clear the
        override AND (adaptively, see agent.maybe_stop_external_server)
        consider stopping any running external server before its own
        turn -- so neither a stale endpoint nor a resident external
        server's memory leaks into a request meant for LM Studio."""
        endpoint_calls = []
        stop_calls = []
        monkeypatch.setattr(squad.coding_agent, "ensure_role_model", lambda *a, **k: _async(None))
        monkeypatch.setattr(squad.coding_agent, "set_endpoint_override",
                             lambda url: endpoint_calls.append(url))
        monkeypatch.setattr(squad.coding_agent, "maybe_stop_external_server",
                             lambda: stop_calls.append(True) or _async(None))

        config = _config(role_models={
            "coder": {"model": "c", "context": None,
                      "base_url": "http://127.0.0.1:8089/v1/chat/completions",
                      "start_command": ["llama-server"]},
            "tester": {"model": "tester-model", "context": None, "base_url": None},
        })
        asyncio.run(squad._ensure_role(config, "tester"))

        assert endpoint_calls == [None]
        assert stop_calls == [True]


class TestMixedModelSwap:
    """
    cli.squad._ensure_role -- the user's explicit requirement that a
    configured per-role model (e.g. --coder-model) swaps LM Studio back
    and forth with --model, and that ONLY ONE of the two is ever resident
    at a time (see cli.agent.ensure_role_model). Patches
    squad.coding_agent.ensure_role_model directly (rather than mocking
    `lms`) so these tests check the ORCHESTRATION -- which model, with
    which context override, before which role's call -- not LM Studio
    itself.
    """

    def test_no_coder_model_configured_never_touches_ensure_role_model(self, monkeypatch):
        """The common, single-shared-model case must cost nothing extra --
        no swap call at all, for any role, when coder_model is unset."""
        calls = []

        async def fake_ensure(*a, **k):
            calls.append((a, k))
            return True

        monkeypatch.setattr(squad.coding_agent, "ensure_role_model", fake_ensure)
        _run(monkeypatch, config=_config())
        assert calls == []

    def test_coder_model_equal_to_model_also_never_swaps(self, monkeypatch):
        calls = []

        async def fake_ensure(*a, **k):
            calls.append((a, k))
            return True

        monkeypatch.setattr(squad.coding_agent, "ensure_role_model", fake_ensure)
        _run(monkeypatch, config=_config(coder_model="m"))  # same string as config["model"]
        assert calls == []

    def test_separate_coder_model_swaps_around_the_coder_call_only(self, monkeypatch):
        calls = []

        async def fake_ensure(model, context_tokens=None):
            calls.append((model, context_tokens))
            return True

        monkeypatch.setattr(squad.coding_agent, "ensure_role_model", fake_ensure)
        _run(monkeypatch, config=_config(coder_model="coder-m", coder_model_context=16384))

        # Every call is either the design model (context=None, i.e. its own
        # default/unconstrained window) or the coder model pinned to 16384 --
        # never the other way around, and never both loaded unaccounted for.
        assert ("coder-m", 16384) in calls
        assert ("m", None) in calls
        for model, ctx in calls:
            if model == "coder-m":
                assert ctx == 16384
            else:
                assert model == "m" and ctx is None

    def test_coder_implement_actually_receives_the_coder_model_string(self, monkeypatch):
        """Not just the swap call -- coder.implement's own `model=` kwarg
        must be the coder model, not the design model, once configured."""
        seen_models = []

        async def fake_implement(task, codebase_ctx, root, language, conversation, *, model,
                                   max_tokens, max_rounds, context_budget, confirm_edit=None, images=None, protected_files=None):
            seen_models.append(model)
            return "done"

        monkeypatch.setattr(squad.coding_agent, "ensure_role_model", lambda *a, **k: _async(True))
        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async("findings"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", lambda *a, **k: _async("plan"))
        monkeypatch.setattr(squad.coder, "implement", fake_implement)
        monkeypatch.setattr(squad.tester, "review", lambda *a, **k: _async(_verdict()))
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad.user_gate, "review_headless",
                             lambda *a, **k: _async(user_gate_mod.UserRuling(approved=True)))

        asyncio.run(squad.run_task(
            "fix a.py", "ctx", Path("/tmp"), "Python", [], None,
            _config(coder_model="coder-m", coder_model_context=16384), interactive=False,
        ))
        assert seen_models == ["coder-m"]

    def test_separate_coder_model_gets_focused_task_text_without_the_full_plan(self, monkeypatch):
        """
        Regression this directly fixes: diagnosed live -- even as "context
        only", a 16-step plan's full text was real tokens a weak, separate
        --coder-model had to read on EVERY turn before even starting its
        one small step. Once a separate coder_model is configured, the
        full plan dump must be dropped from the coder's task text
        entirely -- only the task + the one step's instruction remain.
        """
        plan = "STEP 1: add the field.\nSTEP 2: add the test."
        monkeypatch.setattr(squad.coding_agent, "ensure_role_model", lambda *a, **k: _async(True))
        _, calls = _run(
            monkeypatch,
            architect_results=[plan],
            coder_results=["step1 done", "step2 done"],
            tester_results=[_verdict("PASS", "step 1 ok"), _verdict("PASS", "step 2 ok")],
            config=_config(coder_model="coder-m", coder_model_context=20000),
        )
        assert len(calls["coder"]) == 2
        for task_text in calls["coder"]:
            assert "add the field." in task_text or "add the test." in task_text
            assert f"{squad.architect.CODENAME}'s full plan" not in task_text

    def test_shared_model_coder_still_gets_the_full_plan_for_context(self, monkeypatch):
        """The common, single-shared-model case must be UNCHANGED -- the
        full plan stays in the coder's task text as context."""
        plan = "STEP 1: add the field.\nSTEP 2: add the test."
        _, calls = _run(
            monkeypatch,
            architect_results=[plan],
            coder_results=["step1 done", "step2 done"],
            tester_results=[_verdict("PASS", "step 1 ok"), _verdict("PASS", "step 2 ok")],
        )
        for task_text in calls["coder"]:
            assert f"{squad.architect.CODENAME}'s full plan" in task_text

    def test_separate_coder_model_clears_conversation_between_steps(self, monkeypatch):
        """
        Regression this directly fixes: diagnosed live -- a separate,
        weaker --coder-model's PRIOR step's entire tool-call history
        (every read, every BLOCKED guard it tripped) stayed in
        `conversation` and was resent on every LATER step too, pushing
        per-turn prompt size up before the step even started. Each step
        is independent by construction, so conversation must reset
        between steps for a separate coder model (never for the shared-
        model case, where cross-step memory is still wanted).
        """
        plan = "STEP 1: add the field.\nSTEP 2: add the test."
        conversation_lengths_at_call = []

        async def fake_implement(task, codebase_ctx, root, language, conversation, *, model,
                                   max_tokens, max_rounds, context_budget, confirm_edit=None, images=None, protected_files=None):
            conversation_lengths_at_call.append(len(conversation))
            conversation.append({"role": "assistant", "content": "attempt"})
            return (["step1 done", "step2 done"]).pop(0) if len(conversation_lengths_at_call) == 1 \
                else "step2 done"

        monkeypatch.setattr(squad.coding_agent, "ensure_role_model", lambda *a, **k: _async(True))
        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async("findings"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", lambda *a, **k: _async(plan))
        monkeypatch.setattr(squad.coder, "implement", fake_implement)
        monkeypatch.setattr(squad.tester, "review",
                             lambda *a, **k: _async(_verdict("PASS", "ok")))
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad.user_gate, "review_headless",
                             lambda *a, **k: _async(user_gate_mod.UserRuling(approved=True)))

        asyncio.run(squad.run_task(
            "fix a.py", "ctx", Path("/tmp"), "Python", [], None,
            _config(coder_model="coder-m", coder_model_context=20000), interactive=False,
        ))
        # Step 1 starts with an empty conversation; step 2 must ALSO start
        # empty (reset), not carrying step 1's appended history forward.
        assert conversation_lengths_at_call == [0, 0]

    def test_images_reach_spec_and_architect_not_just_the_coder(self, monkeypatch):
        """Regression this guards: images attached to the task used to only
        ever reach BleedingEdge-Coder -- FRIDAY-Spec/Mark2-Architect (the
        roles that actually decide what 'done' looks like) never saw them,
        even though they're exactly the roles a vision-capable design model
        should ground against the reference images."""
        seen = {}

        async def fake_define(task, findings, codebase_ctx, root, *, model, max_tokens, images=None):
            seen["spec"] = images
            return "Definition of Done"

        async def fake_design(task, findings, done_spec, codebase_ctx, root, *, feedback=None, model,
                               max_tokens, images=None):
            seen["architect"] = images
            return "plan"

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async("findings"))
        monkeypatch.setattr(squad.spec, "define", fake_define)
        monkeypatch.setattr(squad.architect, "design", fake_design)
        monkeypatch.setattr(squad.coder, "implement", lambda *a, **k: _async("done"))
        monkeypatch.setattr(squad.tester, "review", lambda *a, **k: _async(_verdict()))
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad.user_gate, "review_headless",
                             lambda *a, **k: _async(user_gate_mod.UserRuling(approved=True)))

        images = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}]
        asyncio.run(squad.run_task(
            "fix a.py", "ctx", Path("/tmp"), "Python", [], None, _config(),
            images=images, interactive=False,
        ))
        assert seen["spec"] == images
        assert seen["architect"] == images

    def test_images_also_reach_hulkbuster_tester_for_visual_comparison(self, monkeypatch):
        """Regression this guards: Hulkbuster-Tester could already capture a
        LIVE screenshot of the running program, but with no reference image
        to compare it against -- per the user's explicit request, the squad
        must judge against the real target image directly before reporting
        done, not leave that to the user to check by hand. tester.review
        must receive the same reference images."""
        seen = {}

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model,
                               max_tokens, done_spec=None, step_desc=None, is_final_step=True,
                               images=None, generated_asset_path=None, **kw):
            seen["tester"] = images
            return _verdict()

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async("findings"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", lambda *a, **k: _async("plan"))
        monkeypatch.setattr(squad.coder, "implement", lambda *a, **k: _async("done"))
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad.user_gate, "review_headless",
                             lambda *a, **k: _async(user_gate_mod.UserRuling(approved=True)))

        images = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}]
        asyncio.run(squad.run_task(
            "fix a.py", "ctx", Path("/tmp"), "Python", [], None, _config(),
            images=images, interactive=False,
        ))
        assert seen["tester"] == images


class TestCoderTaskTextBounded:
    """
    _coder_task_text's full `task` dump must be bounded once a task has
    been split into multiple steps -- see its own docstring for the
    regression (a multi-FIX-block task reproduced in FULL on every single
    round of every single step gave a 9B coder model both far more
    context to burn and a standing temptation to work ahead on a LATER
    fix's own complete code sitting right there in "context only" text).
    """

    def test_single_step_keeps_the_full_task_verbatim(self):
        task = "A" * 1000
        text = squad._coder_task_text(task, "plan", "do the one thing", 0, 1, [])
        assert task in text

    def test_multi_step_truncates_the_task_to_a_short_pointer(self):
        task = "FIX 1: " + ("A" * 1000) + "\nFIX 2: " + ("B" * 1000)
        text = squad._coder_task_text(task, "plan", "do step 2's thing", 1, 2, [])
        assert task not in text
        assert "split into 2 steps" in text
        assert "do step 2's thing" in text
        # The truncated pointer carries only a short prefix of the real
        # task, not the full ~2000 chars of both fixes' complete code.
        assert len(text) < 700

    def test_multi_step_focused_mode_also_truncates_the_task(self):
        """`focused=True` already dropped the plan dump for a separate,
        weaker coder model -- it must drop the oversized task dump too."""
        task = "FIX 1: " + ("A" * 1000) + "\nFIX 2: " + ("B" * 1000)
        text = squad._coder_task_text(task, "plan", "do step 2's thing", 1, 2, [], focused=True)
        assert task not in text
        assert "plan" not in text  # focused mode still drops the plan itself


class TestCoderTaskTextKnownIssuesAllowsRewrite:
    """
    Diagnosed live on a black-hole gravitational-lensing task: the coder's
    first attempt built an unrelated N-body orbiting-particle simulation
    instead of the architect-specified procedurally-rendered disk. Every
    later redesign/retry's known_issues block told it to "fix" the
    confirmed problem but never said the prior code could be removed, so
    it just patched cosmetic details onto the same wrong particle code for
    16 cycles without ever tearing it out. Confirms the explicit
    permission to remove/replace, not just add to, prior code when a
    known issue describes the wrong structure/approach.
    """

    def test_known_issues_block_permits_removing_prior_code(self):
        text = squad._coder_task_text(
            "task", "plan", "do the one thing", 0, 1,
            ["renders particle trails instead of the required disk shape"],
        )
        assert "REMOVE or REPLACE the prior" in text
        assert "renders particle trails instead of the required disk shape" in text

    def test_no_known_issues_omits_the_rewrite_permission(self):
        text = squad._coder_task_text("task", "plan", "do the one thing", 0, 1, [])
        assert "REMOVE or REPLACE" not in text


class TestFoundationalViolationRestart:
    """
    Per the user's explicit request: a soft "you may remove code" permission
    (see TestCoderTaskTextKnownIssuesAllowsRewrite above) wasn't enough --
    when Hulkbuster-Tester/Rescue-User explicitly determines the coder
    ignored a FOUNDATIONAL instruction from the plan (a different approach/
    structure entirely, not a missing/wrong detail -- tester.Verdict.
    foundational_violation / user_gate.UserRuling.foundational_violation),
    the files it touched must be ACTUALLY DELETED from disk, and the next
    coder prompt must be a fresh start that explicitly names what NOT to
    do, not the normal single-issue isolated-fix retry.
    """

    def test_delete_files_for_restart_removes_real_files(self, tmp_path):
        (tmp_path / "a.py").write_text("wrong approach")
        (tmp_path / "b.py").write_text("also wrong")
        deleted = squad._delete_files_for_restart(tmp_path, ["a.py", "b.py", "missing.py", "c.py (deleted)"])
        assert sorted(deleted) == ["a.py", "b.py"]
        assert not (tmp_path / "a.py").exists()
        assert not (tmp_path / "b.py").exists()

    def test_restart_task_text_names_what_not_to_do_and_the_deletion(self):
        text = squad._foundational_restart_task_text(
            "build a black hole sim", "plan text", "render the disk", 0, 1,
            "built an unrelated particle simulation instead of a disk", ["blackhole.py"],
        )
        assert "FRESH START" in text
        assert "WHAT NOT TO DO" in text
        assert "built an unrelated particle simulation instead of a disk" in text
        assert "blackhole.py" in text
        assert "DELETED" in text
        assert "ISOLATED FIX" not in text

    def test_tester_foundational_violation_deletes_files_and_forces_fresh_start(self, monkeypatch, tmp_path):
        (tmp_path / "a.py").write_text("wrong approach")
        violation = _verdict(
            "CHALLENGE", "FOUNDATIONAL VIOLATION: built the wrong thing entirely",
            foundational_violation=True,
        )
        answer, calls = _run(
            monkeypatch, root=tmp_path,
            coder_results=["wrong attempt", "fixed attempt"],
            tester_results=[violation, _verdict("PASS", "now correct")],
        )
        assert answer == "fixed attempt"
        assert not (tmp_path / "a.py").exists()
        assert len(calls["coder"]) == 2
        assert "FRESH START" in calls["coder"][1]
        assert "WHAT NOT TO DO" in calls["coder"][1]
        assert "built the wrong thing entirely" in calls["coder"][1]
        assert "ISOLATED FIX" not in calls["coder"][1]

    def test_user_rejection_foundational_violation_deletes_files_and_forces_fresh_start(self, monkeypatch, tmp_path):
        (tmp_path / "a.py").write_text("wrong approach")
        rejection = user_gate_mod.UserRuling(
            approved=False, feedback="FOUNDATIONAL VIOLATION: wrong structure entirely",
            foundational_violation=True,
        )
        answer, calls = _run(
            monkeypatch, root=tmp_path,
            coder_results=["wrong attempt", "fixed attempt"],
            tester_results=[_verdict("PASS", "ok")] * 10,
            user_results=[rejection, user_gate_mod.UserRuling(approved=True)],
        )
        assert answer == "fixed attempt"
        assert not (tmp_path / "a.py").exists()
        assert len(calls["coder"]) == 2
        assert "FRESH START" in calls["coder"][1]
        assert "WHAT NOT TO DO" in calls["coder"][1]
        assert "wrong structure entirely" in calls["coder"][1]

    def test_tester_foundational_violation_on_the_last_cycle_does_not_delete_files(self, monkeypatch, tmp_path):
        """
        Regression, diagnosed live on a harder 3-file synthetic
        challenge: a foundational-violation ruling that lands on the
        LAST allowed cycle used to delete the touched files anyway, then
        immediately ran out of cycle budget with nothing left to rebuild
        them -- turning a possibly-already-correct file into permanent
        data loss. On the last cycle this must fall through to the
        ordinary feedback path (which only ever edits, never deletes)
        instead of escalating to a delete-and-restart with no next turn
        to actually use it.
        """
        (tmp_path / "a.py").write_text("maybe actually fine")
        violation = _verdict(
            "CHALLENGE", "FOUNDATIONAL VIOLATION: built the wrong thing entirely",
            foundational_violation=True,
        )
        answer, calls = _run(
            monkeypatch, root=tmp_path, config=_config(max_cycles=1),
            coder_results=["attempt"],
            tester_results=[violation],
            cycles_results=[0],
            interactive=False,  # skip the unrelated "one last look" path (gated on interactive)
        )
        assert (tmp_path / "a.py").exists()
        assert len(calls["coder"]) == 1
        assert "Not actually completed" in answer

    def test_user_rejection_foundational_violation_on_the_last_cycle_does_not_delete_files(
            self, monkeypatch, tmp_path):
        (tmp_path / "a.py").write_text("maybe actually fine")
        rejection = user_gate_mod.UserRuling(
            approved=False, feedback="FOUNDATIONAL VIOLATION: wrong structure entirely",
            foundational_violation=True,
        )
        answer, calls = _run(
            monkeypatch, root=tmp_path, config=_config(max_cycles=1),
            coder_results=["attempt"],
            tester_results=[_verdict("PASS", "ok")],
            user_results=[rejection],
            cycles_results=[0],
            interactive=False,
        )
        assert (tmp_path / "a.py").exists()
        assert len(calls["coder"]) == 1
        assert "Not actually completed" in answer

    def test_ordinary_challenge_is_unaffected(self, monkeypatch, tmp_path):
        """A normal (non-foundational) CHALLENGE must still get the ordinary
        isolated-fix retry, not a restart -- no file gets deleted."""
        (tmp_path / "a.py").write_text("mostly right")
        answer, calls = _run(
            monkeypatch, root=tmp_path,
            coder_results=["attempt", "fixed"],
            tester_results=[_verdict("CHALLENGE", "one small bug"), _verdict("PASS", "ok")],
        )
        assert answer == "fixed"
        assert (tmp_path / "a.py").exists()
        assert "ISOLATED FIX" in calls["coder"][1]
        assert "FRESH START" not in calls["coder"][1]


class TestTaskLevelStepFallback:
    """
    run_task must fall back to splitting the raw TASK text's own STEP/FIX/
    PART markers when Mark2-Architect's plan collapses to a single step
    despite the task itself clearly being multi-part -- see the comment
    at the `architect._STEP_RE.finditer(task)` check in run_task.
    """

    def test_falls_back_to_task_markers_when_plan_has_none(self, monkeypatch):
        seen_steps = []

        async def fake_implement(task, *a, **k):
            seen_steps.append(task)
            return "done"

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async("findings"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async("Definition of Done"))
        # The architect's own plan text has NO STEP/FIX/PART markers at all
        # (e.g. "apply the fixes exactly as given") -- parse_steps(plan)
        # would otherwise yield exactly one giant step.
        monkeypatch.setattr(squad.architect, "design",
                             lambda *a, **k: _async("Apply the fixes exactly as given in the task."))
        monkeypatch.setattr(squad.coder, "implement", fake_implement)
        monkeypatch.setattr(squad.tester, "review", lambda *a, **k: _async(_verdict()))
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad.user_gate, "review_headless",
                             lambda *a, **k: _async(user_gate_mod.UserRuling(approved=True)))

        task = "FIX 1: Replace the color gradient.\nFIX 2: Replace the photon ring.\n"
        asyncio.run(squad.run_task(
            task, "ctx", Path("/tmp"), "Python", [], None, _config(), interactive=False,
        ))
        # Two separate coder.implement calls, one per FIX -- not one call
        # carrying the whole bundled task as a single step.
        assert len(seen_steps) == 2
        assert "Replace the color gradient." in seen_steps[0]
        assert "Replace the photon ring." in seen_steps[1]


class TestAssetGenerationStepRouting:
    """
    A plan step marked [GENERATE-IMAGE: ...] (see
    architect.parse_asset_marker) routes to Mark42-Artist instead of
    BleedingEdge-Coder -- this role is never part of the fixed pipeline,
    only invoked when a step actually calls for it.
    """

    def _config_with_art_roles(self, **overrides):
        cfg = _config(**overrides)
        cfg.setdefault("role_models", {})
        cfg["role_models"]["artist"] = {"model": "flux", "base_url": "http://127.0.0.1:8090"}
        return cfg

    def test_generate_image_step_routes_to_artist_not_coder(self, monkeypatch):
        plan = "STEP 1: [GENERATE-IMAGE: pixel-art knight sprite]\nSTEP 2: load assets/knight.png in main.py"
        config = self._config_with_art_roles()

        artist_calls = []
        coder_calls = []

        async def fake_design(task, findings, done_spec, codebase_ctx, root, *, feedback=None, model, max_tokens, images=None):
            return plan

        async def fake_artist_generate(brief, root, *, base_url, **kw):
            artist_calls.append((brief, base_url))
            return "assets/pixel-art-knight-sprite.png"

        async def fake_implement(task, codebase_ctx, root, language, conversation, *, model, max_tokens,
                                  max_rounds, context_budget, confirm_edit=None, images=None, protected_files=None):
            coder_calls.append(task)
            conversation.append({"role": "assistant", "content": "done"})
            return "done"

        ensure_role_calls = []
        async def fake_ensure_role(cfg, role):
            ensure_role_calls.append(role)

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model, max_tokens,
                               done_spec=None, step_desc=None, is_final_step=True, images=None,
                               generated_asset_path=None, **kw):
            return _verdict("PASS", "ok")

        async def fake_review_interactive(task, answer, verdict, root, *, vlm_model=None, done_spec=None, **kw):
            return user_gate_mod.UserRuling(approved=True)

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async_str("no research needed"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async_str("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", fake_design)
        monkeypatch.setattr(squad.artist, "generate", fake_artist_generate)
        monkeypatch.setattr(squad.coder, "implement", fake_implement)
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad, "_ensure_role", fake_ensure_role)
        monkeypatch.setattr(squad.user_gate, "review_interactive", fake_review_interactive)

        answer = asyncio.run(squad.run_task(
            "make a sprite for the knight and use it", "ctx", Path("/tmp"), "Python", [], None, config,
        ))

        assert answer == "done"
        assert len(artist_calls) == 1
        assert artist_calls[0] == ("pixel-art knight sprite", "http://127.0.0.1:8090")
        assert len(coder_calls) == 1
        assert "load assets/knight.png in main.py" in coder_calls[0]
        assert "artist" in ensure_role_calls
        assert "coder" in ensure_role_calls

    def test_generation_params_and_native_alpha_reach_artist_generate(self, monkeypatch):
        """A role's --model-config "generation_params"/"native_alpha"
        fields (see cli.squad._role_generation_params/_role_native_alpha)
        must actually reach cli.artist.generate -- e.g. a Turbo model's
        fixed sigma schedule and CFG value, or a model that genuinely
        supports real alpha output instead of the chroma-key workaround."""
        plan = "STEP 1: [GENERATE-IMAGE: pixel-art knight sprite]"
        config = self._config_with_art_roles()
        config["role_models"]["artist"]["generation_params"] = {
            "custom_sigmas": [1.0, 0.5, 0.0], "guidance": {"txt_cfg": 1.0},
        }
        config["role_models"]["artist"]["native_alpha"] = True

        seen = {}

        async def fake_design(task, findings, done_spec, codebase_ctx, root, *, feedback=None, model, max_tokens, images=None):
            return plan

        async def fake_artist_generate(brief, root, *, base_url, **kw):
            seen.update(kw)
            return "assets/pixel-art-knight-sprite.png"

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model, max_tokens,
                               done_spec=None, step_desc=None, is_final_step=True, images=None,
                               generated_asset_path=None, **kw):
            return _verdict("PASS", "ok")

        async def fake_review_interactive(task, answer, verdict, root, *, vlm_model=None, done_spec=None, **kw):
            return user_gate_mod.UserRuling(approved=True)

        async def fake_ensure_role(cfg, role):
            pass

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async_str("no research needed"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async_str("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", fake_design)
        monkeypatch.setattr(squad.artist, "generate", fake_artist_generate)
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad, "_ensure_role", fake_ensure_role)
        monkeypatch.setattr(squad.user_gate, "review_interactive", fake_review_interactive)

        asyncio.run(squad.run_task(
            "make a sprite for the knight", "ctx", Path("/tmp"), "Python", [], None, config,
        ))

        assert seen["generation_params"] == {
            "custom_sigmas": [1.0, 0.5, 0.0], "guidance": {"txt_cfg": 1.0},
        }
        assert seen["native_alpha"] is True

    def test_generated_asset_path_reaches_tester_review_but_not_the_coder_step(self, monkeypatch):
        """Regression this directly fixes: diagnosed live -- Hulkbuster-
        Tester passed a genuinely blurry, incoherent generated sprite
        purely because a plausibly-named file existed on disk, since
        tester.review() never actually saw the image. The asset step's
        own produced file must reach review() as generated_asset_path;
        a normal coder step (no asset produced) must pass None."""
        plan = "STEP 1: [GENERATE-IMAGE: pixel-art knight sprite]\nSTEP 2: load assets/knight.png in main.py"
        config = self._config_with_art_roles()
        review_calls = []

        async def fake_design(task, findings, done_spec, codebase_ctx, root, *, feedback=None, model, max_tokens, images=None):
            return plan

        async def fake_artist_generate(brief, root, *, base_url, **kw):
            return "assets/pixel-art-knight-sprite.png"

        async def fake_implement(task, codebase_ctx, root, language, conversation, *, model, max_tokens,
                                  max_rounds, context_budget, confirm_edit=None, images=None, protected_files=None):
            conversation.append({"role": "assistant", "content": "done"})
            return "done"

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model, max_tokens,
                               done_spec=None, step_desc=None, is_final_step=True, images=None,
                               generated_asset_path=None, **kw):
            review_calls.append(generated_asset_path)
            return _verdict("PASS", "ok")

        async def fake_review_interactive(task, answer, verdict, root, *, vlm_model=None, done_spec=None, **kw):
            return user_gate_mod.UserRuling(approved=True)

        async def fake_ensure_role(cfg, role):
            pass

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async_str("no research needed"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async_str("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", fake_design)
        monkeypatch.setattr(squad.artist, "generate", fake_artist_generate)
        monkeypatch.setattr(squad.coder, "implement", fake_implement)
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad, "_ensure_role", fake_ensure_role)
        monkeypatch.setattr(squad.user_gate, "review_interactive", fake_review_interactive)

        root = Path("/tmp")
        asyncio.run(squad.run_task(
            "make a sprite for the knight and use it", "ctx", root, "Python", [], None, config,
        ))

        assert len(review_calls) == 2
        assert review_calls[0] == root / "assets/pixel-art-knight-sprite.png"
        assert review_calls[1] is None  # the second (coder) step produced no asset

    def test_produced_asset_path_is_folded_into_known_issues_for_the_next_step(self, monkeypatch):
        plan = "STEP 1: [GENERATE-IMAGE: knight sprite]\nSTEP 2: load the sprite in main.py"
        config = self._config_with_art_roles()

        coder_task_texts = []

        async def fake_design(task, findings, done_spec, codebase_ctx, root, *, feedback=None, model, max_tokens, images=None):
            return plan

        async def fake_artist_generate(brief, root, *, base_url, **kw):
            return "assets/knight-sprite.png"

        async def fake_implement(task, codebase_ctx, root, language, conversation, *, model, max_tokens,
                                  max_rounds, context_budget, confirm_edit=None, images=None, protected_files=None):
            coder_task_texts.append(task)
            conversation.append({"role": "assistant", "content": "done"})
            return "done"

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model, max_tokens,
                               done_spec=None, step_desc=None, is_final_step=True, images=None,
                               generated_asset_path=None, **kw):
            return _verdict("PASS", "ok")

        async def fake_review_interactive(task, answer, verdict, root, *, vlm_model=None, done_spec=None, **kw):
            return user_gate_mod.UserRuling(approved=True)

        async def fake_ensure_role(cfg, role):
            pass

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async_str("no research needed"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async_str("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", fake_design)
        monkeypatch.setattr(squad.artist, "generate", fake_artist_generate)
        monkeypatch.setattr(squad.coder, "implement", fake_implement)
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad, "_ensure_role", fake_ensure_role)
        monkeypatch.setattr(squad.user_gate, "review_interactive", fake_review_interactive)

        asyncio.run(squad.run_task(
            "make a sprite and use it", "ctx", Path("/tmp"), "Python", [], None, config,
        ))

        assert len(coder_task_texts) == 1
        assert "assets/knight-sprite.png" in coder_task_texts[0]

    def test_challenged_asset_retry_gets_the_rejection_reason_folded_into_its_brief(self, monkeypatch):
        """Regression this directly fixes: diagnosed live -- a ball-sprite
        brief CHALLENGEd for "missing the required white outer ring" was
        resubmitted to Mark42-Artist completely unchanged on retry (a
        blind reroll with no course-correction), unlike BleedingEdge-
        Coder's retries, which always get the tester's concrete feedback
        folded into the next attempt. The SECOND call to artist.generate
        must receive a brief that mentions the specific rejection reason;
        the FIRST call must not (nothing to react to yet)."""
        plan = "STEP 1: [GENERATE-IMAGE: ball sprite with reflection]"
        config = self._config_with_art_roles()

        artist_briefs = []
        review_calls = {"n": 0}

        async def fake_design(task, findings, done_spec, codebase_ctx, root, *, feedback=None, model, max_tokens, images=None):
            return plan

        async def fake_artist_generate(brief, root, *, base_url, **kw):
            artist_briefs.append(brief)
            return "assets/ball-sprite-with-reflection.png"

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model, max_tokens,
                               done_spec=None, step_desc=None, is_final_step=True, images=None,
                               generated_asset_path=None, **kw):
            review_calls["n"] += 1
            if review_calls["n"] == 1:
                return _verdict("CHALLENGE", "missing the required white outer ring")
            return _verdict("PASS", "ok")

        async def fake_review_interactive(task, answer, verdict, root, *, vlm_model=None, done_spec=None, **kw):
            return user_gate_mod.UserRuling(approved=True)

        async def fake_ensure_role(cfg, role):
            pass

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async_str("no research needed"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async_str("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", fake_design)
        monkeypatch.setattr(squad.artist, "generate", fake_artist_generate)
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad, "_ensure_role", fake_ensure_role)
        monkeypatch.setattr(squad.user_gate, "review_interactive", fake_review_interactive)

        asyncio.run(squad.run_task(
            "make a ball sprite", "ctx", Path("/tmp"), "Python", [], None, config,
        ))

        assert len(artist_briefs) == 2
        assert "white outer ring" not in artist_briefs[0]
        assert "white outer ring" in artist_briefs[1]
        assert "ball sprite with reflection" in artist_briefs[1]  # original brief preserved, not replaced

    def test_missing_artist_config_degrades_honestly(self, monkeypatch):
        """No "artist" entry in --model-config at all -- must not crash
        with a None base_url, must report a clear, actionable message."""
        plan = "STEP 1: [GENERATE-IMAGE: knight sprite]"
        config = _config()  # no role_models at all

        async def fake_design(task, findings, done_spec, codebase_ctx, root, *, feedback=None, model, max_tokens, images=None):
            return plan

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model, max_tokens,
                               done_spec=None, step_desc=None, is_final_step=True, images=None,
                               generated_asset_path=None, **kw):
            return _verdict("CHALLENGE", "no asset produced")

        async def fake_review_interactive(task, answer, verdict, root, *, vlm_model=None, done_spec=None, **kw):
            return user_gate_mod.UserRuling(approved=False, feedback="")

        async def fake_ask_for_more_cycles(suggestion, default):
            return 0

        async def fake_ensure_role(cfg, role):
            pass

        def fail_if_artist_called(*a, **kw):
            raise AssertionError("artist.generate must never be called with no base_url configured")

        monkeypatch.setattr(squad.scout, "gather", lambda *a, **k: _async_str("no research needed"))
        monkeypatch.setattr(squad.spec, "define", lambda *a, **k: _async_str("Definition of Done"))
        monkeypatch.setattr(squad.architect, "design", fake_design)
        monkeypatch.setattr(squad.artist, "generate", fail_if_artist_called)
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.tester, "snapshot", lambda root: {})
        monkeypatch.setattr(squad, "_ensure_role", fake_ensure_role)
        monkeypatch.setattr(squad.user_gate, "review_interactive", fake_review_interactive)
        monkeypatch.setattr(squad.user_gate, "ask_for_more_cycles", fake_ask_for_more_cycles)

        answer = asyncio.run(squad.run_task(
            "make a sprite", "ctx", Path("/tmp"), "Python", [], None, config,
        ))

        assert "Not actually completed" in answer
        assert "no \"artist\" entry configured" in answer


async def _async_str(value: str) -> str:
    return value


class TestVerdictFeedbackRendersAsMarkdown:
    """
    Regression: diagnosed live against a real Hulkbuster-Tester verdict
    (google/gemma-4-e4b) that reasoned in markdown-formatted prose --
    cli.squad used to embed verdict.detail/ruling.feedback directly in
    an f-string passed to console.print, which only understands Rich's
    own "[style]...[/]" markup, not Markdown syntax. See
    cli.ui.print_labeled_markdown, which squad.run_task now routes
    through for all three of these prints.
    """

    def test_challenge_detail_is_printed_via_markdown_not_a_raw_fstring(self, monkeypatch):
        from cli import ui

        printed = []
        monkeypatch.setattr(ui.console, "print", lambda *a, **kw: printed.append(a))

        _run(
            monkeypatch,
            architect_results=["plan"],
            coder_results=["attempt"] * 10,
            tester_results=[_verdict("CHALLENGE", "the **event horizon** needs a `photon ring`")] * 10,
            cycles_results=[0],
        )

        markdown_calls = [c[0] for c in printed if hasattr(c[0], "markup")]
        assert any(c.markup == "the **event horizon** needs a `photon ring`" for c in markdown_calls)

    def test_pass_detail_is_printed_via_markdown_not_a_raw_fstring(self, monkeypatch):
        from cli import ui

        printed = []
        monkeypatch.setattr(ui.console, "print", lambda *a, **kw: printed.append(a))

        _run(
            monkeypatch,
            architect_results=["plan"],
            coder_results=["done"],
            tester_results=[_verdict("PASS", "looks **correct** to me")],
            user_results=[user_gate_mod.UserRuling(approved=True)],
        )

        markdown_calls = [c[0] for c in printed if hasattr(c[0], "markup")]
        assert any(c.markup == "looks **correct** to me" for c in markdown_calls)

    def test_user_requested_changes_feedback_is_printed_via_markdown(self, monkeypatch):
        from cli import ui

        printed = []
        monkeypatch.setattr(ui.console, "print", lambda *a, **kw: printed.append(a))

        _run(
            monkeypatch,
            architect_results=["plan"] * 2,
            coder_results=["done"] * 2,
            tester_results=[_verdict("PASS", "ok")] * 2,
            user_results=[
                user_gate_mod.UserRuling(approved=False, feedback="needs **more** polish"),
                user_gate_mod.UserRuling(approved=True),
            ],
        )

        markdown_calls = [c[0] for c in printed if hasattr(c[0], "markup")]
        assert any(c.markup == "needs **more** polish" for c in markdown_calls)


class TestFinalAnswerCorrectsFalseNoChangesClaim:
    """
    Regression: diagnosed live on a synthetic bug-fix challenge -- the real
    fix landed in an earlier cycle and was verified + approved, but the
    LAST cycle's own coder.implement() call made no new edit (correctly --
    nothing was left to fix) and its own local "no files were actually
    modified" banner (cli.agent.run()'s _finalize, which only tracks that
    one call's own edit attempts) got returned as the task's final answer
    verbatim -- flatly contradicting verdict.changed_files, which proves
    real files WERE changed earlier in the task. See cli.squad.
    _correct_false_no_changes_banner/_final_answer_for_approval. Here
    tester.snapshot is mocked to always return {} (see _run's own
    docstring), so run_task's own mid-cycle real-snapshot correction
    never finds anything to fix -- only the final-return-time correction
    (keyed off the Tester mock's own changed_files) fires, exercising
    that call site specifically.
    """

    def test_false_no_files_banner_is_replaced_when_changed_files_proves_otherwise(self, monkeypatch):
        answer, calls = _run(
            monkeypatch,
            coder_results=["⚠️ **No files were actually modified.** The model described a plan "
                           "below but never called a real edit tool — nothing was changed on disk."],
            tester_results=[_verdict("PASS", "ok", changed_files=["cart.py"])],
            user_results=[user_gate_mod.UserRuling(approved=True)],
        )
        assert "were actually changed on disk" in answer
        assert "cart.py" in answer
        assert answer.startswith("⚠️") is False

    def test_genuinely_unchanged_banner_is_left_alone_when_nothing_ever_changed(self, monkeypatch):
        # changed_files empty -- the banner is actually TRUE this time, so
        # it must be passed through untouched rather than papered over.
        # _verdict()'s own `changed_files or ["a.py"]` default would mask
        # an empty list, so build the Verdict directly here.
        empty_verdict = tester_mod.Verdict(verdict="PASS", detail="ok", changed_files=[], test_output=None)
        answer, calls = _run(
            monkeypatch,
            coder_results=["⚠️ **No files were actually modified.** The model described a plan "
                           "below but never called a real edit tool — nothing was changed on disk."],
            tester_results=[empty_verdict],
            user_results=[user_gate_mod.UserRuling(approved=True)],
        )
        assert answer.startswith("⚠️ **No files were actually modified.**")

    def test_a_normal_true_answer_is_unaffected(self, monkeypatch):
        answer, calls = _run(
            monkeypatch,
            coder_results=["cart.py now applies nested discounts correctly."],
            tester_results=[_verdict("PASS", "ok", changed_files=["cart.py"])],
            user_results=[user_gate_mod.UserRuling(approved=True)],
        )
        assert answer == "cart.py now applies nested discounts correctly."

    def test_mid_cycle_banner_is_corrected_before_tester_sees_it(self, monkeypatch, tmp_path):
        """
        Second, more serious regression (see _correct_false_no_changes_
        banner's own docstring): diagnosed live on a harder 3-file
        challenge -- left uncorrected until the final return, a
        misleading banner reached Hulkbuster-Tester AND Rescue-User
        mid-task, where it was read as a FOUNDATIONAL VIOLATION and
        triggered run_task's delete-and-restart escalation, destroying a
        file that actually held a correct fix. Unlike every other test in
        this class, this one deliberately does NOT use _run's blanket
        `tester.snapshot -> {}` mock -- it needs the REAL snapshot/diff
        against an actual file on disk to prove the correction fires
        BEFORE tester.review ever sees the banner, not just at the end.
        """
        ledger = tmp_path / "ledger.py"
        ledger.write_text("buggy content")
        tester_review_calls = []

        async def fake_gather(task, feedback, *, model, max_tokens, root=None):
            return "no research needed"

        async def fake_define(task, findings, codebase_ctx, root, *, model, max_tokens, images=None):
            return "Definition of Done"

        async def fake_design(task, findings, done_spec, codebase_ctx, root, *, feedback=None,
                               model, max_tokens, images=None):
            return "plan"

        async def fake_implement(task, codebase_ctx, root, language, conversation, *, model, max_tokens,
                                  max_rounds, context_budget, confirm_edit=None, images=None,
                                  protected_files=None):
            # Simulates a real edit having actually landed (the earlier-
            # cycle fix in the live regression) while the model's own
            # narration falsely claims nothing happened.
            ledger.write_text("fixed content")
            return ("⚠️ **No files were actually modified.** The model described a plan below "
                    "but never called a real edit tool — nothing was changed on disk.")

        async def fake_review(task, answer, root, before_snapshot, conversation=None, *, model,
                               max_tokens, done_spec=None, step_desc=None, is_final_step=True,
                               images=None, generated_asset_path=None, **kw):
            tester_review_calls.append(answer)
            return _verdict("PASS", "ok", changed_files=["ledger.py"])

        async def fake_review_headless(task, answer, verdict, *, model, max_tokens, done_spec=None,
                                        root=None, images=None, **kw):
            return user_gate_mod.UserRuling(approved=True)

        monkeypatch.setattr(squad.scout, "gather", fake_gather)
        monkeypatch.setattr(squad.spec, "define", fake_define)
        monkeypatch.setattr(squad.architect, "design", fake_design)
        monkeypatch.setattr(squad.coder, "implement", fake_implement)
        monkeypatch.setattr(squad.tester, "review", fake_review)
        monkeypatch.setattr(squad.user_gate, "review_headless", fake_review_headless)

        answer = asyncio.run(squad.run_task(
            "fix the withdraw bug", "codebase ctx", tmp_path, "Python", [], None, _config(),
            interactive=False,
        ))

        assert tester_review_calls, "tester.review was never called"
        assert "were actually changed on disk" in tester_review_calls[0]
        assert not tester_review_calls[0].lstrip().startswith("⚠️")
        assert "were actually changed on disk" in answer
