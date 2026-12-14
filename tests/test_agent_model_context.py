"""
Unit tests for cli.agent's per-run model-context-window override.

INCIDENT: _LMS_CONTEXT_WINDOW_FLOOR (49152) is a hardcoded safety minimum
tuned for qwen3.5-9b's own crash history, applied uniformly to every model
jarvis loads. Switching to a 128-expert MoE ("loop" architecture) model
whose actual per-token memory cost is far higher got the whole jarvis-code
process killed by the OS (out of memory) mid-task, every single attempt,
even after explicitly freeing memory first -- confirmed live that loading
the SAME model with a much smaller context window (8192) and parallel=1
stayed memory-stable through real generation.

set_context_window_floor() is the opt-in escape hatch cli.jarvis_code's
--model-context flag uses to apply that per-run. A FIRST version of this
fix only lowered the floor, leaving the ceiling untouched -- since
_set_context_window's own computed "wanted" value for jarvis's default
--context 9000 (~25384) sits comfortably ABOVE an 8192 floor, "wanted"
silently won anyway on BleedingEdge-Coder's very first turn, and memory
crept right back toward the same danger zone over that run's first ~50
minutes. The fix now pins BOTH floor and ceiling to the same value, making
it an authoritative fixed window for the whole run that no later
context_budget computation can raise back up.

Run with: python -m pytest tests/test_agent_model_context.py -v
"""
import sys

sys.path.insert(0, ".")

from cli import agent

_DEFAULT_FLOOR = 49152
_DEFAULT_CEILING = 200000


class TestSetContextWindowFloor:
    def teardown_method(self):
        # These tests mutate module-level globals -- restore the real
        # defaults afterward so other tests never see a leaked override.
        agent._LMS_CONTEXT_WINDOW_FLOOR = _DEFAULT_FLOOR
        agent._LMS_CONTEXT_WINDOW_CEILING = _DEFAULT_CEILING
        agent._lms_context_window = _DEFAULT_FLOOR

    def test_pins_floor_ceiling_and_the_live_window_immediately(self):
        agent.set_context_window_floor(8192)
        assert agent._LMS_CONTEXT_WINDOW_FLOOR == 8192
        assert agent._LMS_CONTEXT_WINDOW_CEILING == 8192
        assert agent._lms_context_window == 8192

    def test_a_large_context_budget_can_no_longer_raise_it_back_up(self):
        """
        Regression this directly fixes: diagnosed live -- a non-trivial
        context_budget (jarvis's own default --context 9000 tokens, i.e.
        36000 chars) computes "wanted" = 36000//4 + 16384 = 25384, well
        ABOVE an 8192-only floor override -- so the OLD version of this
        fix let BleedingEdge-Coder's very first turn silently reload the
        model at ~25600 tokens instead of the requested 8192. Pinning the
        ceiling too must keep it at exactly 8192 regardless.
        """
        agent.set_context_window_floor(8192)
        agent._set_context_window(context_budget=36000)  # wanted would be ~25384
        assert agent._lms_context_window == 8192

    def test_a_tiny_context_budget_still_resolves_to_the_pinned_value(self):
        agent.set_context_window_floor(8192)
        agent._set_context_window(context_budget=100)  # wanted would be far below 8192 too
        assert agent._lms_context_window == 8192

    def test_clamps_to_a_sane_minimum_even_if_called_with_something_absurdly_small(self):
        agent.set_context_window_floor(1)
        assert agent._LMS_CONTEXT_WINDOW_FLOOR >= 2048
        assert agent._LMS_CONTEXT_WINDOW_CEILING >= 2048

    def test_clamps_to_the_absolute_max_even_if_called_with_something_absurdly_large(self):
        agent.set_context_window_floor(10_000_000)
        assert agent._LMS_CONTEXT_WINDOW_FLOOR == agent._LMS_CONTEXT_WINDOW_ABSOLUTE_MAX
        assert agent._LMS_CONTEXT_WINDOW_CEILING == agent._LMS_CONTEXT_WINDOW_ABSOLUTE_MAX

    def test_repeated_overrides_still_respect_the_immutable_absolute_max(self):
        """The ceiling itself gets overwritten by this function, so a second
        override must clamp against the constant ABSOLUTE_MAX, not whatever
        the ceiling happens to currently be set to."""
        agent.set_context_window_floor(4096)
        agent.set_context_window_floor(10_000_000)
        assert agent._LMS_CONTEXT_WINDOW_CEILING == agent._LMS_CONTEXT_WINDOW_ABSOLUTE_MAX
