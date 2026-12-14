"""
Unit tests for cli.agent.ensure_role_model and set_context_window_floor's
None-restore behavior -- the per-role model swap the user explicitly asked
for: a squad can configure a SEPARATE model for BleedingEdge-Coder (e.g. a
code-focused model with no vision support) from the rest of the squad (a
vision-capable model, used by Mark1-Gatherer/FRIDAY-Spec/Mark2-Architect/
Hulkbuster-Tester/Rescue-User), with the hard requirement that only ONE of
the two is ever resident in LM Studio at a time.

Run with: python -m pytest tests/test_agent_role_model_swap.py -v
"""
import sys

sys.path.insert(0, ".")

import pytest

from cli import agent

_DEFAULT_FLOOR = agent._LMS_CONTEXT_WINDOW_DEFAULT_FLOOR
_DEFAULT_CEILING = agent._LMS_CONTEXT_WINDOW_DEFAULT_CEILING


class TestSetContextWindowFloorNoneRestoresDefaults:
    def teardown_method(self):
        agent._LMS_CONTEXT_WINDOW_FLOOR = _DEFAULT_FLOOR
        agent._LMS_CONTEXT_WINDOW_CEILING = _DEFAULT_CEILING
        agent._lms_context_window = _DEFAULT_FLOOR

    def test_none_restores_the_original_defaults_after_a_pin(self):
        agent.set_context_window_floor(16384)
        assert agent._LMS_CONTEXT_WINDOW_FLOOR == 16384
        agent.set_context_window_floor(None)
        assert agent._LMS_CONTEXT_WINDOW_FLOOR == _DEFAULT_FLOOR
        assert agent._LMS_CONTEXT_WINDOW_CEILING == _DEFAULT_CEILING
        assert agent._lms_context_window == _DEFAULT_FLOOR

    def test_none_is_idempotent_with_no_prior_pin(self):
        agent.set_context_window_floor(None)
        assert agent._LMS_CONTEXT_WINDOW_FLOOR == _DEFAULT_FLOOR
        assert agent._LMS_CONTEXT_WINDOW_CEILING == _DEFAULT_CEILING


class TestEnsureRoleModel:
    def teardown_method(self):
        agent._LMS_CONTEXT_WINDOW_FLOOR = _DEFAULT_FLOOR
        agent._LMS_CONTEXT_WINDOW_CEILING = _DEFAULT_CEILING
        agent._lms_context_window = _DEFAULT_FLOOR

    @pytest.mark.asyncio
    async def test_already_the_sole_loaded_model_skips_reload(self, monkeypatch):
        async def fake_loaded():
            return {"inkling-2-mini-3090"}
        reload_calls = []

        async def fake_reload(model, *, reason="model crashed"):
            reload_calls.append(model)
            return True

        monkeypatch.setattr(agent, "_currently_loaded_models", fake_loaded)
        monkeypatch.setattr(agent, "_reload_model", fake_reload)

        ok = await agent.ensure_role_model("inkling-2-mini-3090", 16384)
        assert ok is True
        assert reload_calls == []
        # Still applies the requested context window even on the no-op path,
        # so a later real load elsewhere in this process uses it.
        assert agent._LMS_CONTEXT_WINDOW_FLOOR == 16384
        assert agent._LMS_CONTEXT_WINDOW_CEILING == 16384

    @pytest.mark.asyncio
    async def test_a_different_model_resident_forces_a_clean_reload(self, monkeypatch):
        """The core 'only one at a time' guarantee: even if the WANTED model
        happens to already be among what's loaded, any extra model resident
        alongside it must still trigger a full reload (unload-everything-
        then-load-just-this-one), never leave two models up."""
        async def fake_loaded():
            return {"qwen/qwen3.5-9b", "inkling-2-mini-3090"}
        reload_calls = []

        async def fake_reload(model, *, reason="model crashed"):
            reload_calls.append(model)
            return True

        monkeypatch.setattr(agent, "_currently_loaded_models", fake_loaded)
        monkeypatch.setattr(agent, "_reload_model", fake_reload)

        ok = await agent.ensure_role_model("inkling-2-mini-3090", 16384)
        assert ok is True
        assert reload_calls == ["inkling-2-mini-3090"]

    @pytest.mark.asyncio
    async def test_nothing_loaded_triggers_a_reload(self, monkeypatch):
        async def fake_loaded():
            return set()
        reload_calls = []

        async def fake_reload(model, *, reason="model crashed"):
            reload_calls.append(model)
            return True

        monkeypatch.setattr(agent, "_currently_loaded_models", fake_loaded)
        monkeypatch.setattr(agent, "_reload_model", fake_reload)

        ok = await agent.ensure_role_model("qwen/qwen3.5-9b", None)
        assert ok is True
        assert reload_calls == ["qwen/qwen3.5-9b"]
        # context_tokens=None must restore the default (unconstrained)
        # window, not leave a stale pin from a previous role's model.
        assert agent._LMS_CONTEXT_WINDOW_FLOOR == _DEFAULT_FLOOR
        assert agent._LMS_CONTEXT_WINDOW_CEILING == _DEFAULT_CEILING

    @pytest.mark.asyncio
    async def test_swapping_back_to_the_design_model_restores_its_wide_context(self, monkeypatch):
        """End-to-end of the user's own scenario: pin to 16384 for the coder
        model, then swap back to the design model with context_tokens=None
        -- it must NOT still be stuck at 16384."""
        loaded = {"inkling-2-mini-3090"}

        async def fake_loaded():
            return set(loaded)

        async def fake_reload(model, *, reason="model crashed"):
            loaded.clear()
            loaded.add(model)
            return True

        monkeypatch.setattr(agent, "_currently_loaded_models", fake_loaded)
        monkeypatch.setattr(agent, "_reload_model", fake_reload)

        await agent.ensure_role_model("inkling-2-mini-3090", 16384)
        assert agent._LMS_CONTEXT_WINDOW_CEILING == 16384

        await agent.ensure_role_model("qwen/qwen3.5-9b", None)
        assert loaded == {"qwen/qwen3.5-9b"}
        assert agent._LMS_CONTEXT_WINDOW_FLOOR == _DEFAULT_FLOOR
        assert agent._LMS_CONTEXT_WINDOW_CEILING == _DEFAULT_CEILING
