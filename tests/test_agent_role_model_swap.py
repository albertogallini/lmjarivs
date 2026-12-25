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
import asyncio
import json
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


_LMS_LS_JSON_SAMPLE = json.dumps([
    {"modelKey": "qwen/qwen3-coder-30b", "path": "qwen/qwen3-coder-30b", "sizeBytes": 14583184716},
    {"modelKey": "qwen/qwen3.5-9b", "path": "qwen/qwen3.5-9b", "sizeBytes": 5977257833},
])


class TestLmStudioModelSizeMb:
    """
    agent._lm_studio_model_size_mb -- a real, measured stand-in for how
    much memory an LM-Studio-managed model needs once loaded, mirroring
    _gguf_size_mb_from_command's same role for an externally-managed
    server's own .gguf file(s). See its own docstring for the live crash
    (a 24GB machine forced into a hard physical restart) this exists to
    fix: a generic ~6GB-class size guess badly underestimating a 30B
    coder model's real ~13.9GB footprint.
    """

    def _patch_lms_ls(self, monkeypatch, stdout: bytes):
        class FakeProc:
            async def communicate(self):
                return stdout, b""
        async def fake_create_subprocess_exec(*args, **kwargs):
            assert args == ("lms", "ls", "--json")
            return FakeProc()
        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    @pytest.mark.asyncio
    async def test_finds_the_real_size_of_a_known_model(self, monkeypatch):
        self._patch_lms_ls(monkeypatch, _LMS_LS_JSON_SAMPLE.encode())
        size_mb = await agent._lm_studio_model_size_mb("qwen/qwen3-coder-30b")
        # 14583184716 bytes -> ~13907 MB, NOT the generic 10000MB guess.
        assert size_mb == 13907

    @pytest.mark.asyncio
    async def test_unknown_model_returns_none(self, monkeypatch):
        self._patch_lms_ls(monkeypatch, _LMS_LS_JSON_SAMPLE.encode())
        assert await agent._lm_studio_model_size_mb("not-a-real-model") is None

    @pytest.mark.asyncio
    async def test_subprocess_failure_returns_none_not_raises(self, monkeypatch):
        async def fake_create_subprocess_exec(*args, **kwargs):
            raise OSError("lms not on PATH")
        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        assert await agent._lm_studio_model_size_mb("qwen/qwen3-coder-30b") is None

    @pytest.mark.asyncio
    async def test_malformed_json_returns_none_not_raises(self, monkeypatch):
        self._patch_lms_ls(monkeypatch, b"not json")
        assert await agent._lm_studio_model_size_mb("qwen/qwen3-coder-30b") is None


class TestEnsureRoleModelWeighsRealIncomingModelSize:
    """
    Regression this directly fixes: diagnosed live -- running the chess
    project on a 24GB machine froze hard enough to require a physical
    forced restart (confirmed via the resulting macOS panic log's
    "btn_rst" cause) while swapping from Mark42-Artist's own resident
    sd-server (several GB, for this session's Qwen-Image-2.1-Turbo
    switch) to the 30B coder model. ensure_role_model's call into
    maybe_stop_external_server previously passed NO estimate at all,
    silently defaulting to the generic ~6GB-class
    _TYPICAL_OTHER_MODEL_ESTIMATE_MB -- badly underestimating the 30B
    coder's real ~13.9GB footprint, so the headroom check judged it safe
    to keep BOTH resident together, exceeding the physical 24GB ceiling.
    """

    def teardown_method(self):
        agent._LMS_CONTEXT_WINDOW_FLOOR = _DEFAULT_FLOOR
        agent._LMS_CONTEXT_WINDOW_CEILING = _DEFAULT_CEILING
        agent._lms_context_window = _DEFAULT_FLOOR
        agent._external_server_proc = None

    @pytest.mark.asyncio
    async def test_real_model_size_is_passed_to_the_headroom_check_not_the_generic_default(self, monkeypatch):
        class FakeExternalProc:
            returncode = None
        agent._external_server_proc = FakeExternalProc()

        async def fake_loaded():
            return set()

        async def fake_reload(model, *, reason="model crashed"):
            return True

        async def fake_size(model):
            assert model == "qwen/qwen3-coder-30b"
            return 13907  # the model's real size, not the generic 10000 default

        seen_estimates = []

        async def fake_maybe_stop(incoming_model_estimate_mb=agent._TYPICAL_OTHER_MODEL_ESTIMATE_MB):
            seen_estimates.append(incoming_model_estimate_mb)

        monkeypatch.setattr(agent, "_currently_loaded_models", fake_loaded)
        monkeypatch.setattr(agent, "_reload_model", fake_reload)
        monkeypatch.setattr(agent, "_lm_studio_model_size_mb", fake_size)
        monkeypatch.setattr(agent, "maybe_stop_external_server", fake_maybe_stop)

        await agent.ensure_role_model("qwen/qwen3-coder-30b", None)

        assert seen_estimates == [13907]
        assert seen_estimates[0] != agent._TYPICAL_OTHER_MODEL_ESTIMATE_MB

    @pytest.mark.asyncio
    async def test_unknown_model_size_falls_back_to_the_generic_default(self, monkeypatch):
        class FakeExternalProc:
            returncode = None
        agent._external_server_proc = FakeExternalProc()

        async def fake_loaded():
            return set()

        async def fake_reload(model, *, reason="model crashed"):
            return True

        async def fake_size(model):
            return None  # lms ls --json lookup failed / model not found

        seen_estimates = []

        async def fake_maybe_stop(incoming_model_estimate_mb=agent._TYPICAL_OTHER_MODEL_ESTIMATE_MB):
            seen_estimates.append(incoming_model_estimate_mb)

        monkeypatch.setattr(agent, "_currently_loaded_models", fake_loaded)
        monkeypatch.setattr(agent, "_reload_model", fake_reload)
        monkeypatch.setattr(agent, "_lm_studio_model_size_mb", fake_size)
        monkeypatch.setattr(agent, "maybe_stop_external_server", fake_maybe_stop)

        await agent.ensure_role_model("some-model", None)

        assert seen_estimates == [agent._TYPICAL_OTHER_MODEL_ESTIMATE_MB]

    @pytest.mark.asyncio
    async def test_no_external_server_resident_skips_the_lookup_entirely(self, monkeypatch):
        """The common case (no artist role configured at all) must never
        pay for an `lms ls --json` subprocess call it has no use for."""
        agent._external_server_proc = None

        async def fake_loaded():
            return set()

        async def fake_reload(model, *, reason="model crashed"):
            return True

        size_lookup_calls = []

        async def fake_size(model):
            size_lookup_calls.append(model)
            return 13907

        monkeypatch.setattr(agent, "_currently_loaded_models", fake_loaded)
        monkeypatch.setattr(agent, "_reload_model", fake_reload)
        monkeypatch.setattr(agent, "_lm_studio_model_size_mb", fake_size)

        await agent.ensure_role_model("qwen/qwen3-coder-30b", None)

        assert size_lookup_calls == []
