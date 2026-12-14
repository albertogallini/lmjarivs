"""
Unit tests for cli.agent._loaded_model_context -- parses `lms ps` to find
the context window a model is CURRENTLY loaded with, so cli.jarvis_code can
skip a redundant --model-context reload when it's already correct.

INCIDENT: running two jarvis-code processes concurrently (two different
project folders, same --model-context) each force-reloaded unconditionally
at startup. The two unload-then-load sequences raced, and `lms ps` showed
TWO separate instances of the same model loaded at once
("qwen/qwen3.5-9b" and "qwen/qwen3.5-9b:2"), doubling memory use for
nothing. Checking the already-loaded context first (via this function)
before that reload lets it be skipped entirely when already correct.

Run with: python -m pytest tests/test_agent_loaded_model_context.py -v
"""
import asyncio
import sys

sys.path.insert(0, ".")

from cli import agent

_LMS_PS_OUTPUT = (
    "\nIDENTIFIER         MODEL              STATUS              SIZE       "
    "CONTEXT    PARALLEL    DEVICE    TTL      \n"
    "qwen/qwen3.5-9b    qwen/qwen3.5-9b    PROCESSINGPROMPT    5.98 GB    "
    "65536      1           Local     24h / 24h\n\n"
)

_LMS_PS_EMPTY = (
    "\nNo models are currently loaded.\n\n"
    "To load a model, run:\n\n    lms load <model path>\n"
)

_LMS_PS_TWO_MODELS = (
    "\nIDENTIFIER             MODEL                  STATUS    SIZE       "
    "CONTEXT    PARALLEL    DEVICE    TTL      \n"
    "qwen/qwen3.5-9b        qwen/qwen3.5-9b        IDLE      5.98 GB    "
    "65536      1           Local     24h / 24h\n"
    "inkling-2-mini-3090    inkling-2-mini-3090    IDLE      9.94 GB    "
    "20000      1           Local     24h / 24h\n\n"
)


class _FakeProc:
    def __init__(self, stdout_bytes: bytes):
        self._stdout_bytes = stdout_bytes

    async def communicate(self):
        return self._stdout_bytes, b""


def _patch_lms_ps(monkeypatch, output: str):
    async def fake_create_subprocess_exec(*args, **kwargs):
        return _FakeProc(output.encode())
    monkeypatch.setattr(agent.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)


class TestLoadedModelContext:
    def test_finds_the_context_of_a_loaded_model(self, monkeypatch):
        _patch_lms_ps(monkeypatch, _LMS_PS_OUTPUT)
        result = asyncio.run(agent._loaded_model_context("qwen/qwen3.5-9b"))
        assert result == 65536

    def test_returns_none_when_nothing_is_loaded(self, monkeypatch):
        _patch_lms_ps(monkeypatch, _LMS_PS_EMPTY)
        result = asyncio.run(agent._loaded_model_context("qwen/qwen3.5-9b"))
        assert result is None

    def test_returns_none_for_a_model_not_in_the_listing(self, monkeypatch):
        _patch_lms_ps(monkeypatch, _LMS_PS_OUTPUT)
        result = asyncio.run(agent._loaded_model_context("inkling-2-mini-3090"))
        assert result is None

    def test_picks_the_right_row_among_several_loaded_models(self, monkeypatch):
        _patch_lms_ps(monkeypatch, _LMS_PS_TWO_MODELS)
        assert asyncio.run(agent._loaded_model_context("qwen/qwen3.5-9b")) == 65536
        assert asyncio.run(agent._loaded_model_context("inkling-2-mini-3090")) == 20000

    def test_subprocess_failure_returns_none_rather_than_raising(self, monkeypatch):
        async def fake_create_subprocess_exec(*args, **kwargs):
            raise OSError("lms not found")
        monkeypatch.setattr(agent.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
        result = asyncio.run(agent._loaded_model_context("qwen/qwen3.5-9b"))
        assert result is None

    def test_unparseable_context_column_returns_none(self, monkeypatch):
        garbled = (
            "\nIDENTIFIER         MODEL              STATUS    SIZE       "
            "CONTEXT    PARALLEL    DEVICE    TTL      \n"
            "qwen/qwen3.5-9b    qwen/qwen3.5-9b    IDLE      5.98 GB    "
            "N/A        1           Local     24h / 24h\n\n"
        )
        _patch_lms_ps(monkeypatch, garbled)
        result = asyncio.run(agent._loaded_model_context("qwen/qwen3.5-9b"))
        assert result is None
