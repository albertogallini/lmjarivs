"""
Unit tests for cli.agent's non-vision-model fallback.

INCIDENT: switching the squad to a different local model (a 128x1.8B MoE,
no vision support) made BleedingEdge-Coder fail 9/9 times with an identical
400 "does not support image inputs" error -- every squad role attaches the
task's reference images to its first turn, and reloading (the agent's
existing crash-recovery path) can never fix a model that genuinely lacks
vision support, so every cycle re-sent the same image-laden payload and
hit the same wall, burning the whole run's cycle budget for nothing.
_stream_llm now detects this specific, deterministic error and strips the
image content before retrying once, so a non-vision model can still work
from the task's textual description.

Run with: python -m pytest tests/test_agent_vision_fallback.py -v
"""
import asyncio
import sys

import pytest

sys.path.insert(0, ".")

from cli import agent


class TestHasImageContent:
    def test_true_when_a_message_has_an_image_block(self):
        messages = [
            {"role": "user", "content": [
                {"type": "text", "text": "look at this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
            ]},
        ]
        assert agent._has_image_content(messages) is True

    def test_false_for_plain_text_messages(self):
        messages = [{"role": "user", "content": "just text"}]
        assert agent._has_image_content(messages) is False

    def test_false_for_a_text_only_list_content(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "no image here"}]}]
        assert agent._has_image_content(messages) is False


class TestStripImages:
    def test_removes_image_blocks_keeping_text(self):
        messages = [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": [
                {"type": "text", "text": "fix this task"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
            ]},
        ]
        stripped = agent._strip_images(messages)
        assert stripped == [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "fix this task"},
        ]
        assert not agent._has_image_content(stripped)

    def test_drops_an_image_only_message_with_no_text_left(self):
        messages = [
            {"role": "user", "content": "keep me"},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
            ]},
        ]
        stripped = agent._strip_images(messages)
        assert stripped == [{"role": "user", "content": "keep me"}]

    def test_plain_text_messages_pass_through_unchanged(self):
        messages = [{"role": "user", "content": "plain text, no list content"}]
        assert agent._strip_images(messages) == messages


class TestStreamLlmVisionFallback:
    def test_retries_without_images_on_the_exact_lm_studio_error(self, monkeypatch):
        """
        Regression: diagnosed live -- this exact error text, from a real
        LM Studio 400 response, must trigger the strip-and-retry path, not
        the generic crash-reload path (which would be a wasted no-op here)
        or an immediate raise (which would fail the whole task for a
        condition that stripping the image fixes for free).
        """
        import httpx

        calls = []

        class FakeResponse:
            status_code = 400
            text = ('{"error": {"message": "The provided messages contain images, '
                     'but some-model does not support image inputs."}}')

            async def aread(self):
                return None

            def raise_for_status(self):
                raise httpx.HTTPStatusError("400", request=None, response=self)

        async def fake_post_stream(method, url, json=None, **kw):
            calls.append(json)
            raise AssertionError("use the real stream path stub below instead")

        # Patch at the level _stream_llm actually drives: its client.stream(...)
        # context manager. We fake two behaviors keyed off whether the outgoing
        # payload still has image content.
        class FakeStreamCtx:
            def __init__(self, has_image):
                self.has_image = has_image

            async def __aenter__(self):
                if self.has_image:
                    return FakeResponse()
                return FakeSuccessResponse()

            async def __aexit__(self, *a):
                return False

        class FakeSuccessResponse:
            status_code = 200

            def raise_for_status(self):
                return None

            async def aread(self):
                return None

            async def aiter_lines(self):
                yield 'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":"stop"}]}'
                yield "data: [DONE]"

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, method, url, json=None, **kw):
                calls.append(json)
                return FakeStreamCtx(agent._has_image_content(json["messages"]))

        monkeypatch.setattr(agent.httpx, "AsyncClient", lambda *a, **kw: FakeClient())

        payload = {
            "model": "some-model", "max_tokens": 50,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "do the task"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
            ]}],
        }
        text, tool_calls, stall = asyncio.run(agent._stream_llm(payload))
        assert text == "Hello"
        # First call still had the image; the retry must not.
        assert len(calls) == 2
        assert agent._has_image_content(calls[0]["messages"])
        assert not agent._has_image_content(calls[1]["messages"])

    def test_retries_without_images_on_a_different_backends_500_wording(self, monkeypatch):
        """
        Regression: diagnosed live -- a role routed to an externally-managed
        raw llama-server (see agent.set_endpoint_override) hit the SAME
        underlying no-vision-support problem, but that engine returns a 500
        with completely different wording ("image input is not supported -
        hint: if this is unexpected, you may need to provide the mmproj")
        than LM Studio's own 400 ("does not support image inputs"). The
        original exact-phrase/400-only check missed this entirely and fell
        through to the generic crash-reload path -- which, for an
        externally-managed server, can never succeed (see the next test).
        """
        import httpx

        class FakeResponse:
            status_code = 500
            text = ('{"error":{"code":500,"message":"image input is not supported - hint: '
                    'if this is unexpected, you may need to provide the mmproj",'
                    '"type":"server_error"}}')

            async def aread(self):
                return None

            def raise_for_status(self):
                raise httpx.HTTPStatusError("500", request=None, response=self)

        class FakeStreamCtx:
            def __init__(self, has_image):
                self.has_image = has_image

            async def __aenter__(self):
                if self.has_image:
                    return FakeResponse()
                return FakeSuccessResponse()

            async def __aexit__(self, *a):
                return False

        class FakeSuccessResponse:
            status_code = 200

            def raise_for_status(self):
                return None

            async def aread(self):
                return None

            async def aiter_lines(self):
                yield 'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":"stop"}]}'
                yield "data: [DONE]"

        calls = []

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, method, url, json=None, **kw):
                calls.append(json)
                return FakeStreamCtx(agent._has_image_content(json["messages"]))

        monkeypatch.setattr(agent.httpx, "AsyncClient", lambda *a, **kw: FakeClient())

        payload = {
            "model": "coder-external", "max_tokens": 50,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "do the task"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
            ]}],
        }
        text, tool_calls, stall = asyncio.run(agent._stream_llm(payload))
        assert text == "Hello"
        assert len(calls) == 2
        assert agent._has_image_content(calls[0]["messages"])
        assert not agent._has_image_content(calls[1]["messages"])

    def test_externally_managed_server_crash_is_not_reloaded_via_lms(self, monkeypatch):
        """
        Regression: diagnosed live -- a role on set_endpoint_override's
        external server hit a real (non-vision) error and fell into the
        generic crash-reload path, which ran `lms load <name>` on a model
        name `lms` has never heard of (not one LM Studio manages) -- always
        failed, burning the whole cycle budget 3 times over on an attempt
        that could never possibly succeed. With the endpoint overridden,
        _stream_llm must never call _reload_model -- it instead retries the
        same request a bounded number of times (see
        test_externally_managed_server_retries_then_recovers) and finally
        raises once that budget is exhausted, since a persistent error
        really is unrecoverable here.
        """
        import httpx

        class FakeResponse:
            status_code = 500
            text = '{"error":{"message":"some other real backend error"}}'

            async def aread(self):
                return None

            def raise_for_status(self):
                raise httpx.HTTPStatusError("500", request=None, response=self)

        class FakeStreamCtx:
            async def __aenter__(self):
                return FakeResponse()

            async def __aexit__(self, *a):
                return False

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, method, url, json=None, **kw):
                return FakeStreamCtx()

        monkeypatch.setattr(agent.httpx, "AsyncClient", lambda *a, **kw: FakeClient())

        reload_calls = []

        async def fake_reload(*a, **kw):
            reload_calls.append((a, kw))
            return True

        monkeypatch.setattr(agent, "_reload_model", fake_reload)
        # Don't actually wait out the real 5s-per-retry backoff in a test.
        async def _no_sleep(*a, **kw):
            return None
        monkeypatch.setattr(agent.asyncio, "sleep", _no_sleep)
        agent.set_endpoint_override("http://127.0.0.1:8089/v1/chat/completions")
        try:
            payload = {"model": "coder-external", "max_tokens": 50,
                       "messages": [{"role": "user", "content": "do the task"}]}
            with pytest.raises(httpx.HTTPStatusError):
                asyncio.run(agent._stream_llm(payload))
        finally:
            agent.set_endpoint_override(None)
        assert reload_calls == []

    def test_externally_managed_server_retries_then_recovers(self, monkeypatch):
        """
        Regression this directly fixes: diagnosed live on a Pong run --
        the external play-testing server returned a transient "Compute
        error" (500) exactly once during the squad's FINAL review, and
        the old code raised immediately on that first error with no
        retry at all. Both callers up the stack (cli.tester.review and
        cli.user_gate.review_headless) fail open/closed on that exception
        without ever knowing the error might have been transient, so the
        task got silently approved (or redesigned) with zero actual
        verification having run -- a real bug (both spaceship paddles
        rendered on the same side) slipped through exactly this gap.
        Since the server is externally managed, reloading isn't possible,
        but a plain retry of the same request after a short pause is --
        confirmed live the external server often recovers within seconds.
        """
        import httpx

        class FakeFailResponse:
            status_code = 500
            text = '{"error":{"message":"Compute error."}}'

            async def aread(self):
                return None

            def raise_for_status(self):
                raise httpx.HTTPStatusError("500", request=None, response=self)

        class FakeFailCtx:
            async def __aenter__(self):
                return FakeFailResponse()

            async def __aexit__(self, *a):
                return False

        class FakeOkCtx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            @property
            def status_code(self):
                return 200

            def raise_for_status(self):
                pass

            async def aiter_lines(self):
                for line in (
                    'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":null}]}',
                    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
                    "data: [DONE]",
                ):
                    yield line

        calls = []

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, method, url, json=None, **kw):
                calls.append(1)
                return FakeFailCtx() if len(calls) == 1 else FakeOkCtx()

        monkeypatch.setattr(agent.httpx, "AsyncClient", lambda *a, **kw: FakeClient())

        reload_calls = []

        async def fake_reload(*a, **kw):
            reload_calls.append((a, kw))
            return True

        monkeypatch.setattr(agent, "_reload_model", fake_reload)
        async def _no_sleep(*a, **kw):
            return None
        monkeypatch.setattr(agent.asyncio, "sleep", _no_sleep)
        agent.set_endpoint_override("http://127.0.0.1:8092/v1/chat/completions")
        try:
            payload = {"model": "ui-tars-7b-dpo", "max_tokens": 50,
                       "messages": [{"role": "user", "content": "do the task"}]}
            text, _, _ = asyncio.run(agent._stream_llm(payload))
        finally:
            agent.set_endpoint_override(None)
        assert text == "ok"
        assert len(calls) == 2  # failed once, recovered on retry
        assert reload_calls == []  # never tried `lms load` on an external server

    def test_connect_error_to_a_dead_external_server_is_reported_not_raw_raised(self, monkeypatch):
        """
        Regression: diagnosed live -- an externally-managed server that
        crashed or failed to start (e.g. a bad model path in its own
        start_command) refuses the TCP connection outright, raising
        httpx.ConnectError. This wasn't in _stream_llm's caught exception
        tuple NOR recognized by _model_is_crashed_or_unloaded, so it
        bypassed every retry/clean-report path and propagated immediately
        as a bare "ConnectError: All connection attempts failed" with the
        whole task turn abandoned on the very first occurrence. With the
        fix, it's recognized as a crash -- for an endpoint-overridden role,
        that means the clean "external server errored, cannot be reloaded
        automatically" report (same as the other crash-class errors),
        not a raw unhandled exception escaping with no diagnosis at all.
        """
        import httpx

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, method, url, json=None, **kw):
                raise httpx.ConnectError("All connection attempts failed")

        monkeypatch.setattr(agent.httpx, "AsyncClient", lambda *a, **kw: FakeClient())

        reload_calls = []

        async def fake_reload(*a, **kw):
            reload_calls.append((a, kw))
            return True

        monkeypatch.setattr(agent, "_reload_model", fake_reload)

        async def _no_sleep(*a, **kw):
            return None
        monkeypatch.setattr(agent.asyncio, "sleep", _no_sleep)
        agent.set_endpoint_override("http://127.0.0.1:8089/v1/chat/completions")
        try:
            payload = {"model": "coder-external", "max_tokens": 50,
                       "messages": [{"role": "user", "content": "do the task"}]}
            with pytest.raises(httpx.ConnectError):
                asyncio.run(agent._stream_llm(payload))
        finally:
            agent.set_endpoint_override(None)
        # Recognized as a crash (reaches the externally-managed-server
        # branch) -- never tries a pointless `lms load` on a model lms
        # doesn't know about.
        assert reload_calls == []


class TestResponseFormatToolsConflictFallback:
    """
    Regression: diagnosed live -- Hulkbuster-Tester's review() (and the
    other squad roles' own small lookup loops) always send "tools"/
    "tool_choice" on every call, even though most calls never actually
    need one. A model configured in LM Studio with its own default
    structured-output ("Response Format"/JSON schema) setting --
    independent of anything jarvis sends -- rejects combining that with
    "tools" outright: "Cannot use response_format or json_schema with
    tools." Always a 400, but embedded in the SSE stream rather than
    surfaced as the HTTP status (LM Studio's own OpenAI-compat wrapper
    keeps the HTTP status 200 and puts the error in a chunk instead), so
    it arrives here as a RuntimeError, not an httpx.HTTPStatusError --
    _model_is_crashed_or_unloaded's blanket "any RuntimeError means
    crashed" rule then burned 4 full reload cycles (confirmed live, ~1+
    minute each) before finally giving up and reporting the whole review
    as failed, since the identical request shape triggers the identical
    rejection every single time no matter how many times the model is
    reloaded. Fix: recognize this specific, deterministic error and strip
    tools/tool_choice before retrying once, the same degrade-gracefully
    pattern already used for the no-vision-support case above.
    """

    def test_retries_without_tools_on_the_exact_error_text(self, monkeypatch):
        class FakeErrorResponse:
            status_code = 200

            def raise_for_status(self):
                return None

            async def aread(self):
                return None

            async def aiter_lines(self):
                yield ('data: {"error": "Engine protocol predict request returned 400: '
                       'Cannot use response_format or json_schema with tools."}')

        class FakeSuccessResponse:
            status_code = 200

            def raise_for_status(self):
                return None

            async def aread(self):
                return None

            async def aiter_lines(self):
                yield 'data: {"choices":[{"delta":{"content":"PASS: looks good"},"finish_reason":"stop"}]}'
                yield "data: [DONE]"

        class FakeStreamCtx:
            def __init__(self, has_tools):
                self.has_tools = has_tools

            async def __aenter__(self):
                return FakeErrorResponse() if self.has_tools else FakeSuccessResponse()

            async def __aexit__(self, *a):
                return False

        calls = []

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, method, url, json=None, **kw):
                calls.append(json)
                return FakeStreamCtx(bool(json.get("tools")))

        monkeypatch.setattr(agent.httpx, "AsyncClient", lambda *a, **kw: FakeClient())

        payload = {
            "model": "google/gemma-4-e4b", "max_tokens": 200,
            "messages": [{"role": "user", "content": "review this"}],
            "tools": [{"type": "function", "function": {"name": "view_image"}}],
            "tool_choice": "auto",
        }
        text, tool_calls, stall = asyncio.run(agent._stream_llm(payload))
        assert text == "PASS: looks good"
        # First call still had tools; the retry must not.
        assert len(calls) == 2
        assert calls[0].get("tools")
        assert "tools" not in calls[1]
        assert "tool_choice" not in calls[1]

    def test_unrelated_runtime_error_still_goes_through_the_normal_crash_path(self, monkeypatch):
        """A RuntimeError that ISN'T this specific conflict must still be
        treated as a generic crash (reload-worthy), not silently stripped
        of tools -- only the exact diagnosed error text should trigger
        this fallback."""
        class FakeErrorResponse:
            status_code = 200

            def raise_for_status(self):
                return None

            async def aread(self):
                return None

            async def aiter_lines(self):
                yield 'data: {"error": "model has crashed -- worker process terminated unexpectedly"}'

        class FakeStreamCtx:
            async def __aenter__(self):
                return FakeErrorResponse()

            async def __aexit__(self, *a):
                return False

        calls = []

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, method, url, json=None, **kw):
                calls.append(json)
                return FakeStreamCtx()

        monkeypatch.setattr(agent.httpx, "AsyncClient", lambda *a, **kw: FakeClient())

        async def fake_reload(*a, **kw):
            return False  # simulate a failed reload -- no real `lms`/subprocess calls

        monkeypatch.setattr(agent, "_reload_model", fake_reload)

        payload = {
            "model": "google/gemma-4-e4b", "max_tokens": 200,
            "messages": [{"role": "user", "content": "review this"}],
            "tools": [{"type": "function", "function": {"name": "view_image"}}],
            "tool_choice": "auto",
        }
        with pytest.raises(RuntimeError):
            asyncio.run(agent._stream_llm(payload))
        # Every retry attempt kept tools -- this failure mode must never
        # trigger the tools-stripping fallback.
        assert all(c.get("tools") for c in calls)


class TestNoVisionModelRememberedAcrossCalls:
    """
    Regression: diagnosed live -- the image-strip-and-retry fallback only
    ever fixed the CURRENT call's local payload, not the caller's own
    persistent conversation history (cli.agent.run()'s round loop rebuilds
    `history = [system] + conversation` fresh every round). For a role on
    a model with NO vision support, every SINGLE subsequent round paid
    the same wasted "send with image -> 400 -> strip -> resend" double
    round-trip -- the user watched this fire on every single tool-calling
    round of a long task. Once a model proves it has no vision support,
    _stream_llm must remember it and strip images proactively on every
    later call, not just the one that discovered it.
    """

    def setup_method(self):
        agent._known_no_vision_models.clear()

    teardown_method = setup_method

    def test_second_call_with_same_model_strips_proactively_no_wasted_round_trip(self, monkeypatch):
        import httpx

        class FakeResponse:
            status_code = 400
            text = ('{"error": {"message": "The provided messages contain images, '
                     'but no-vision-model does not support image inputs."}}')

            async def aread(self):
                return None

            def raise_for_status(self):
                raise httpx.HTTPStatusError("400", request=None, response=self)

        class FakeSuccessResponse:
            status_code = 200

            def raise_for_status(self):
                return None

            async def aread(self):
                return None

            async def aiter_lines(self):
                yield 'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":"stop"}]}'
                yield "data: [DONE]"

        calls = []

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, method, url, json=None, **kw):
                calls.append(json)

                class Ctx:
                    async def __aenter__(ctx_self):
                        if agent._has_image_content(json["messages"]):
                            return FakeResponse()
                        return FakeSuccessResponse()

                    async def __aexit__(ctx_self, *a):
                        return False
                return Ctx()

        monkeypatch.setattr(agent.httpx, "AsyncClient", lambda *a, **kw: FakeClient())

        image_payload = {
            "model": "no-vision-model", "max_tokens": 50,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "do the task"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
            ]}],
        }

        # First call: discovers no vision support via the 400 -- one
        # wasted round-trip (unavoidable the very first time).
        text1, _, _ = asyncio.run(agent._stream_llm(image_payload))
        assert text1 == "Hello"
        assert len(calls) == 2  # the failed image attempt + the stripped retry
        assert "no-vision-model" in agent._known_no_vision_models

        # Second call -- simulating the NEXT round, built fresh from a
        # conversation history that still carries the original image
        # (exactly what cli.agent.run() does) -- must strip PROACTIVELY,
        # with NO wasted 400 attempt this time.
        calls.clear()
        text2, _, _ = asyncio.run(agent._stream_llm(image_payload))
        assert text2 == "Hello"
        assert len(calls) == 1  # no failed attempt -- went straight to the stripped call
        assert not agent._has_image_content(calls[0]["messages"])
