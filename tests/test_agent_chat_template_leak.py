"""
Regression test for cli.agent._stream_llm stripping leaked chat-template
control tokens (e.g. "<|im_start|>user") from visible content.

Diagnosed live: a jarvis-voice Google Drive test surfaced 2/10 loops where
raw chat-template tokens leaked verbatim into an otherwise-normal reply on
this backend/model combination, corrupting those replies.

Run with: python -m pytest tests/test_agent_chat_template_leak.py -v
"""
import asyncio

from cli import agent


class TestChatTemplateLeakStrip:
    def test_leaked_tokens_are_stripped_from_the_final_answer(self, monkeypatch):
        class FakeSuccessResponse:
            status_code = 200

            def raise_for_status(self):
                return None

            async def aread(self):
                return None

            async def aiter_lines(self):
                yield ('data: {"choices":[{"delta":{"content":'
                       '"Hello <|im_start|>user there<|im_end|> world"},'
                       '"finish_reason":"stop"}]}')
                yield "data: [DONE]"

        class FakeStreamCtx:
            async def __aenter__(self):
                return FakeSuccessResponse()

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

        payload = {"model": "some-model", "max_tokens": 50,
                   "messages": [{"role": "user", "content": "hi"}]}
        text, tool_calls, stall = asyncio.run(agent._stream_llm(payload))
        assert text == "Hello user there world"
        assert "<|" not in text

    def test_normal_content_without_special_tokens_is_unaffected(self, monkeypatch):
        class FakeSuccessResponse:
            status_code = 200

            def raise_for_status(self):
                return None

            async def aread(self):
                return None

            async def aiter_lines(self):
                yield 'data: {"choices":[{"delta":{"content":"Hello there"},"finish_reason":"stop"}]}'
                yield "data: [DONE]"

        class FakeStreamCtx:
            async def __aenter__(self):
                return FakeSuccessResponse()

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

        payload = {"model": "some-model", "max_tokens": 50,
                   "messages": [{"role": "user", "content": "hi"}]}
        text, tool_calls, stall = asyncio.run(agent._stream_llm(payload))
        assert text == "Hello there"
