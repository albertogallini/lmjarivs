"""
Unit tests for cli.decision -- the optional, fast secondary classifier role
(e.g. Intern-Decision-4B) consulted by cli.tester.review/cli.user_gate.
review_headless. Isolated from both of those call sites (see
tests/test_tester.py::TestDecisionModelWiring and tests/test_user_gate.py's
own equivalent) -- this file only exercises cli.decision itself: URL
derivation and the classify() call's own HTTP/parsing behavior, mocked the
same way tests/test_user_gate.py::TestPlayAndReportBrowser already mocks
httpx.AsyncClient (no real network call).

Run with: python -m pytest tests/test_decision.py -v
"""
import asyncio
import sys

sys.path.insert(0, ".")

from cli import decision


def _fake_client(text: str | None = None, *, raises: bool = False):
    """Same FakeResponse/FakeClient shape as
    tests/test_user_gate.py::TestPlayAndReportBrowser's own httpx mock."""
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            if raises:
                raise RuntimeError("boom")

        def json(self):
            return {"choices": [{"message": {"content": text}}]}

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None):
            calls.append((url, json))
            return FakeResponse()

    return FakeClient(), calls


class TestChatUrl:
    def test_bare_root_gets_the_full_path_appended(self):
        assert decision._chat_url("http://127.0.0.1:8099") == "http://127.0.0.1:8099/v1/chat/completions"

    def test_trailing_slash_is_stripped_before_appending(self):
        assert decision._chat_url("http://127.0.0.1:8099/") == "http://127.0.0.1:8099/v1/chat/completions"

    def test_already_complete_url_is_used_as_is(self):
        assert decision._chat_url("http://127.0.0.1:8099/v1/chat/completions") == \
            "http://127.0.0.1:8099/v1/chat/completions"


class TestClassify:
    def test_returns_the_matching_candidate(self, monkeypatch):
        fake_client, calls = _fake_client("PASS")
        monkeypatch.setattr(decision.httpx, "AsyncClient", lambda *a, **kw: fake_client)

        result = asyncio.run(decision.classify(
            "some evidence", ["PASS", "CHALLENGE"], model="m", base_url="http://127.0.0.1:1"))

        assert result == "PASS"
        assert len(calls) == 1
        url, payload = calls[0]
        assert url == "http://127.0.0.1:1/v1/chat/completions"
        assert payload["model"] == "m"
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert "some evidence" in payload["messages"][1]["content"]
        assert "PASS" in payload["messages"][1]["content"]
        assert "CHALLENGE" in payload["messages"][1]["content"]

    def test_falls_back_to_reasoning_content_when_content_is_empty(self, monkeypatch):
        """Regression this directly fixes: diagnosed live against Intern-Decision-4B served
        via llama-server -- without chat_template_kwargs honored (or on a model that doesn't
        support it), the real answer can land in `reasoning_content` while `content` stays
        empty; classify() must still find it there instead of reporting no match."""
        calls = []

        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {
                    "content": "", "reasoning_content": "Thinking...\nFinal answer: PASS"}}]}

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, url, json=None):
                calls.append((url, json))
                return FakeResponse()

        monkeypatch.setattr(decision.httpx, "AsyncClient", lambda *a, **kw: FakeClient())

        result = asyncio.run(decision.classify(
            "evidence", ["PASS", "CHALLENGE"], model="m", base_url="http://x"))
        assert result == "PASS"

    def test_returns_first_listed_candidate_when_response_names_both(self, monkeypatch):
        # Diagnosed-by-design case: a response that (sloppily) mentions both
        # candidate words should resolve to whichever the CALLER listed
        # first, not an arbitrary string-search order -- lets a caller put
        # the more specific/surprising label first (see cli.tester.review's
        # own "FOUNDATIONAL VIOLATION" usage).
        fake_client, _ = _fake_client("this is FOUNDATIONAL VIOLATION, not an ORDINARY ISSUE")
        monkeypatch.setattr(decision.httpx, "AsyncClient", lambda *a, **kw: fake_client)

        result = asyncio.run(decision.classify(
            "evidence", ["FOUNDATIONAL VIOLATION", "ORDINARY ISSUE"], model="m", base_url="http://x"))
        assert result == "FOUNDATIONAL VIOLATION"

    def test_response_matching_neither_candidate_returns_none(self, monkeypatch):
        fake_client, _ = _fake_client("I cannot decide")
        monkeypatch.setattr(decision.httpx, "AsyncClient", lambda *a, **kw: fake_client)

        result = asyncio.run(decision.classify(
            "evidence", ["PASS", "CHALLENGE"], model="m", base_url="http://x"))
        assert result is None

    def test_http_failure_returns_none_rather_than_raising(self, monkeypatch):
        fake_client, _ = _fake_client("PASS", raises=True)
        monkeypatch.setattr(decision.httpx, "AsyncClient", lambda *a, **kw: fake_client)

        result = asyncio.run(decision.classify(
            "evidence", ["PASS", "CHALLENGE"], model="m", base_url="http://x"))
        assert result is None

    def test_client_construction_failure_returns_none_rather_than_raising(self, monkeypatch):
        def _boom(*a, **kw):
            raise RuntimeError("no server")
        monkeypatch.setattr(decision.httpx, "AsyncClient", _boom)

        result = asyncio.run(decision.classify(
            "evidence", ["PASS", "CHALLENGE"], model="m", base_url="http://x"))
        assert result is None

    def test_matching_is_case_insensitive(self, monkeypatch):
        fake_client, _ = _fake_client("pass.")
        monkeypatch.setattr(decision.httpx, "AsyncClient", lambda *a, **kw: fake_client)

        result = asyncio.run(decision.classify(
            "evidence", ["PASS", "CHALLENGE"], model="m", base_url="http://x"))
        assert result == "PASS"
