"""
Unit tests for cli.orchestrator's pure logic — JSON extraction (tolerating
markdown fences, since the discovery model sometimes wraps output despite
being told not to) and ticket validation (the groundedness guard that
rejects a hallucinated finding before it ever reaches the execution phase).

None of these need LM Studio — they test the deterministic parsing/
validation code around the one LLM call, same pattern as test_edit_file_tool.py
and test_new_guards.py.

Run with: python -m pytest tests/test_orchestrator.py -v
"""
import asyncio
import sys
sys.path.insert(0, ".")

import pytest

from cli import orchestrator
from cli.orchestrator import _extract_json_array, _validate_ticket, _ticket_task_text, Ticket, _py_compile_ok


class TestExtractJsonArray:
    def test_clean_json_array(self):
        result = _extract_json_array('[{"function": "f", "problem": "p", "suggested_approach": "a"}]')
        assert result == [{"function": "f", "problem": "p", "suggested_approach": "a"}]

    def test_json_wrapped_in_markdown_fence(self):
        text = '```json\n[{"function": "f", "problem": "p", "suggested_approach": "a"}]\n```'
        result = _extract_json_array(text)
        assert result == [{"function": "f", "problem": "p", "suggested_approach": "a"}]

    def test_json_wrapped_in_bare_fence(self):
        text = '```\n[{"function": "f", "problem": "p", "suggested_approach": "a"}]\n```'
        result = _extract_json_array(text)
        assert result == [{"function": "f", "problem": "p", "suggested_approach": "a"}]

    def test_json_with_surrounding_prose(self):
        text = 'Here are the issues I found:\n[{"function": "f", "problem": "p", "suggested_approach": "a"}]\nHope this helps!'
        result = _extract_json_array(text)
        assert result == [{"function": "f", "problem": "p", "suggested_approach": "a"}]

    def test_empty_string_returns_none(self):
        assert _extract_json_array("") is None

    def test_garbage_returns_none(self):
        assert _extract_json_array("I cannot help with that.") is None

    def test_empty_array_is_valid(self):
        assert _extract_json_array("[]") == []


class TestValidateTicket:
    FILE_CONTENT = "def real_func():\n    return 1\n\ndef other_func():\n    return 2\n"
    DEF_NAMES = {"real_func", "other_func"}

    def test_valid_ticket_accepted(self):
        raw = {"function": "real_func", "problem": "does X wrong", "suggested_approach": "do Y"}
        ticket = _validate_ticket(raw, "a.py", self.FILE_CONTENT, self.DEF_NAMES)
        assert ticket == Ticket(file="a.py", function="real_func",
                                 problem="does X wrong", suggested_approach="do Y")

    def test_hallucinated_function_rejected(self):
        """The core groundedness guard: a function that doesn't exist in the
        file must never become a real ticket."""
        raw = {"function": "made_up_function", "problem": "p", "suggested_approach": "a"}
        assert _validate_ticket(raw, "a.py", self.FILE_CONTENT, self.DEF_NAMES) is None

    def test_missing_function_key_rejected(self):
        raw = {"problem": "p", "suggested_approach": "a"}
        assert _validate_ticket(raw, "a.py", self.FILE_CONTENT, self.DEF_NAMES) is None

    def test_empty_function_name_rejected(self):
        raw = {"function": "", "problem": "p", "suggested_approach": "a"}
        assert _validate_ticket(raw, "a.py", self.FILE_CONTENT, self.DEF_NAMES) is None

    def test_empty_problem_rejected(self):
        raw = {"function": "real_func", "problem": "", "suggested_approach": "a"}
        assert _validate_ticket(raw, "a.py", self.FILE_CONTENT, self.DEF_NAMES) is None

    def test_non_dict_rejected(self):
        assert _validate_ticket("just a string", "a.py", self.FILE_CONTENT, self.DEF_NAMES) is None
        assert _validate_ticket(None, "a.py", self.FILE_CONTENT, self.DEF_NAMES) is None

    def test_wrong_types_rejected(self):
        raw = {"function": 123, "problem": "p", "suggested_approach": "a"}
        assert _validate_ticket(raw, "a.py", self.FILE_CONTENT, self.DEF_NAMES) is None

    def test_missing_suggested_approach_still_needs_string_type(self):
        # suggested_approach defaults to "" via .get() upstream in discover();
        # validate_ticket itself just needs it to be a string when present.
        raw = {"function": "real_func", "problem": "p", "suggested_approach": ""}
        ticket = _validate_ticket(raw, "a.py", self.FILE_CONTENT, self.DEF_NAMES)
        assert ticket is not None
        assert ticket.suggested_approach == ""

    def test_whitespace_trimmed(self):
        raw = {"function": "  real_func  ", "problem": "  p  ", "suggested_approach": "  a  "}
        ticket = _validate_ticket(raw, "a.py", self.FILE_CONTENT, self.DEF_NAMES)
        assert ticket.function == "real_func"
        assert ticket.problem == "p"
        assert ticket.suggested_approach == "a"


class TestTicketTaskText:
    def test_task_text_is_scoped_and_specific(self):
        ticket = Ticket(file="solution.py", function="is_positive",
                         problem="uses >= instead of >", suggested_approach="use strictly greater than")
        text = _ticket_task_text(ticket)
        assert "is_positive" in text
        assert "solution.py" in text
        assert "uses >= instead of >" in text
        assert "use strictly greater than" in text
        assert "Only change is_positive" in text
        assert "The file to edit is: solution.py" in text


class TestOrchestrateCrashIsolation:
    """Regression coverage for the live-smoke-test crash: one ticket's
    execution agent exhausting its retry budget (e.g. repeated LM Studio
    500s) used to raise out of orchestrate() uncaught and take down the
    whole CLI process. It must instead be recorded as a per-ticket error."""

    TWO_FUNC_FILE = "def alpha():\n    return 1\n\ndef beta():\n    return 2\n"

    @staticmethod
    def _fixed_tickets(*names):
        return [Ticket(file="mod.py", function=n, problem=f"{n} is broken",
                        suggested_approach=f"fix {n}") for n in names]

    def test_one_ticket_raising_does_not_crash_the_batch(self, tmp_path, monkeypatch):
        target = tmp_path / "mod.py"
        target.write_text(self.TWO_FUNC_FILE)

        tickets = self._fixed_tickets("alpha", "beta")

        async def fake_discover(*args, **kwargs):
            return tickets

        call_count = {"n": 0}

        async def fake_run(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("LM Studio returned 500 after exhausting retries")
            return "done"

        monkeypatch.setattr(orchestrator, "discover", fake_discover)
        monkeypatch.setattr(orchestrator.coding_agent, "run", fake_run)

        outcomes, summary = asyncio.run(orchestrator.orchestrate(
            "mod.py", tmp_path, codebase_ctx="", language="python",
            model="qwen2.5-coder-7b-instruct", max_tokens=100,
            max_rounds=5, context_budget=1000,
        ))

        assert len(outcomes) == 2
        assert outcomes[0].error is not None
        assert "LM Studio returned 500" in outcomes[0].error
        assert outcomes[0].file_changed is False
        assert outcomes[1].error is None
        assert outcomes[1].response == "done"
        assert "execution error" in summary
        assert call_count["n"] == 2  # the second ticket still ran

    def test_cancelled_error_still_propagates(self, tmp_path, monkeypatch):
        target = tmp_path / "mod.py"
        target.write_text(self.TWO_FUNC_FILE)

        async def fake_discover(*args, **kwargs):
            return self._fixed_tickets("alpha")

        async def fake_run(*args, **kwargs):
            raise asyncio.CancelledError()

        monkeypatch.setattr(orchestrator, "discover", fake_discover)
        monkeypatch.setattr(orchestrator.coding_agent, "run", fake_run)

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(orchestrator.orchestrate(
                "mod.py", tmp_path, codebase_ctx="", language="python",
                model="qwen2.5-coder-7b-instruct", max_tokens=100,
                max_rounds=5, context_budget=1000,
            ))


class TestPyCompileOk:
    """Belt-and-suspenders check found necessary via a live smoke test: an
    execution agent reported a ticket as successfully 'changed' while
    actually leaving the file with a broken indent — file_changed alone
    is not evidence the ticket left the file in a working state."""

    def test_valid_python_is_ok(self, tmp_path):
        f = tmp_path / "good.py"
        f.write_text("def f():\n    return 1\n")
        assert _py_compile_ok(f) is True

    def test_broken_python_is_not_ok(self, tmp_path):
        f = tmp_path / "bad.py"
        f.write_text("def f():\nreturn 1\n")  # missing indent
        assert _py_compile_ok(f) is False

    def test_non_python_file_is_always_ok(self, tmp_path):
        f = tmp_path / "notes.txt"
        f.write_text("this is not python at all {{{")
        assert _py_compile_ok(f) is True

    def test_missing_file_is_ok(self, tmp_path):
        assert _py_compile_ok(tmp_path / "does_not_exist.py") is True


class TestOrchestrateSyntaxErrorReporting:
    def test_ticket_that_breaks_syntax_is_flagged_in_summary(self, tmp_path, monkeypatch):
        target = tmp_path / "mod.py"
        target.write_text("def alpha():\n    return 1\n")

        async def fake_discover(*args, **kwargs):
            return [Ticket(file="mod.py", function="alpha", problem="p", suggested_approach="a")]

        async def fake_run(*args, **kwargs):
            target.write_text("def alpha():\nreturn 2\n")  # leaves it broken
            return "fixed it"

        monkeypatch.setattr(orchestrator, "discover", fake_discover)
        monkeypatch.setattr(orchestrator.coding_agent, "run", fake_run)

        outcomes, summary = asyncio.run(orchestrator.orchestrate(
            "mod.py", tmp_path, codebase_ctx="", language="python",
            model="qwen2.5-coder-7b-instruct", max_tokens=100,
            max_rounds=5, context_budget=1000,
        ))

        assert outcomes[0].syntax_ok is False
        assert outcomes[0].file_changed is True
        assert outcomes[0].error is None
        assert "SYNTAX ERROR" in summary

    def test_ticket_that_stays_valid_is_not_flagged(self, tmp_path, monkeypatch):
        target = tmp_path / "mod.py"
        target.write_text("def alpha():\n    return 1\n")

        async def fake_discover(*args, **kwargs):
            return [Ticket(file="mod.py", function="alpha", problem="p", suggested_approach="a")]

        async def fake_run(*args, **kwargs):
            target.write_text("def alpha():\n    return 2\n")
            return "fixed it"

        monkeypatch.setattr(orchestrator, "discover", fake_discover)
        monkeypatch.setattr(orchestrator.coding_agent, "run", fake_run)

        outcomes, summary = asyncio.run(orchestrator.orchestrate(
            "mod.py", tmp_path, codebase_ctx="", language="python",
            model="qwen2.5-coder-7b-instruct", max_tokens=100,
            max_rounds=5, context_budget=1000,
        ))

        assert outcomes[0].syntax_ok is True
        assert "SYNTAX ERROR" not in summary
        assert "✓ changed" in summary
