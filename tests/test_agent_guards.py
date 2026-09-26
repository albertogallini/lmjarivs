"""
Unit tests for agent-side guards introduced to fix real bugs:
  - _sanitize_gmail_query  : clamp hallucinated dates (e.g. 2026/15/37)
  - _fix_args              : normalise model mistakes in gmail tool args
  - error message fallback : str(e) is empty → use exception class name

Run with: python -m pytest tests/test_agent_guards.py -v
"""
import sys
sys.path.insert(0, ".")

import pytest
from datetime import date
from agent import _fix_args, _sanitize_gmail_query


# ── _sanitize_gmail_query ─────────────────────────────────────────────────────

class TestSanitizeGmailQuery:
    def test_valid_date_unchanged(self):
        q = "from:me after:2026/01/01"
        assert _sanitize_gmail_query(q) == q

    def test_invalid_month_clamped(self):
        # month 15 is invalid → clamped; the resulting date may be further
        # clamped to today if it falls in the future
        result = _sanitize_gmail_query("after:2026/15/01")
        assert "/15/" not in result, f"month 15 not removed: {result}"
        assert "after:" in result

    def test_invalid_day_clamped(self):
        # day 37 → clamped to at most end of month
        result = _sanitize_gmail_query("after:2026/01/37")
        # should be a valid date string, not /37
        assert "/37" not in result

    def test_future_date_clamped_to_today(self):
        # a date far in the future must be pulled back
        result = _sanitize_gmail_query("after:2099/12/31")
        today_str = date.today().strftime("%Y/%m/%d")
        assert today_str in result

    def test_hallucinated_date_2026_15_37(self):
        # the exact date the model produced in production
        result = _sanitize_gmail_query("after:2026/15/37 before:2026/15/37")
        assert "/15/" not in result
        assert "/37" not in result

    def test_before_and_after_both_fixed(self):
        result = _sanitize_gmail_query(
            "after:2030/20/50 before:2030/25/99 subject:invoice"
        )
        assert "/20/" not in result
        assert "/50" not in result
        assert "subject:invoice" in result

    def test_no_date_filter_untouched(self):
        q = "from:alice@example.com subject:budget"
        assert _sanitize_gmail_query(q) == q


# ── _fix_args for gmail__message_search ──────────────────────────────────────

class TestFixArgsMessageSearch:
    def test_maxresults_hoisted_from_query(self):
        args = {"query": {"rawGmailQuery": "from:me", "maxResults": 20}}
        out = _fix_args("gmail__message_search", args)
        assert out["maxResults"] == 20
        assert "maxResults" not in out["query"]

    def test_fields_inside_query_dropped(self):
        args = {"query": {"rawGmailQuery": "in:inbox", "fields": "id,threadId"}}
        out = _fix_args("gmail__message_search", args)
        assert "fields" not in out["query"]

    def test_fields_string_preserved_at_top(self):
        args = {"query": {"rawGmailQuery": "is:unread"}, "fields": "id,threadId,snippet"}
        out = _fix_args("gmail__message_search", args)
        assert out.get("fields") == "id,threadId,snippet"

    def test_fields_list_coerced_to_string(self):
        args = {"query": {"rawGmailQuery": "in:sent"}, "fields": ["id", "threadId"]}
        out = _fix_args("gmail__message_search", args)
        assert out["fields"] == "id,threadId"

    def test_rawgmailquery_at_top_level_hoisted(self):
        args = {"rawGmailQuery": "from:boss@corp.com", "maxResults": 5}
        out = _fix_args("gmail__message_search", args)
        assert "query" in out
        assert out["query"]["rawGmailQuery"] == "from:boss@corp.com"
        assert "rawGmailQuery" not in out

    def test_unknown_keys_stripped(self):
        args = {"query": {"rawGmailQuery": "in:inbox"}, "bogusKey": "x", "another": 1}
        out = _fix_args("gmail__message_search", args)
        assert "bogusKey" not in out
        assert "another" not in out

    def test_date_sanitized_inside_fix_args(self):
        args = {"query": {"rawGmailQuery": "after:2026/15/37"}}
        out = _fix_args("gmail__message_search", args)
        assert "/15/" not in out["query"]["rawGmailQuery"]


# ── _fix_args for gmail__message_get ─────────────────────────────────────────

class TestFixArgsMessageGet:
    def test_messageid_renamed_to_id(self):
        args = {"messageId": "abc123def456"}
        out = _fix_args("gmail__message_get", args)
        assert out["id"] == "abc123def456"
        assert "messageId" not in out

    def test_id_unwrapped_from_dict(self):
        args = {"id": {"id": "abc123def456", "threadId": "thread1"}}
        out = _fix_args("gmail__message_get", args)
        assert out["id"] == "abc123def456"

    def test_fields_list_coerced_to_string(self):
        args = {"id": "abc123", "fields": ["id", "payload", "snippet"]}
        out = _fix_args("gmail__message_get", args)
        assert out["fields"] == "id,payload,snippet"

    def test_unknown_keys_stripped(self):
        args = {"id": "abc123", "rawGmailQuery": "from:me", "maxResults": 10}
        out = _fix_args("gmail__message_get", args)
        assert "rawGmailQuery" not in out
        assert "maxResults" not in out
        assert out["id"] == "abc123"


# ── error message fallback ────────────────────────────────────────────────────

class TestErrorMessageFallback:
    """
    Bug: str(httpx.ReadTimeout()) returns "" so the frontend showed bare "⚠ Error:".
    Fix in main.py: msg = str(e).strip() or type(e).__name__
    This test mirrors that logic.
    """
    def _enrich(self, exc: Exception) -> str:
        return str(exc).strip() or type(exc).__name__

    def test_empty_exception_gets_class_name(self):
        class ReadTimeout(Exception):
            pass
        assert self._enrich(ReadTimeout()) == "ReadTimeout"

    def test_non_empty_exception_uses_message(self):
        assert self._enrich(ValueError("bad value")) == "bad value"

    def test_whitespace_only_gets_class_name(self):
        e = RuntimeError("   ")
        assert self._enrich(e) == "RuntimeError"

    def test_real_exception_message_preserved(self):
        e = ConnectionRefusedError("LM Studio not running on port 1234")
        assert "LM Studio" in self._enrich(e)
