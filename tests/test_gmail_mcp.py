"""
Gmail MCP integration tests.
Requires the MCP servers to be reachable (runs real API calls via @mcp-z/mcp-gmail).
Run with: python -m pytest tests/test_gmail_mcp.py -v
Or directly: python tests/test_gmail_mcp.py
"""
import sys, json, re, time
sys.path.insert(0, '.')

import pytest
from mcp_manager import MCPManager

# ---------------------------------------------------------------------------
# Shared fixture — one MCP manager for the whole session
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mcp():
    m = MCPManager()
    m.start_all()
    yield m


def _ok(result: str) -> bool:
    """True when the MCP call returned a non-error response."""
    for prefix in ("Tool error", "MCP call failed", "Unknown tool"):
        if result.startswith(prefix):
            return False
    return "Quota exceeded" not in result


def _call(mcp: MCPManager, tool: str, args: dict, *, retries: int = 1, pause: int = 60) -> str:
    """Call a tool, retrying once on quota errors after `pause` seconds."""
    result = mcp.call_tool(tool, args)
    for _ in range(retries):
        if "Quota exceeded" not in result:
            break
        time.sleep(pause)
        result = mcp.call_tool(tool, args)
    return result


def _first_id(raw: str) -> str | None:
    """Extract the first message ID from a search result string."""
    try:
        items = json.loads(raw).get("items", [])
        if items:
            return items[0].get("id")
    except Exception:
        pass
    m = re.search(r'"id"\s*:\s*"([a-f0-9]{16,})"', raw)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGmailMCP:

    def test_search_inbox_recent(self, mcp):
        r = _call(mcp, "gmail__message_search",
                  {"query": {"rawGmailQuery": "in:inbox newer_than:30d"}, "maxResults": 5})
        assert _ok(r), f"search_inbox_recent failed: {r[:300]}"
        assert '"type":"success"' in r

    def test_search_unread(self, mcp):
        r = _call(mcp, "gmail__message_search",
                  {"query": {"rawGmailQuery": "is:unread"}, "maxResults": 5})
        assert _ok(r), f"search_unread failed: {r[:300]}"
        assert '"type":"success"' in r

    def test_search_has_attachment(self, mcp):
        r = _call(mcp, "gmail__message_search",
                  {"query": {"rawGmailQuery": "has:attachment"}, "maxResults": 5})
        assert _ok(r), f"search_attachments failed: {r[:300]}"
        assert '"type":"success"' in r

    def test_search_sent(self, mcp):
        r = _call(mcp, "gmail__message_search",
                  {"query": {"rawGmailQuery": "in:sent"}, "maxResults": 3})
        assert _ok(r), f"search_sent failed: {r[:300]}"
        assert '"type":"success"' in r

    def test_search_by_subject(self, mcp):
        r = _call(mcp, "gmail__message_search",
                  {"query": {"rawGmailQuery": "subject:invitation"}, "maxResults": 3})
        assert _ok(r), f"search_subject failed: {r[:300]}"
        assert '"type":"success"' in r

    def test_get_message(self, mcp):
        # Fetch a recent message ID first
        raw = _call(mcp, "gmail__message_search",
                    {"query": {"rawGmailQuery": "in:inbox newer_than:30d"}, "maxResults": 1})
        msg_id = _first_id(raw)
        assert msg_id, f"Could not extract a message ID from inbox search: {raw[:300]}"

        r = _call(mcp, "gmail__message_get", {"id": msg_id})
        assert _ok(r), f"get_message failed: {r[:300]}"
        assert '"type":"success"' in r
        assert msg_id in r

    def test_get_message_with_fields(self, mcp):
        raw = _call(mcp, "gmail__message_search",
                    {"query": {"rawGmailQuery": "in:inbox newer_than:30d"}, "maxResults": 1})
        msg_id = _first_id(raw)
        assert msg_id, "Could not extract a message ID"

        # fields must pass through _fix_args as a valid string parameter
        r = _call(mcp, "gmail__message_get",
                  {"id": msg_id, "fields": "id,snippet,payload/headers"})
        assert _ok(r), f"get_message_fields failed: {r[:300]}"
        assert '"type":"success"' in r
        assert "snippet" in r

    def test_list_labels(self, mcp):
        r = _call(mcp, "gmail__labels_list", {})
        assert _ok(r), f"list_labels failed: {r[:300]}"
        assert '"type":"success"' in r
        assert '"name"' in r

    def test_fix_args_maxresults_in_query(self, mcp):
        """Model sometimes nests maxResults inside query — _fix_args must hoist it."""
        from agent import _fix_args
        args = {"query": {"rawGmailQuery": "in:inbox", "maxResults": 5}}
        fixed = _fix_args("gmail__message_search", args)
        assert fixed["maxResults"] == 5
        assert "maxResults" not in fixed["query"]

    def test_fix_args_fields_in_query_stripped(self, mcp):
        """fields inside query is invalid and must be removed."""
        from agent import _fix_args
        args = {"query": {"rawGmailQuery": "in:inbox", "fields": ["id", "snippet"]}}
        fixed = _fix_args("gmail__message_search", args)
        assert "fields" not in fixed["query"]

    def test_fix_args_fields_string_preserved(self, mcp):
        """fields as a top-level comma-separated string is valid and must NOT be stripped."""
        from agent import _fix_args
        args = {"id": "abc123", "fields": "id,snippet,payload/headers"}
        fixed = _fix_args("gmail__message_get", args)
        assert fixed.get("fields") == "id,snippet,payload/headers"

    def test_fix_args_fields_list_coerced_to_string(self, mcp):
        """Model sometimes passes fields as a list — must be joined to comma-separated string."""
        from agent import _fix_args
        args = {"id": "abc123", "fields": ["subject", "body", "date"]}
        fixed = _fix_args("gmail__message_get", args)
        assert fixed.get("fields") == "subject,body,date"

    def test_fix_args_fields_list_coerced_message_search(self, mcp):
        """Same coercion for message_search top-level fields."""
        from agent import _fix_args
        args = {"query": {"rawGmailQuery": "in:inbox"}, "fields": ["id", "snippet"]}
        fixed = _fix_args("gmail__message_search", args)
        assert fixed.get("fields") == "id,snippet"

    def test_fix_args_messageid_renamed(self, mcp):
        """Model sometimes uses messageId instead of id."""
        from agent import _fix_args
        args = {"messageId": "abc123def456"}
        fixed = _fix_args("gmail__message_get", args)
        assert fixed["id"] == "abc123def456"
        assert "messageId" not in fixed

    def test_fix_args_id_unwrap_dict(self, mcp):
        """Model sometimes wraps id in a dict — must be unwrapped."""
        from agent import _fix_args
        args = {"id": {"id": "abc123def456"}}
        fixed = _fix_args("gmail__message_get", args)
        assert fixed["id"] == "abc123def456"


# ---------------------------------------------------------------------------
# Standalone runner (no pytest required)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    m = MCPManager()
    m.start_all()

    suite = TestGmailMCP()
    passed, failed = [], []

    for name in [n for n in dir(suite) if n.startswith("test_")]:
        print(f"--- {name} ---")
        try:
            getattr(suite, name)(m)
            print(f"  PASS\n")
            passed.append(name)
        except AssertionError as e:
            print(f"  FAIL: {e}\n")
            failed.append(name)
        except Exception as e:
            print(f"  ERROR: {e}\n")
            failed.append(name)
        time.sleep(2)

    print("=" * 40)
    print(f"PASSED: {len(passed)}  FAILED: {len(failed)}")
    if failed:
        print("Failed tests:", failed)
        sys.exit(1)
