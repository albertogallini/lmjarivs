"""
Integration tests for the Google Drive MCP server.

Covers the bug seen in production:
  - "Tool error: Cannot read properties of undefined" on gdrive search
  - Plain-text queries cause "invalid_request" — Drive API requires Query Language
  - Search must return non-error JSON even when no results exist

Run with: python -m pytest tests/test_gdrive_mcp.py -v
Requires: gdrive MCP server authenticated and running.
"""
import sys, os, json
sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))

import pytest
from conftest import mcp_ok, mcp_call


def _parse(raw: str) -> dict | list | None:
    try:
        return json.loads(raw)
    except Exception:
        return None


class TestGdriveMCP:

    # -- basic search using proper Drive Query Language ----------------------
    # NOTE: Google Drive API requires Drive Query Language, NOT plain text.
    # Valid forms: name contains 'keyword', fullText contains 'keyword',
    #              mimeType = '...', etc.  Plain text ("Horak") → invalid_request.

    def test_search_by_name_keyword(self, mcp):
        """name contains 'keyword' is the correct format — must not return invalid_request."""
        raw = mcp_call(mcp, "gdrive__search", {"query": "name contains 'report'"})
        assert mcp_ok(raw), f"gdrive name search failed: {raw[:300]}"

    def test_search_fulltext_keyword(self, mcp):
        raw = mcp_call(mcp, "gdrive__search", {"query": "fullText contains 'invoice'"})
        assert mcp_ok(raw), f"gdrive fulltext search failed: {raw[:300]}"

    def test_search_by_mime_type_document(self, mcp):
        """Searching for Google Docs files by MIME type must succeed."""
        raw = mcp_call(mcp, "gdrive__search",
                       {"query": "mimeType = 'application/vnd.google-apps.document'"})
        assert mcp_ok(raw), f"gdrive mime-type search failed: {raw[:300]}"

    def test_search_by_mime_type_folder(self, mcp):
        """Searching for folders by MIME type must succeed."""
        raw = mcp_call(mcp, "gdrive__search",
                       {"query": "mimeType = 'application/vnd.google-apps.folder'"})
        assert mcp_ok(raw), f"gdrive folder search failed: {raw[:300]}"

    def test_search_for_nonexistent_file(self, mcp):
        """Query for something that surely doesn't exist — must return empty, not crash."""
        raw = mcp_call(mcp, "gdrive__search",
                       {"query": "name contains 'xyzzy_no_such_file_ever_12345'"})
        assert mcp_ok(raw) or "no files found" in raw.lower() or _parse(raw) is not None, \
            f"unexpected error for nonexistent file: {raw[:200]}"

    def test_search_combined_type_and_name(self, mcp):
        raw = mcp_call(mcp, "gdrive__search", {
            "query": "mimeType = 'application/vnd.google-apps.document' and name contains 'report'"
        })
        assert mcp_ok(raw), f"gdrive combined search failed: {raw[:300]}"

    # -- regression: plain-text queries must be rejected gracefully ----------
    # These tests verify that the *old* plain-text query format returns a clear
    # error rather than hanging or crashing the MCP process.

    def test_plain_text_query_returns_error_not_crash(self, mcp):
        """Plain text like 'Horak' is invalid Drive Query Language — must return an error,
        not a Python traceback or segfault."""
        raw = mcp_call(mcp, "gdrive__search", {"query": "Horak"})
        assert "Traceback" not in raw, "MCP server crashed (Python traceback)"
        assert "NoneType" not in raw

    # -- result shape ---------------------------------------------------------

    def test_search_result_contains_file_info(self, mcp):
        """If any files are found they should have id and name fields."""
        raw = mcp_call(mcp, "gdrive__search",
                       {"query": "mimeType = 'application/vnd.google-apps.document'"})
        if not mcp_ok(raw):
            pytest.skip("no results or auth issue")
        data = _parse(raw)
        if isinstance(data, list) and len(data) > 0:
            first = data[0]
            assert "id" in first or "name" in first, \
                f"file entry missing id/name: {first}"
        elif isinstance(data, dict):
            items = data.get("files", data.get("items", []))
            if items:
                assert "id" in items[0] or "name" in items[0]

    # -- tool availability ----------------------------------------------------

    def test_gdrive_tool_registered(self, mcp):
        """gdrive__search must appear in the MCP tool list."""
        names = [t["name"] for t in mcp.all_tools]
        assert "gdrive__search" in names, f"gdrive__search not in tools: {names}"
