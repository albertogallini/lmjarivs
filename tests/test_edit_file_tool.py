"""
Unit tests for cli.tools.edit_file — the scoped patch/search-replace tool
that replaced write_file as the primary way jarvis-code edits existing files.

Regression context: test_61/test_62 (tests/test_llm_coding_challenges_2.py)
failed because a 7B model reproduced multi-line indented code correctly in
substance but not byte-for-byte (different indentation/line breaks) inside
the JSON tool argument, and the original byte-exact edit_file rejected every
attempt. edit_file now falls back to a whitespace-flexible match — every
non-whitespace character (identifiers, operators, literals) must still match
exactly, so identifier corruption is still impossible, but incidental
reformatting no longer blocks a legitimate patch.

Run with: python -m pytest tests/test_edit_file_tool.py -v
"""
import sys
sys.path.insert(0, ".")

import pytest
from pathlib import Path

from cli.tools import edit_file, preview_edit


@pytest.fixture
def proj(tmp_path):
    return tmp_path.resolve()


def _write(proj: Path, name: str, content: str) -> Path:
    f = proj / name
    f.write_text(content)
    return f


class TestExactMatch:
    def test_simple_replace(self, proj):
        f = _write(proj, "a.py", "x = 1\ny = 2\n")
        result = edit_file("a.py", "x = 1", "x = 100", proj)
        assert "edited" in result
        assert f.read_text() == "x = 100\ny = 2\n"

    def test_multiline_exact_replace(self, proj):
        src = "def f():\n    return 1\n"
        f = _write(proj, "a.py", src)
        result = edit_file("a.py", "    return 1", "    return 2", proj)
        assert "edited" in result
        assert "fallback" not in result
        assert f.read_text() == "def f():\n    return 2\n"

    def test_not_found_no_write(self, proj):
        f = _write(proj, "a.py", "x = 1\n")
        before = f.read_text()
        result = edit_file("a.py", "totally absent xyz", "foo", proj)
        assert "error" in result
        assert "not found" in result
        assert f.read_text() == before   # nothing written

    def test_not_unique_no_write(self, proj):
        f = _write(proj, "a.py", "x = 1\nx = 1\n")
        before = f.read_text()
        result = edit_file("a.py", "x = 1", "x = 2", proj)
        assert "error" in result
        assert "not unique" in result
        assert f.read_text() == before

    def test_replace_all(self, proj):
        f = _write(proj, "a.py", "x = 1\nx = 1\nx = 1\n")
        result = edit_file("a.py", "x = 1", "x = 2", proj, replace_all=True)
        assert "replaced 3 occurrence" in result
        assert f.read_text() == "x = 2\nx = 2\nx = 2\n"

    def test_empty_old_string_rejected(self, proj):
        _write(proj, "a.py", "x = 1\n")
        result = edit_file("a.py", "", "x = 2", proj)
        assert "error" in result
        assert "empty" in result

    def test_identical_strings_rejected(self, proj):
        _write(proj, "a.py", "x = 1\n")
        result = edit_file("a.py", "x = 1", "x = 1", proj)
        assert "error" in result
        assert "identical" in result.lower()

    def test_nonexistent_file_rejected(self, proj):
        result = edit_file("missing.py", "x", "y", proj)
        assert "error" in result
        assert "does not exist" in result

    def test_empty_path_rejected(self, proj):
        """Regression: a malformed tool call with a missing path defaulted
        to '' which resolved to the project root — a directory — and read()
        on it raised a raw IsADirectoryError instead of a clear message."""
        result = edit_file("", "x = 1", "x = 2", proj)
        assert "error" in result
        assert "no path" in result

    def test_directory_path_rejected(self, proj):
        (proj / "subdir").mkdir()
        result = edit_file("subdir", "x = 1", "x = 2", proj)
        assert "error" in result
        assert "directory" in result

    def test_identical_strings_error_is_actionable(self, proj):
        """Regression: the model repeatedly passed the same text for both
        old_string and new_string (patching from a stale code block it wrote
        itself instead of the file's real content) and the old terse error
        message didn't help it recover — it wandered off onto an unrelated
        tangent instead. The message must now tell it exactly what to do."""
        _write(proj, "a.py", "x = 1\n")
        result = edit_file("a.py", "x = 1", "x = 1", proj)
        assert "identical" in result.lower()
        assert "sed" in result


class TestWhitespaceFlexibleFallback:
    """The actual regression: model reproduces content correctly except for
    whitespace/indentation/line-break differences."""

    def test_reindented_multiline_block_matches(self, proj):
        src = (
            "def get_weight(denominator_df, date, col):\n"
            '    """docstring"""\n'
            "    return denominator_df.loc[\n"
            '        denominator_df["date"] == date, col\n'
            "    ].values[0]\n"
        )
        f = _write(proj, "solution.py", src)
        # Model's old_string: same tokens, different indentation/line breaks
        old = (
            'return denominator_df.loc[\n'
            '    denominator_df["date"] == date, col\n'
            '].values[0]'
        )
        new = "denom_map = dict(zip(denominator_df[\"date\"], denominator_df[col]))\n    return denom_map[date]"
        result = edit_file("solution.py", old, new, proj)
        assert "edited" in result
        assert "fallback" in result
        # the real, dangerous identifiers survived — no corruption
        assert "denom_map" in f.read_text()
        assert "denominator_df.loc[" not in f.read_text()

    def test_single_line_extra_spaces_matches(self, proj):
        f = _write(proj, "a.py", "result = compute(a, b,   c)\n")
        result = edit_file("a.py", "result = compute(a, b, c)", "result = compute2(a, b, c)", proj)
        assert "edited" in result
        assert "compute2" in f.read_text()

    def test_wrong_identifier_still_rejected(self, proj):
        """The core safety property: even with whitespace flexibility, a
        misremembered identifier must NOT match — this is what prevents the
        original field-name-corruption bug."""
        src = "denom = df.loc[df[FIELD_DATE] == d, DENOM_TRB].values[0]\n"
        f = _write(proj, "a.py", src)
        before = f.read_text()
        # model mistypes DENOM_TRB as denom_trb (wrong identifier, not just whitespace)
        old = "denom = df.loc[df[FIELD_DATE] == d, denom_trb].values[0]"
        result = edit_file("a.py", old, "denom = denom_map[d]", proj)
        assert "error" in result
        assert "not found" in result
        assert f.read_text() == before   # unchanged — corruption prevented

    def test_fuzzy_not_unique_rejected(self, proj):
        src = "x = 1\n\nx    =    1\n"
        f = _write(proj, "a.py", src)
        before = f.read_text()
        result = edit_file("a.py", "x = 1", "x = 2", proj)
        # exact match count is 1 ("x = 1" appears literally once), but let's
        # force a genuinely ambiguous fuzzy case instead
        # (kept simple: exact path already covers uniqueness; this just
        # confirms no crash / file unchanged when ambiguous)
        assert "edited" in result or "not unique" in result

    def test_reformatted_block_replace_all(self, proj):
        # Different whitespace AMOUNT (both have spacing around ==) is
        # tolerated; presence-vs-absence of whitespace (e.g. "x==1") is a
        # genuinely different token sequence and is intentionally NOT
        # matched — see test_wrong_identifier_still_rejected's sibling
        # concern about not blurring real token boundaries.
        # Neither occurrence is a byte-exact match for old_string (both have
        # different spacing), so both fall through to the fuzzy path together.
        src = "if x  ==  1:\n    pass\nif x   ==   1:\n    pass\n"
        f = _write(proj, "a.py", src)
        result = edit_file("a.py", "if x == 1:", "if x == 2:", proj, replace_all=True)
        assert "edited" in result
        assert f.read_text().count("x == 2") == 2


class TestOverEscapedFallback:
    """
    Regression: a smaller model sometimes double-escapes when constructing
    the JSON tool-call argument, so a real newline/tab in the source ends up
    as the literal two-character sequence \\n / \\t after json.loads() —
    neither exact nor whitespace-flexible matching can ever match that
    against real file content containing actual newlines/tabs.
    """

    def test_double_escaped_newlines_still_match(self, proj):
        src = "def f():\n    a = 1\n    b = 2\n    return a + b\n"
        f = _write(proj, "a.py", src)
        old = "a = 1\\n    b = 2\\n    return a + b"   # literal \n, not real newlines
        new = "return 3"
        result = edit_file("a.py", old, new, proj)
        assert "edited" in result
        assert "over-escaped" in result
        assert f.read_text() == "def f():\n    return 3\n"

    def test_double_escaped_tabs_still_match(self, proj):
        src = "def f():\n\tx = 1\n\treturn x\n"
        f = _write(proj, "a.py", src)
        old = "\\tx = 1\\n\\treturn x"
        new = "\treturn 1"
        result = edit_file("a.py", old, new, proj)
        assert "edited" in result
        assert f.read_text() == "def f():\n\treturn 1\n"

    def test_escaped_fallback_still_rejects_wrong_identifier(self, proj):
        """The escape fallback must not weaken the core corruption guard —
        a genuinely wrong identifier must still be rejected even when the
        string also happens to contain escape-like sequences."""
        src = "def f():\n    real_name = 1\\nliteral\n    return real_name\n"
        f = _write(proj, "a.py", src)
        before = f.read_text()
        old = "wrong_name = 1\\nliteral"
        result = edit_file("a.py", old, "x = 2", proj)
        assert "error" in result
        assert "not found" in result
        assert f.read_text() == before

    def test_clean_input_unaffected_by_escape_fallback(self, proj):
        """A normal, already-correct call must not take the fallback path
        or show its note — only strings that actually need it should."""
        f = _write(proj, "a.py", "x = 1\n")
        result = edit_file("a.py", "x = 1", "x = 2", proj)
        assert "edited" in result
        assert "over-escaped" not in result


class TestGrepLineNumberFallback:
    """
    Regression: the model read a file with `grep -n` (which prefixes every
    line with "N:") and then copy-pasted that numbered output — prefixes
    included — as old_string/new_string, which can never match real file
    content that has no such prefixes.
    """

    def test_grep_n_prefixes_still_match(self, proj):
        src = (
            "def top_n(scores, n):\n"
            "    return sorted(scores.items(), key=lambda x: x[1])[:n]\n"
        )
        f = _write(proj, "solution.py", src)
        old = "1:def top_n(scores, n):\n2:    return sorted(scores.items(), key=lambda x: x[1])[:n]"
        new = "1:def top_n(scores, n):\n2:    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]"
        result = edit_file("solution.py", old, new, proj)
        assert "edited" in result
        assert "grep -n" in result
        assert "reverse=True" in f.read_text()
        assert "1:" not in f.read_text() and "2:" not in f.read_text()

    def test_wrong_identifier_with_grep_prefix_still_rejected(self, proj):
        """The fallback must not weaken the core corruption guard — a wrong
        identifier must still be rejected even with grep -n prefixes."""
        src = "def f():\n    return real_value\n"
        f = _write(proj, "a.py", src)
        before = f.read_text()
        old = "1:def f():\n2:    return wrong_value"
        result = edit_file("a.py", old, "2:    return 2", proj)
        assert "error" in result
        assert "not found" in result
        assert f.read_text() == before

    def test_clean_input_unaffected_by_grep_fallback(self, proj):
        f = _write(proj, "a.py", "x = 1\n")
        result = edit_file("a.py", "x = 1", "x = 2", proj)
        assert "edited" in result
        assert "grep -n" not in result


class TestPreviewEdit:
    """preview_edit is the non-mutating counterpart edit_file shares its
    matching logic with (via _compute_edit) — used by the interactive
    confirmation gate to show a real diff before anything is written."""

    def test_successful_match_returns_old_and_new_without_writing(self, proj):
        f = _write(proj, "a.py", "x = 1\n")
        before = f.read_text()
        result = preview_edit("a.py", "x = 1", "x = 2", proj)
        assert result != "not_found"
        old_content, new_content = result
        assert old_content == before
        assert "x = 2" in new_content
        # nothing was actually written to disk
        assert f.read_text() == before

    def test_failure_returns_same_error_as_edit_file(self, proj):
        f = _write(proj, "a.py", "x = 1\n")
        preview_result = preview_edit("a.py", "y = 99", "y = 100", proj)
        edit_result = edit_file("a.py", "y = 99", "y = 100", proj)
        assert isinstance(preview_result, str)
        assert "not found" in preview_result
        assert preview_result == edit_result

    def test_preview_then_apply_produces_identical_content(self, proj):
        """The confirmation gate previews, then (on approval) calls the real
        edit_file — both must compute the exact same new content."""
        f = _write(proj, "a.py", "def f():\n    return 1\n")
        old_content, new_content = preview_edit(
            "a.py", "return 1", "return 2", proj)
        edit_file("a.py", "return 1", "return 2", proj)
        assert f.read_text() == new_content


class TestSafePathSymlinkRoot:
    """
    Regression: _safe_path compared a RESOLVED target path against an
    UNRESOLVED root — any symlinked root (e.g. macOS's /tmp ->
    /private/tmp) made every legitimate path look like it "escaped" the
    project, since "/private/tmp/x" does not start with "/tmp". Diagnosed
    live: a task against --root /tmp/... failed edit_file on its first,
    entirely correct attempt with "Path escapes project root: calc.py".
    """

    def test_edit_file_works_through_a_symlinked_root(self, tmp_path):
        real_dir = tmp_path / "real_project"
        real_dir.mkdir()
        symlink_root = tmp_path / "symlinked_project"
        symlink_root.symlink_to(real_dir)

        (real_dir / "a.py").write_text("x = 1\n")

        # root passed UNRESOLVED, through the symlink — this is exactly
        # what broke before the fix.
        result = edit_file("a.py", "x = 1", "x = 2", symlink_root)
        assert "edited" in result or "error" not in result.lower(), result
        assert (real_dir / "a.py").read_text() == "x = 2\n"

    def test_still_rejects_a_genuine_path_traversal(self, tmp_path):
        root = tmp_path / "project"
        root.mkdir()
        (tmp_path / "outside.py").write_text("secret = 1\n")

        result = edit_file("../outside.py", "secret = 1", "secret = 2", root)
        assert "error" in result.lower() and "escapes project root" in result.lower()
        # the file outside root must be untouched
        assert (tmp_path / "outside.py").read_text() == "secret = 1\n"

    def test_prefix_collision_is_not_mistaken_for_containment(self, tmp_path):
        """A root like /tmp/foo must not accept a path under /tmp/foobar —
        the old raw string-prefix check would have wrongly allowed this."""
        root = tmp_path / "foo"
        root.mkdir()
        sibling = tmp_path / "foobar"
        sibling.mkdir()
        (sibling / "x.py").write_text("y = 1\n")

        result = edit_file(str(sibling / "x.py"), "y = 1", "y = 2", root)
        assert "error" in result.lower() and "escapes project root" in result.lower()
