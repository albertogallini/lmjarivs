"""
Unit tests for the degenerate-repetition guard introduced after a real bug:
the local model, when asked to list Google Drive root folders, went into a
runaway loop fabricating hundreds of non-existent "Gian 1".."Gian 623" rows
with invalid links, only recovering (with a fabricated link) at the very end.

_detect_repetition_loop / _guard_repetition catch and truncate that pattern
before it reaches the user, regardless of why the model degenerated.

Run with: python -m pytest tests/test_repetition_guard.py -v
"""
import sys
sys.path.insert(0, ".")

from agent import _detect_repetition_loop, _guard_repetition


# ── _detect_repetition_loop ───────────────────────────────────────────────────

class TestDetectRepetitionLoop:
    def test_clean_short_list_not_flagged(self):
        text = (
            "1. **ALASSIO 2026**\n   - [Open Folder](https://drive.google.com/drive/folders/abc)\n\n"
            "2. **Benedetta**\n   - [Open Folder](https://drive.google.com/drive/folders/def)\n\n"
            "3. **bill insurance**\n   - [Open Folder](https://drive.google.com/drive/folders/ghi)\n"
        )
        assert _detect_repetition_loop(text) is None

    def test_actual_gian_bug_pattern_detected(self):
        rows = "\n".join(f"| Gian {i} | Open Folder |" for i in range(1, 30))
        idx = _detect_repetition_loop(rows)
        assert idx is not None
        assert idx == 0  # the loop starts at the very first repeated row

    def test_loop_detected_after_legitimate_prefix(self):
        prefix = "| ALASSIO 2026 | Open Folder |\n| Benedetta | Open Folder |\n"
        loop = "\n".join(f"| Gian {i} | Open Folder |" for i in range(1, 20))
        text = prefix + loop
        idx = _detect_repetition_loop(text)
        assert idx is not None
        assert idx == len(prefix)

    def test_few_repeats_below_threshold_not_flagged(self):
        # Only 3 repeats of the same template — legitimately could be a short
        # real list (e.g. three actual "Report N" files) so must not trigger.
        text = "\n".join(f"| Report {i} | file |" for i in range(1, 4))
        assert _detect_repetition_loop(text, min_repeats=5) is None

    def test_exact_min_repeats_threshold(self):
        text = "\n".join(f"| Gian {i} | Open Folder |" for i in range(1, 6))  # 5 lines
        assert _detect_repetition_loop(text, min_repeats=5) is not None

    def test_varied_real_content_not_flagged(self):
        text = (
            "Here are your files:\n"
            "- report_2025.pdf\n"
            "- budget_plan.xlsx\n"
            "- family_photos folder\n"
            "- tax_documents folder\n"
            "- vacation_planning.docx\n"
        )
        assert _detect_repetition_loop(text) is None

    def test_blank_lines_between_repeats_still_detected(self):
        loop = "\n\n".join(f"| Gian {i} | Open Folder |" for i in range(1, 20))
        assert _detect_repetition_loop(loop) is not None

    def test_empty_string_not_flagged(self):
        assert _detect_repetition_loop("") is None


# ── _guard_repetition ─────────────────────────────────────────────────────────

class TestGuardRepetition:
    def test_clean_content_passed_through_unchanged(self):
        text = "Here are 3 folders:\n- A\n- B\n- C\n"
        assert _guard_repetition(text) == text

    def test_degenerate_content_is_truncated(self):
        prefix = "| ALASSIO 2026 | Open Folder |\n"
        loop = "\n".join(f"| Gian {i} | Open Folder |" for i in range(1, 623))
        result = _guard_repetition(prefix + loop)
        assert "Gian" not in result
        assert "ALASSIO 2026" in result
        assert "truncated" in result.lower()

    def test_fully_degenerate_content_still_returns_a_note(self):
        loop = "\n".join(f"| Gian {i} | Open Folder |" for i in range(1, 50))
        result = _guard_repetition(loop)
        assert "Gian" not in result
        assert result.strip() != ""
