"""
Unit tests for cli.codebase.

Run with: python -m pytest tests/test_codebase.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, ".")

from cli import codebase


class TestListAllFilesIncludesImages:
    """
    Regression: diagnosed live -- list_all_files() reused scan()'s own
    IGNORE_EXTS (correct there -- an image's bytes are useless as TEXT
    context for the LLM's system prompt), but list_all_files() actually
    feeds cli.jarvis_code.JarvisCompleter's @mention file picker, where a
    reference image the user wants to attach (see cli.tools.
    is_viewable_media) is exactly as pickable as any text file. Typing
    "@" and the start of an image's filename showed NO completions at
    all -- the only way to attach one was typing the exact full filename
    from memory with zero autocomplete help.
    """

    def test_png_reference_image_is_listed(self, tmp_path):
        (tmp_path / "reference_target_interstellar.png").write_bytes(b"\x89PNG\r\n")
        (tmp_path / "main.py").write_text("print(1)\n")
        files = codebase.list_all_files(tmp_path)
        assert "reference_target_interstellar.png" in files
        assert "main.py" in files

    def test_every_is_viewable_media_extension_is_listed(self, tmp_path):
        from cli.tools import is_viewable_media

        names = ["a.png", "b.jpg", "c.jpeg", "d.gif", "e.webp", "f.mp4", "g.mov"]
        for name in names:
            (tmp_path / name).write_bytes(b"x")
            assert is_viewable_media(tmp_path / name), f"{name} should be viewable media"
        files = codebase.list_all_files(tmp_path)
        for name in names:
            assert name in files, f"{name} should be listed for @mention completion"

    def test_genuinely_irrelevant_binaries_are_still_excluded(self, tmp_path):
        for name in ("a.pyc", "b.so", "c.dylib", "d.lock", "e.woff2"):
            (tmp_path / name).write_bytes(b"x")
        files = codebase.list_all_files(tmp_path)
        assert files == []

    def test_scan_still_excludes_images_from_the_llm_text_context(self, tmp_path):
        """scan() builds TEXT context for the LLM's system prompt -- an
        image's raw bytes must never be dumped into it, unlike
        list_all_files()'s @mention picker above."""
        (tmp_path / "reference.png").write_bytes(b"\x89PNG\r\n")
        (tmp_path / "main.py").write_text("print(1)\n")
        compact, _ = codebase.scan(tmp_path)
        assert "reference.png" not in compact
        assert "main.py" in compact
