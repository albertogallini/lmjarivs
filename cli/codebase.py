"""
Scans a project directory and builds a compact context string for the LLM.
Reads the tree + key metadata files; everything else is fetched on demand.
"""
from __future__ import annotations
import os
from pathlib import Path

IGNORE_DIRS  = {'.git', '__pycache__', 'node_modules', '.venv', 'venv',
                'env', '.env', 'dist', 'build', '.next', '.nuxt', 'target',
                '.mypy_cache', '.pytest_cache', '.ruff_cache', 'coverage'}
IGNORE_EXTS  = {'.pyc', '.pyo', '.pyd', '.so', '.dylib', '.dll', '.exe',
                '.bin', '.o', '.a', '.class', '.jar', '.zip', '.tar',
                '.gz', '.png', '.jpg', '.jpeg', '.gif', '.svg', '.ico',
                '.woff', '.woff2', '.ttf', '.eot', '.lock'}
KEY_FILES    = {'readme.md', 'readme.rst', 'readme.txt',
                'package.json', 'pyproject.toml', 'setup.py', 'setup.cfg',
                'requirements.txt', 'requirements-dev.txt',
                'cargo.toml', 'go.mod', 'pom.xml', 'build.gradle',
                'dockerfile', 'docker-compose.yml', '.env.example',
                'makefile', 'justfile'}
MAX_KEY_SIZE = 4000   # chars per key file
MAX_TREE_FILES = 300

# Regression: diagnosed live -- list_all_files() reused IGNORE_EXTS
# (correct for scan(), which builds TEXT context for the LLM's system
# prompt and rightly has no use for an image's bytes there), but
# list_all_files() actually feeds cli.jarvis_code.JarvisCompleter's
# @mention file picker -- where a reference image/gif/video the user
# wants to attach (see cli.tools.is_viewable_media) is exactly as
# "pickable" as any text file. Reusing IGNORE_EXTS meant typing "@" and
# the start of an image's filename showed NO completions at all; the
# only way to attach one was typing the exact full filename from memory
# with zero autocomplete help. Excluding only genuinely irrelevant binary
# noise (not anything is_viewable_media can actually attach) fixes this.
_LIST_IGNORE_EXTS = IGNORE_EXTS - {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.mp4', '.mov'}


def scan(root: str | Path, max_context_chars: int = 8000) -> tuple[str, dict[str, str]]:
    """
    Returns (compact_context_string, key_files_dict).
    compact_context_string contains the file tree + key file contents.
    key_files_dict maps path→content for all key files found.
    """
    root = Path(root).resolve()
    tree_lines: list[str] = [f"PROJECT ROOT: {root}"]
    key_files: dict[str, str] = {}
    file_count = 0

    for dirpath, dirnames, filenames in os.walk(root):
        # prune ignored dirs in-place
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS and not d.startswith('.'))
        rel_dir = Path(dirpath).relative_to(root)
        depth   = len(rel_dir.parts)
        indent  = "  " * depth
        folder  = rel_dir.name or "."
        tree_lines.append(f"{indent}{folder}/")

        for fname in sorted(filenames):
            if Path(fname).suffix.lower() in IGNORE_EXTS:
                continue
            if file_count >= MAX_TREE_FILES:
                tree_lines.append(f"{indent}  … (more files)")
                break
            file_count += 1
            rel_path = rel_dir / fname
            tree_lines.append(f"{indent}  {rel_path}")

            if fname.lower() in KEY_FILES:
                full = Path(dirpath) / fname
                try:
                    content = full.read_text(errors='replace')[:MAX_KEY_SIZE]
                    key_files[str(rel_path)] = content
                except OSError:
                    pass

    tree_str = "\n".join(tree_lines)

    # Build key file section, truncated to fit max_context_chars
    key_section_parts = []
    budget = max_context_chars - len(tree_str) - 200
    for path, content in key_files.items():
        snippet = f"\n--- {path} ---\n{content}\n"
        if budget - len(snippet) < 0:
            break
        key_section_parts.append(snippet)
        budget -= len(snippet)

    compact = tree_str
    if key_section_parts:
        compact += "\n\nKEY FILES:\n" + "".join(key_section_parts)

    return compact, key_files


def list_all_files(root: str | Path, max_files: int = 500) -> list[str]:
    """Return relative paths of all non-ignored, non-binary files (up to max_files)."""
    root = Path(root).resolve()
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS and not d.startswith('.'))
        rel_dir = Path(dirpath).relative_to(root)
        for fname in sorted(filenames):
            if Path(fname).suffix.lower() in _LIST_IGNORE_EXTS:
                continue
            rel = rel_dir / fname
            files.append(str(rel))
            if len(files) >= max_files:
                return files
    return files


def detect_language(root: str | Path) -> str:
    """Best-guess primary language from file extensions."""
    root = Path(root)
    counts: dict[str, int] = {}
    EXT_LANG = {
        '.py': 'Python', '.js': 'JavaScript', '.ts': 'TypeScript',
        '.tsx': 'TypeScript/React', '.jsx': 'JavaScript/React',
        '.go': 'Go', '.rs': 'Rust', '.java': 'Java', '.kt': 'Kotlin',
        '.rb': 'Ruby', '.php': 'PHP', '.cs': 'C#', '.cpp': 'C++',
        '.c': 'C', '.swift': 'Swift', '.dart': 'Dart',
    }
    for p in root.rglob('*'):
        if any(part in IGNORE_DIRS for part in p.parts):
            continue
        lang = EXT_LANG.get(p.suffix.lower())
        if lang:
            counts[lang] = counts.get(lang, 0) + 1
    if not counts:
        return 'Unknown'
    return max(counts, key=counts.__getitem__)
