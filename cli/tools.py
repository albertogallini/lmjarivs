"""
Coding-agent tool implementations: file I/O, shell, grep, web search.
"""
from __future__ import annotations
import json, os, re, subprocess, sys, threading
from pathlib import Path

MAX_FILE_READ  = 12000   # chars
MAX_CMD_OUTPUT = 6000    # chars
MAX_GREP_LINES = 80

# ── venv detection ────────────────────────────────────────────────────────────

_venv_cache: dict[str, "Path | None"] = {}

def find_venv(root: Path) -> "Path | None":
    """Return the first virtualenv directory found directly under root, or None."""
    key = str(root)
    if key in _venv_cache:
        return _venv_cache[key]
    # check common names first (fast path)
    for name in ("venv", ".venv", "env", ".env"):
        c = root / name
        if (c / "bin" / "activate").is_file() and (c / "bin" / "python").is_file():
            _venv_cache[key] = c
            return c
    # broader scan: any immediate subdir with pyvenv.cfg
    try:
        for p in sorted(root.iterdir()):
            if p.is_dir() and (p / "pyvenv.cfg").is_file() and (p / "bin" / "activate").is_file():
                _venv_cache[key] = p
                return p
    except OSError:
        pass
    _venv_cache[key] = None
    return None

# ── path safety ───────────────────────────────────────────────────────────────

def _safe_path(rel_or_abs: str, root: Path) -> Path:
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = root / p
    p = p.resolve()
    if not str(p).startswith(str(root)):
        raise ValueError(f"Path escapes project root: {rel_or_abs}")
    return p

# ── file tools ────────────────────────────────────────────────────────────────

def read_file(path: str, root: Path) -> str:
    try:
        full = _safe_path(path, root)
        content = full.read_text(errors='replace')
        if len(content) > MAX_FILE_READ:
            return content[:MAX_FILE_READ] + f"\n[TRUNCATED — {len(content)} total chars]"
        return content
    except (OSError, ValueError) as e:
        return f"[error reading {path}: {e}]"


def write_file(path: str, content: str, root: Path) -> str:
    try:
        full = _safe_path(path, root)
        full.parent.mkdir(parents=True, exist_ok=True)
        existed = full.exists()
        full.write_text(content)
        action = "updated" if existed else "created"
        return f"[{action}: {path} ({len(content)} chars)]"
    except (OSError, ValueError) as e:
        return f"[error writing {path}: {e}]"


def _whitespace_flexible_regex(text: str) -> "re.Pattern":
    """
    Build a regex that requires every non-whitespace token in `text` to
    appear verbatim, in order, but lets whitespace RUNS (spaces/tabs/
    newlines/indentation depth) differ from the original. This still makes
    identifier/operator/literal corruption impossible to sneak past (every
    real character must match exactly) — it only forgives incidental
    reformatting, which is the actual failure mode smaller models hit when
    retyping a multi-line block inside a JSON tool argument.
    """
    tokens = [t for t in re.split(r"(\s+)", text) if t]
    parts = [r"\s+" if t.isspace() else re.escape(t) for t in tokens]
    return re.compile("".join(parts))


def _unescape_overescaped(text: str) -> str:
    """
    Fix a common small-model bug: when constructing the JSON tool-call
    argument, the model treats the string as if it needed Python-literal
    escaping ON TOP OF JSON escaping — so a real newline/tab ends up as the
    literal two-character sequence \\n / \\t (backslash + letter) instead of
    an actual newline/tab once json.loads() has already decoded the JSON
    layer. Only ever used as a last-resort fallback match, never silently.
    """
    return (text
            .replace("\\r\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace('\\"', '"')
            .replace("\\'", "'"))


_GREP_N_PREFIX_RE = re.compile(r"^\d+:", re.MULTILINE)


def _strip_grep_line_numbers(text: str) -> str:
    """
    Fix a common small-model bug: reading a file with `grep -n` (which
    prefixes every line with "N:") and then copy-pasting that numbered
    output — prefixes included — as old_string/new_string, which obviously
    never matches real file content that has no such prefixes. Only ever
    used as a last-resort fallback match, never silently.
    """
    return _GREP_N_PREFIX_RE.sub("", text)


def _try_match(content: str, old_string: str, new_string: str, replace_all: bool):
    """
    Attempt exact then whitespace-flexible matching. Returns
    (new_content, count, fuzzy_note) on success, or an error string on
    failure (not-found / not-unique) — never both.
    """
    count = content.count(old_string)
    if count > 0:
        if count > 1 and not replace_all:
            return f"not_unique:{count}"
        new_content = content.replace(old_string, new_string) if replace_all \
            else content.replace(old_string, new_string, 1)
        return (new_content, count, "")

    try:
        pattern = _whitespace_flexible_regex(old_string)
    except re.error:
        pattern = None
    matches = list(pattern.finditer(content)) if pattern else []
    if not matches:
        return "not_found"
    if len(matches) > 1 and not replace_all:
        return f"not_unique:{len(matches)}"
    new_content = pattern.sub(lambda m: new_string, content, count=(0 if replace_all else 1))
    return (new_content, len(matches), " [note: matched via whitespace-flexible fallback, not byte-exact]")


def _compute_edit(path: str, old_string: str, new_string: str, root: Path,
                   replace_all: bool = False):
    """
    Pure computation shared by edit_file and preview_edit: resolves the
    target file, runs the full matching cascade (exact → whitespace-flexible
    → over-escaped → grep-line-number-stripped), and returns either an error
    string (identical to what edit_file returns on failure) or a tuple
    (full_path, old_content, new_content, message) on success — WITHOUT
    writing anything to disk. Kept separate so the interactive confirmation
    gate can show the real diff before a write happens, using the exact same
    matching logic edit_file itself uses (no risk of preview/apply drifting
    apart into two slightly different implementations).
    """
    if not path:
        return "[error: no path given to edit_file — you must pass the exact file path, e.g. path='functions_aggregation.py']"
    full = _safe_path(path, root)
    if full.is_dir():
        return f"[error: {path} is a directory, not a file]"
    if not full.exists():
        return f"[error: {path} does not exist — use write_file to create a new file]"
    content = full.read_text()

    if old_string == "":
        return "[error: old_string must not be empty]"
    if old_string == new_string:
        return (
            "[error: old_string and new_string are IDENTICAL — no write happened. "
            "This means you are patching from a code block you wrote earlier in this "
            "conversation instead of the file's real current content, so 'old' and 'new' "
            "ended up the same. Fix: run `sed -n 'START,ENDp' " + path + "` RIGHT NOW to see "
            "the actual current text, set old_string to that exact output, and set new_string "
            "to your real fix — the two must differ. Do not reuse a block from earlier in the "
            "conversation as old_string; it is not guaranteed to match the file on disk.]"
        )

    outcome = _try_match(content, old_string, new_string, replace_all)

    # Last-resort fallback: the model may have double-escaped newlines/
    # tabs/quotes when building the JSON argument. Only try this if the
    # strings actually look over-escaped, and only as a fallback — never
    # prefer it over a clean exact/whitespace-flexible match.
    if outcome == "not_found" and re.search(r"\\[nt\"']", old_string):
        unescaped_old = _unescape_overescaped(old_string)
        unescaped_new = _unescape_overescaped(new_string)
        if unescaped_old != old_string:
            retry = _try_match(content, unescaped_old, unescaped_new, replace_all)
            if retry != "not_found" and not (isinstance(retry, str) and retry.startswith("not_unique")):
                outcome = retry
                if isinstance(outcome, tuple):
                    outcome = (outcome[0], outcome[1],
                               outcome[2] + " [note: old_string/new_string were over-escaped (literal \\n/\\t) — auto-corrected]")

    # Another last-resort fallback: old_string/new_string still carry
    # `grep -n`-style "N:" line-number prefixes copy-pasted verbatim
    # from a numbered read instead of the raw file content.
    if outcome == "not_found" and _GREP_N_PREFIX_RE.search(old_string):
        stripped_old = _strip_grep_line_numbers(old_string)
        stripped_new = _strip_grep_line_numbers(new_string)
        if stripped_old != old_string:
            retry = _try_match(content, stripped_old, stripped_new, replace_all)
            if retry != "not_found" and not (isinstance(retry, str) and retry.startswith("not_unique")):
                outcome = retry
                if isinstance(outcome, tuple):
                    outcome = (outcome[0], outcome[1],
                               outcome[2] + " [note: old_string/new_string had grep -n line-number "
                               "prefixes ('N:') — auto-stripped]")

    if outcome == "not_found":
        return (f"[error: old_string not found in {path} — no write happened, nothing was changed. "
                 f"Every non-whitespace character must match the file's current content exactly "
                 f"(indentation/whitespace differences are tolerated, but not identifiers/operators/text). "
                 f"The content is almost certainly already visible earlier in this conversation from your "
                 f"last sed read — do NOT re-read the file again. Instead, scroll back to that output, "
                 f"copy old_string from it character-for-character, and call edit_file again immediately. "
                 f"Only re-read with sed if you are certain you have never seen these exact lines before.]")
    if isinstance(outcome, str) and outcome.startswith("not_unique"):
        n = outcome.split(":", 1)[1]
        return (f"[error: old_string is not unique in {path} — it matches {n} times. "
                 f"Include more surrounding context to make it unique, or pass replace_all=true "
                 f"if all {n} occurrences should change.]")

    new_content, count, fuzzy_note = outcome
    old_lines = old_string.count("\n") + 1
    new_lines = new_string.count("\n") + 1
    n = count if replace_all else 1
    message = (f"[edited: {path} — replaced {n} occurrence(s), "
               f"{old_lines} line(s) → {new_lines} line(s) each]{fuzzy_note}")
    return full, content, new_content, message


def preview_edit(path: str, old_string: str, new_string: str, root: Path,
                  replace_all: bool = False):
    """
    Non-mutating preview: returns (old_content, new_content) if the edit
    would succeed, or the error string it would fail with — never writes.
    Used by the interactive confirmation gate to show a real diff before
    the user approves.
    """
    result = _compute_edit(path, old_string, new_string, root, replace_all)
    if isinstance(result, str):
        return result
    _full, old_content, new_content, _message = result
    return old_content, new_content


def edit_file(path: str, old_string: str, new_string: str, root: Path,
              replace_all: bool = False) -> str:
    """
    Scoped patch: replace an exact substring in a file instead of rewriting
    the whole thing. Fails loudly (no write happens) if old_string doesn't
    match, so a mistaken/misremembered identifier can never silently corrupt
    the rest of the file the way a full write_file can. Falls back to a
    whitespace-flexible match (see _whitespace_flexible_regex), then to an
    over-escaping fix (see _unescape_overescaped), before giving up — exact
    byte matching is too strict for smaller models retyping indented,
    multi-line code inside a JSON argument.
    """
    try:
        result = _compute_edit(path, old_string, new_string, root, replace_all)
        if isinstance(result, str):
            return result
        full, _old_content, new_content, message = result
        full.write_text(new_content)
        return message
    except (OSError, ValueError) as e:
        return f"[error editing {path}: {e}]"


def list_files(path: str, root: Path, recursive: bool = False) -> str:
    try:
        full = _safe_path(path, root)
        if not full.is_dir():
            return f"[not a directory: {path}]"
        entries = []
        if recursive:
            for p in sorted(full.rglob('*'))[:200]:
                rel = p.relative_to(root)
                entries.append(("  " * (len(rel.parts)-1)) + ("📁 " if p.is_dir() else "") + p.name)
        else:
            for p in sorted(full.iterdir()):
                entries.append(("📁 " if p.is_dir() else "") + p.name)
        return "\n".join(entries) or "[empty directory]"
    except (OSError, ValueError) as e:
        return f"[error listing {path}: {e}]"

# ── shell ─────────────────────────────────────────────────────────────────────

def run_command(command: str, cwd: Path, timeout: int = 30) -> str:
    venv = find_venv(cwd)
    if venv:
        command = f". '{venv}/bin/activate' && {command}"
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True,
            cwd=str(cwd), timeout=timeout,
            env={**os.environ, 'TERM': 'dumb'},
            executable='/bin/bash',
        )
        out = result.stdout or ""
        err = result.stderr or ""
        combined = ""
        if out:
            combined += out
        if err:
            combined += ("\n" if combined else "") + f"[stderr]\n{err}"
        combined = combined or "[no output]"
        if len(combined) > MAX_CMD_OUTPUT:
            combined = combined[:MAX_CMD_OUTPUT] + "\n[truncated]"
        return combined + f"\n[exit {result.returncode}]"
    except subprocess.TimeoutExpired:
        return f"[command timed out after {timeout}s]"
    except Exception as e:
        return f"[error running command: {e}]"

# ── grep ──────────────────────────────────────────────────────────────────────

def search_codebase(pattern: str, root: Path, file_glob: str = "*") -> str:
    try:
        result = subprocess.run(
            ['grep', '-rn', '--include', file_glob,
             '--exclude-dir=.git', '--exclude-dir=node_modules',
             '--exclude-dir=venv', '--exclude-dir=__pycache__',
             '-m', '5', pattern, str(root)],
            capture_output=True, text=True, timeout=15,
        )
        lines = result.stdout.strip().splitlines()
        if not lines:
            return f"[no matches for: {pattern}]"
        if len(lines) > MAX_GREP_LINES:
            lines = lines[:MAX_GREP_LINES] + [f"… ({len(lines)} total matches, showing first {MAX_GREP_LINES})"]
        # make paths relative
        out = []
        for ln in lines:
            out.append(ln.replace(str(root) + '/', ''))
        return "\n".join(out)
    except Exception as e:
        return f"[grep error: {e}]"

# ── web search via Google MCP ─────────────────────────────────────────────────

_SEARCH_SERVER_CMD = [
    "/Users/albertogallini/jarvis/venv/bin/python",
    "/Users/albertogallini/jarvis/mcp_google_server.py",
]

class _MCPStdioClient:
    """Minimal JSON-RPC stdio client for a single-tool MCP server, shared by
    every stdio-based MCP integration in the CLI agent (web search, GitHub
    search, ...) so each new one doesn't reimplement the same handshake."""
    def __init__(self, server_cmd: list[str]):
        self._server_cmd = server_cmd
        self._proc = None
        self._lock = threading.Lock()
        self._id   = 0

    def _ensure_started(self):
        if self._proc and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            self._server_cmd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        self._send({"jsonrpc":"2.0","id":0,"method":"initialize","params":{
            "protocolVersion":"2024-11-05","capabilities":{},
            "clientInfo":{"name":"jarvis-cli","version":"1.0"},
        }})
        self._proc.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}\n')
        self._proc.stdin.flush()

    def _send(self, msg: dict) -> dict:
        data = (json.dumps(msg) + "\n").encode()
        self._proc.stdin.write(data)
        self._proc.stdin.flush()
        return json.loads(self._proc.stdout.readline())

    def call_tool(self, tool_name: str, arguments: dict) -> str:
        with self._lock:
            try:
                self._ensure_started()
                self._id += 1
                resp = self._send({"jsonrpc":"2.0","id":self._id,
                                   "method":"tools/call",
                                   "params":{"name":tool_name,"arguments":arguments}})
                content = resp.get("result",{}).get("content",[])
                return content[0].get("text","[no results]") if content else "[no results]"
            except Exception as e:
                return f"[search error: {e}]"

_search_client = _MCPStdioClient(_SEARCH_SERVER_CMD)

def search_web(query: str) -> str:
    return _search_client.call_tool("cerca_su_google", {"query": query})

# ── GitHub search via in-repo MCP server ───────────────────────────────────────

_GITHUB_SERVER_CMD = [sys.executable, str(Path(__file__).resolve().parent.parent / "mcp_github_server.py")]
_github_client = _MCPStdioClient(_GITHUB_SERVER_CMD)

def search_github(query: str, search_type: str = "repositories", num_results: int = 5) -> str:
    return _github_client.call_tool("search_github", {
        "query": query, "search_type": search_type, "num_results": num_results,
    })

# ── tool registry (OpenAI function format) ────────────────────────────────────

TOOLS = [
    {
        "name": "read_file",
        "description": "SLOW FALLBACK — prefer run_command('cat path') or run_command('head -80 path'). Only use this if run_command fails.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path (relative to project root)"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a file with new content.",
        "parameters": {
            "type": "object",
            "properties": {
                "path":    {"type": "string", "description": "File path (relative to project root)"},
                "content": {"type": "string", "description": "Full file content to write"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": (
            "PRIMARY TOOL for changing an EXISTING file. Replaces an exact substring "
            "(old_string) with new_string. old_string must match the file's current "
            "content byte-for-byte (copy it verbatim from a sed/read_file output — "
            "never retype it from memory) and must be unique in the file unless "
            "replace_all is set. Fails with a clear error instead of writing anything "
            "if old_string doesn't match — safe to retry. Use this instead of "
            "write_file for any change to a file that already has content; reserve "
            "write_file for brand-new files. old_string and new_string must be "
            "DIFFERENT — if you catch yourself about to pass the same text for both, "
            "that means old_string came from a code block YOU wrote earlier instead of "
            "the file's real content; run sed again on this exact file first."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path":        {"type": "string", "description": "File path (relative to project root)"},
                "old_string":  {"type": "string", "description": "Exact existing text to replace (must match byte-for-byte, including indentation)"},
                "new_string":  {"type": "string", "description": "Replacement text"},
                "replace_all": {"type": "boolean", "description": "Replace every occurrence instead of requiring a unique match (default false)"},
            },
            "required": ["path", "old_string", "new_string"],
        },
    },
    {
        "name": "run_command",
        "description": "PRIMARY TOOL — use for ALL exploration and side effects: ls, cat, head, tail, grep, find, wc, git, curl, pytest, python, etc. Prefer this over every other tool for reading files or searching. See the system prompt's GIT/CURL section for safe usage.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"},
                "timeout": {"type": "integer", "description": "Max seconds (default 30)"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "search_codebase",
        "description": "SLOW FALLBACK — prefer run_command('grep -rn pattern . --include=*.py'). Only use this if run_command fails.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern":   {"type": "string", "description": "Regex or text to search for"},
                "file_glob": {"type": "string", "description": "File pattern e.g. '*.py' (default '*')"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "list_files",
        "description": "SLOW FALLBACK — prefer run_command('ls -la') or run_command('find . -name *.py'). Only use this if run_command fails.",
        "parameters": {
            "type": "object",
            "properties": {
                "path":      {"type": "string", "description": "Directory path (default '.')"},
                "recursive": {"type": "boolean", "description": "List recursively (default false)"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "search_web",
        "description": "Search Google for documentation, error messages, or solutions.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_github",
        "description": "Search GitHub for existing repositories or code that solve a problem. Use search_type='repositories' to find relevant projects/libraries, or 'code' to find actual source snippets.",
        "parameters": {
            "type": "object",
            "properties": {
                "query":       {"type": "string", "description": "GitHub search query, e.g. 'sieve of eratosthenes language:python'"},
                "search_type": {"type": "string", "enum": ["repositories", "code"], "description": "Default 'repositories'"},
                "num_results": {"type": "integer", "description": "Default 5, max 10"},
            },
            "required": ["query"],
        },
    },
]

OPENAI_TOOLS = [{"type": "function", "function": t} for t in TOOLS]


def dispatch(name: str, args: dict, root: Path) -> str:
    """Route a tool call to its implementation."""
    if name == "read_file":
        return read_file(args.get("path",""), root)
    if name == "write_file":
        return write_file(args.get("path",""), args.get("content",""), root)
    if name == "edit_file":
        return edit_file(args.get("path",""), args.get("old_string",""),
                         args.get("new_string",""), root, args.get("replace_all", False))
    if name == "run_command":
        return run_command(args.get("command",""), root, args.get("timeout", 30))
    if name == "search_codebase":
        return search_codebase(args.get("pattern",""), root, args.get("file_glob","*"))
    if name == "list_files":
        return list_files(args.get("path","."), root, args.get("recursive", False))
    if name == "search_web":
        return search_web(args.get("query",""))
    if name == "search_github":
        return search_github(args.get("query",""), args.get("search_type","repositories"),
                             args.get("num_results", 5))
    return f"[unknown tool: {name}]"
