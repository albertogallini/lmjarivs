"""
Coding-agent tool implementations: file I/O, shell, grep, web search.
"""
from __future__ import annotations
import asyncio, base64, json, os, re, signal, subprocess, sys, tempfile, threading, time
from pathlib import Path

from . import skills
from .ui import show_tool_call, show_tool_result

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
    # Regression: root was compared unresolved against a resolved target
    # path — any symlinked root (e.g. macOS's /tmp -> /private/tmp) made
    # every legitimate path look like it "escaped" the project, since
    # "/private/tmp/x" does not start with "/tmp". Diagnosed live: a task
    # against --root /tmp/... failed edit_file on its very first (correct)
    # attempt with "Path escapes project root", for a file that was
    # unambiguously inside root. Also switched the containment check from a
    # raw string prefix (root=/tmp/foo would wrongly accept /tmp/foobar/x)
    # to a real path-relationship check.
    root = root.resolve()
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = root / p
    p = p.resolve()
    if p != root and root not in p.parents:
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
    proc = None
    try:
        # Regression: subprocess.run(..., timeout=...) only kills the
        # DIRECT child on timeout (here, the bash shell) — any GRANDCHILD
        # it spawned (e.g. `python3 main.py` opening a blocking matplotlib
        # plt.show() window, which never returns because nothing closes
        # it) survives as an orphan. Diagnosed live: this kept running in
        # the background after the tool call already reported "timed
        # out", competing for CPU/GPU with LM Studio's own inference on
        # this same Apple Silicon machine (shared unified memory/GPU) —
        # producing seemingly unrelated ReadTimeouts on the NEXT, totally
        # unconnected LLM calls, several in a row, exhausting the retry
        # budget. start_new_session=True puts the whole command (shell +
        # everything it spawns) in its own process group so killpg can
        # take the ENTIRE tree out at once on timeout, not just the shell.
        proc = subprocess.Popen(
            command, shell=True, cwd=str(cwd),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, 'TERM': 'dumb'},
            executable='/bin/bash', start_new_session=True,
        )
        out, err = proc.communicate(timeout=timeout)
        combined = ""
        if out:
            combined += out
        if err:
            combined += ("\n" if combined else "") + f"[stderr]\n{err}"
        combined = combined or "[no output]"
        if len(combined) > MAX_CMD_OUTPUT:
            combined = combined[:MAX_CMD_OUTPUT] + "\n[truncated]"
        return combined + f"\n[exit {proc.returncode}]"
    except subprocess.TimeoutExpired:
        if proc is not None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
        return f"[command timed out after {timeout}s — process tree killed]"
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

# ── Gmail / Calendar via in-repo MCP servers (read + create only) ─────────────
# Per the user's explicit request: read-only + create capability (drafts,
# new events) only -- no send_email, no delete/update of anything. That
# boundary is enforced by which tools exist below, not just the OAuth
# scope (see google_workspace_auth.py's own docstring for why the scope
# alone can't express "create-only").

_GMAIL_SERVER_CMD = [sys.executable, str(Path(__file__).resolve().parent.parent / "mcp_gmail_server.py")]
_gmail_client = _MCPStdioClient(_GMAIL_SERVER_CMD)

def search_emails(query: str = "", max_results: int = 10) -> str:
    return _gmail_client.call_tool("search_emails", {"query": query, "max_results": max_results})

def get_email(message_id: str) -> str:
    return _gmail_client.call_tool("get_email", {"message_id": message_id})

def create_email_draft(to: str, subject: str, body: str) -> str:
    return _gmail_client.call_tool("create_email_draft", {"to": to, "subject": subject, "body": body})

_CALENDAR_SERVER_CMD = [sys.executable, str(Path(__file__).resolve().parent.parent / "mcp_calendar_server.py")]
_calendar_client = _MCPStdioClient(_CALENDAR_SERVER_CMD)

def list_calendar_events(time_min: str = "", time_max: str = "", max_results: int = 10,
                          calendar_id: str = "primary") -> str:
    return _calendar_client.call_tool("list_calendar_events", {
        "time_min": time_min, "time_max": time_max, "max_results": max_results,
        "calendar_id": calendar_id,
    })

def get_calendar_event(event_id: str, calendar_id: str = "primary") -> str:
    return _calendar_client.call_tool("get_calendar_event", {
        "event_id": event_id, "calendar_id": calendar_id,
    })

def create_calendar_event(summary: str, start: str, end: str, description: str = "",
                           location: str = "", attendees: str = "",
                           calendar_id: str = "primary") -> str:
    return _calendar_client.call_tool("create_calendar_event", {
        "summary": summary, "start": start, "end": end, "description": description,
        "location": location, "attendees": attendees, "calendar_id": calendar_id,
    })

# ── Google Drive via an in-repo MCP server (read-only) ────────────────────────
# Read-only, unlike Gmail/Calendar's read+create -- diagnosed live: adding
# the drive.file scope for creation broke files.list() silently (see
# google_workspace_auth.py's docstring for the full story).

_GDRIVE_SERVER_CMD = [sys.executable, str(Path(__file__).resolve().parent.parent / "mcp_gdrive_server.py")]
_gdrive_client = _MCPStdioClient(_GDRIVE_SERVER_CMD)

def search_drive_files(query: str = "", max_results: int = 15) -> str:
    return _gdrive_client.call_tool("search_drive_files", {"query": query, "max_results": max_results})

def get_drive_file(file_id: str) -> str:
    return _gdrive_client.call_tool("get_drive_file", {"file_id": file_id})

# ── view_image: let a vision-capable model actually SEE a generated image ─────

# Regression this directly fixes: diagnosed live on a black-hole-simulation
# task — the old Ultron/Vision reviewers both repeatedly ruled "no functional
# simulation" based PURELY on text evidence (file diffs, test output), never
# once actually looking at the plot/animation the task produced. The squad's
# shared model (qwen/qwen3.5-9b by default) is a confirmed vision-language
# model (LM Studio reports "type": "vlm") and the standard OpenAI image_url
# content-block format was verified live against it — this tool lets every
# squad role (see cli.squad) that's given it actually view what was made
# instead of reasoning about it blind.
VIEW_IMAGE_MARKER = "[[JARVIS_VIEW_IMAGE]]"

_IMAGE_EXTS = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
_GIF_EXT = ".gif"
_VIDEO_EXTS = {".mp4", ".mov", ".webm"}
_MAX_IMAGE_BYTES = 5 * 1024 * 1024  # cap on what's worth inlining as base64


def is_viewable_media(path: Path) -> bool:
    """True if view_image() can turn this file into a real image content
    block — used by cli.jarvis_code to tell an @mentioned/pasted image
    apart from a text file so it's attached as a multimodal block instead
    of dumped (and likely mangled) as text."""
    ext = path.suffix.lower()
    return ext in _IMAGE_EXTS or ext == _GIF_EXT or ext in _VIDEO_EXTS


def view_image(path: str, root: Path) -> str:
    """
    Read an image (or extract one representative frame from a GIF/video,
    via macOS's built-in `sips` / the `ffmpeg` already used for mp4
    animations elsewhere in this project) and return it tagged with
    VIEW_IMAGE_MARKER. cli.agent's tool-dispatch loop recognizes that
    marker and turns it into a real multimodal image content block
    attached to the NEXT message, instead of a plain text tool result —
    see its own handling for why a separate marker-based handoff is used
    rather than returning the image data directly as this function's
    result.
    """
    try:
        full = _safe_path(path, root)
    except ValueError as e:
        return f"[error: {e}]"
    if not full.is_file():
        return f"[error: {path} does not exist]"

    ext = full.suffix.lower()
    tmp_path: Path | None = None
    try:
        if ext in _IMAGE_EXTS:
            image_path, mime = full, _IMAGE_EXTS[ext]
        elif ext == _GIF_EXT:
            tmp_path = Path(tempfile.mktemp(suffix=".png"))
            result = subprocess.run(
                ["sips", "-s", "format", "png", str(full), "--out", str(tmp_path)],
                capture_output=True, text=True, timeout=15,
            )
            if result.returncode != 0 or not tmp_path.exists():
                return (f"[error: could not extract a frame from {path} "
                        f"(sips failed): {result.stderr.strip()[:200]}]")
            image_path, mime = tmp_path, "image/png"
        elif ext in _VIDEO_EXTS:
            tmp_path = Path(tempfile.mktemp(suffix=".png"))
            result = subprocess.run(
                ["ffmpeg", "-y", "-i", str(full), "-vframes", "1", str(tmp_path)],
                capture_output=True, text=True, timeout=15,
            )
            if result.returncode != 0 or not tmp_path.exists():
                return (f"[error: could not extract a frame from {path} "
                        f"(ffmpeg failed): {result.stderr.strip()[-200:]}]")
            image_path, mime = tmp_path, "image/png"
        else:
            return (f"[error: {path} is not a supported image/animation format "
                     f"— use .png/.jpg/.jpeg/.webp/.gif/.mp4/.mov/.webm]")

        data = image_path.read_bytes()
        if len(data) > _MAX_IMAGE_BYTES:
            return (f"[error: {path} is {len(data):,} bytes — too large to view "
                     f"(max {_MAX_IMAGE_BYTES:,})]")
        b64 = base64.b64encode(data).decode()
        return f"{VIEW_IMAGE_MARKER}{mime}|{b64}"
    except subprocess.TimeoutExpired:
        return f"[error: timed out extracting a frame from {path}]"
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


# ── open_in_preview: pop a file up on screen via macOS's own Preview app ───────

# Per the user's explicit request: view_image feeds an image/frame to the
# MODEL so an agent can reason about it, but the user themselves often just
# wants the actual file to pop up on their own screen (e.g. right after the
# squad generates an image/PDF via voice) — that's what macOS's Preview.app
# is for, and it's already installed on every Mac, so no new dependency.
_PREVIEWABLE_EXTS = _IMAGE_EXTS.keys() | {_GIF_EXT, ".pdf", ".tiff", ".tif", ".bmp", ".heic"}

# A video file (e.g. .webm, .mp4) is NOT something Preview.app itself
# plays -- Preview is an image/PDF viewer; the actual macOS video player
# is QuickTime Player (launched via plain `open path`, letting Launch
# Services pick whatever's actually registered for the format, rather
# than forcing a specific app that doesn't support it). Kept as a
# separate set so the function below can pick the right
# launch strategy per extension instead of guessing one command for both.
_PLAYABLE_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".m4v"}


def open_in_preview(path: str, root: Path) -> str:
    try:
        full = _safe_path(path, root)
    except ValueError as e:
        return f"[error: {e}]"
    if not full.is_file():
        return f"[error: {path} does not exist]"
    ext = full.suffix.lower()
    if ext in _PLAYABLE_VIDEO_EXTS:
        command, launcher_name = ["open", str(full)], "the system default video player"
    elif ext in _PREVIEWABLE_EXTS:
        command, launcher_name = ["open", "-a", "Preview", str(full)], "Preview"
    else:
        return (f"[error: {path} is not an image/PDF/video this can open — "
                 f"use an actual file viewer tool instead]")
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    except Exception as e:
        return f"[error: could not launch {launcher_name}: {e}]"
    if result.returncode != 0:
        return f"[error: {launcher_name} failed to open {path}: {result.stderr.strip()[:200]}]"
    return f"Opened {path} in {launcher_name}."


PASTED_IMAGE_DIR = ".jarvis_pasted"


def grab_clipboard_image(root: Path, subdir: str = PASTED_IMAGE_DIR) -> str | None:
    """
    If the system clipboard currently holds an IMAGE (not text, not a file
    path), save it under root/subdir and return the path relative to root.
    Returns None (silently) when there's nothing to grab — including when
    Pillow isn't installed — so a Ctrl+V binding built on this never
    clobbers normal text paste. Shared by cli.jarvis_code's main REPL
    prompt and cli.user_gate's Rescue-User review prompt, so both get the
    same "paste a screenshot" behavior.
    """
    try:
        from PIL import ImageGrab
    except ImportError:
        return None
    try:
        img = ImageGrab.grabclipboard()
    except Exception:
        return None
    if img is None or not hasattr(img, "save"):
        return None  # clipboard was empty, text, or a list of file paths

    paste_dir = root / subdir
    paste_dir.mkdir(parents=True, exist_ok=True)
    fname = f"paste_{int(time.time() * 1000)}.png"
    try:
        img.convert("RGB").save(paste_dir / fname, "PNG")
    except Exception:
        return None
    return f"{subdir}/{fname}"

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
    {
        "name": "search_emails",
        "description": "Search Gmail messages (read-only). Use Gmail search syntax, e.g. "
                        "'from:alice subject:invoice is:unread newer_than:7d'.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Gmail search query; empty lists recent mail"},
                "max_results": {"type": "integer", "description": "Default 10, max 10"},
            },
            "required": [],
        },
    },
    {
        "name": "get_email",
        "description": "Fetch the full plain-text body of one Gmail message by id (from search_emails).",
        "parameters": {
            "type": "object",
            "properties": {
                "message_id": {"type": "string", "description": "Gmail message id"},
            },
            "required": ["message_id"],
        },
    },
    {
        "name": "create_email_draft",
        "description": "Create a Gmail DRAFT, saved in Drafts -- this never sends anything; there is no "
                        "send tool available.",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address"},
                "subject": {"type": "string", "description": "Subject line"},
                "body": {"type": "string", "description": "Plain-text body"},
            },
            "required": ["to", "subject", "body"],
        },
    },
    {
        "name": "list_calendar_events",
        "description": "List upcoming Google Calendar events (read-only).",
        "parameters": {
            "type": "object",
            "properties": {
                "time_min": {"type": "string", "description": "RFC3339 timestamp; empty = now"},
                "time_max": {"type": "string", "description": "RFC3339 timestamp; empty = no upper bound"},
                "max_results": {"type": "integer", "description": "Default 10, max 20"},
                "calendar_id": {"type": "string", "description": "Default 'primary'"},
            },
            "required": [],
        },
    },
    {
        "name": "get_calendar_event",
        "description": "Fetch full details of one calendar event by id (from list_calendar_events).",
        "parameters": {
            "type": "object",
            "properties": {
                "event_id": {"type": "string", "description": "Event id"},
                "calendar_id": {"type": "string", "description": "Default 'primary'"},
            },
            "required": ["event_id"],
        },
    },
    {
        "name": "create_calendar_event",
        "description": "Create a new Google Calendar event -- there is no update/delete tool available, "
                        "only create.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Event title"},
                "start": {"type": "string", "description": "RFC3339 start datetime"},
                "end": {"type": "string", "description": "RFC3339 end datetime"},
                "description": {"type": "string", "description": "Optional notes"},
                "location": {"type": "string", "description": "Optional location"},
                "attendees": {"type": "string", "description": "Optional comma-separated emails to invite"},
                "calendar_id": {"type": "string", "description": "Default 'primary'"},
            },
            "required": ["summary", "start", "end"],
        },
    },
    {
        "name": "search_drive_files",
        "description": "Search Google Drive by filename (read-only). Plain text searches filenames; "
                        "Drive query syntax (e.g. \"name contains 'x'\") also works.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search text or Drive query; empty lists recent files"},
                "max_results": {"type": "integer", "description": "Default 15, max 15"},
            },
            "required": [],
        },
    },
    {
        "name": "get_drive_file",
        "description": "Read a Drive file's text content by id (from search_drive_files) -- handles Google "
                        "Docs, PDFs, and Word files.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_id": {"type": "string", "description": "Drive file id"},
            },
            "required": ["file_id"],
        },
    },
    {
        "name": "read_skill",
        "description": "Fetch the full step-by-step procedure for one of the learned skills listed in the "
                        "'Available learned skills' block of the system prompt -- that listing only has a "
                        "one-line description, this returns the actual guidance (what went wrong before, what "
                        "to do differently) to actually follow this turn.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "The skill's name, exactly as listed"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "propose_skill_update",
        "description": "Stage a new or revised learned skill as a DRAFT (never live/active yet) -- call this "
                        "after a mistake was pointed out, a correction was given, or the user explicitly asks "
                        "you to remember/learn something. POLICY: there must be exactly ONE skill per MCP "
                        "tool (gmail, calendar, drive, ...) or squad role -- before using a new `name`, check "
                        "the 'Available learned skills' listing for ANY existing skill about the same tool or "
                        "topic, even loosely, and if one exists pass its exact `name` so it gets revised "
                        "(version bumped, merged/reshaped in place) instead of creating a near-duplicate. "
                        "Never create a second skill for a topic that already has one. Always write "
                        "`description`/`triggers`/`body` in ENGLISH, even when the conversation itself is in "
                        "another language -- this is required both for consistency and because the "
                        "duplicate-detection check can only compare skills written in the same language. "
                        "Write the body as a compact bullet/numbered list (one instruction per line), "
                        "never prose paragraphs -- a non-bulleted body is rejected outright. Keep it "
                        "concise (reshape/replace existing points rather than piling on new ones) so "
                        "the overall skill corpus stays small -- bodies over roughly "
                        f"{skills.MAX_SKILL_BODY_TOKENS} tokens are rejected outright and must be "
                        "condensed and resubmitted, so summarize/merge rather than appending another "
                        "incident on top of the existing ones. After calling this, tell the user "
                        "what you'd like to save and why, in plain language -- do NOT call "
                        "approve_skill_draft unless they explicitly agree.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "kebab-case skill name, e.g. 'gmail-search'"},
                "description": {"type": "string", "description": "One-line summary shown in the skill listing"},
                "triggers": {"type": "string", "description": "Comma-separated keywords that should surface this skill"},
                "applies_to": {"type": "string", "description": "Who this is for, e.g. 'assistant' or 'all'"},
                "body": {"type": "string", "description": "The full procedure, as Markdown"},
                "source_failure": {"type": "string", "description": "What went wrong that motivated this skill/revision"},
            },
            "required": ["name", "description", "triggers", "applies_to", "body", "source_failure"],
        },
    },
    {
        "name": "approve_skill_draft",
        "description": "Promote a drafted skill (from propose_skill_update) to a live, active skill -- call "
                        "this ONLY after the user has explicitly agreed to save it. Never call this on your "
                        "own initiative.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "The draft's name, exactly as proposed"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "view_image",
        "description": "Actually LOOK at an image, GIF, or video file this task produced (a plot, chart, "
                        "animation, screenshot) — you are a vision-capable model and can genuinely see it, "
                        "not just infer from code/test output whether it looks right. Use this before "
                        "declaring a task with a specific VISUAL requirement (a chart's shape, an "
                        "animation's appearance, matching a described look) done — saving a file and never "
                        "looking at it is not verification. For .gif/.mp4/.mov, this shows one representative "
                        "frame, not the whole animation.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the image/gif/video (relative to project root)"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "open_in_preview",
        "description": "Pop an image, PDF, or video up on the user's own screen (images/PDFs via macOS's "
                        "Preview app, videos via the system's default video player) — for when the USER wants "
                        "to actually see a file themselves (e.g. right after an image/video was generated), as "
                        "opposed to view_image, which only feeds the file to a model for analysis. Supports "
                        ".png/.jpg/.jpeg/.webp/.gif/.pdf/.tiff/.bmp/.heic/.mp4/.mov/.webm/.m4v.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the image/PDF/video (relative to project root)"},
            },
            "required": ["path"],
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
    if name == "view_image":
        return view_image(args.get("path",""), root)
    if name == "open_in_preview":
        return open_in_preview(args.get("path",""), root)
    if name == "search_emails":
        return search_emails(args.get("query",""), args.get("max_results", 10))
    if name == "get_email":
        return get_email(args.get("message_id",""))
    if name == "create_email_draft":
        return create_email_draft(args.get("to",""), args.get("subject",""), args.get("body",""))
    if name == "list_calendar_events":
        return list_calendar_events(args.get("time_min",""), args.get("time_max",""),
                                    args.get("max_results", 10), args.get("calendar_id", "primary"))
    if name == "get_calendar_event":
        return get_calendar_event(args.get("event_id",""), args.get("calendar_id", "primary"))
    if name == "create_calendar_event":
        return create_calendar_event(
            args.get("summary",""), args.get("start",""), args.get("end",""),
            args.get("description",""), args.get("location",""), args.get("attendees",""),
            args.get("calendar_id", "primary"))
    if name == "search_drive_files":
        return search_drive_files(args.get("query",""), args.get("max_results", 15))
    if name == "get_drive_file":
        return get_drive_file(args.get("file_id",""))
    if name == "read_skill":
        return skills.read_skill(args.get("name",""))
    if name == "propose_skill_update":
        return skills.propose_skill_update(
            args.get("name",""), args.get("description",""), args.get("triggers",""),
            args.get("applies_to",""), args.get("body",""), args.get("source_failure",""))
    if name == "approve_skill_draft":
        return skills.approve_skill_draft(args.get("name",""))
    return f"[unknown tool: {name}]"


async def dispatch_tool_call(tc: dict, root: Path, *, show: bool = True) -> list[dict]:
    """
    Dispatch one assistant tool_call and return the conversation message(s)
    to append for it. Shared by every bounded tool-loop subagent (scout,
    architect, tester) so the view_image multimodal special-case — the
    result must become a real image content block, not a text tool
    result, or the model never actually "sees" it — lives in exactly one
    place instead of being copy-pasted (and drifting) across each of them.

    Regression this fixes: diagnosed live -- Ctrl-C repeatedly failed to
    interrupt a running task. dispatch() is plain synchronous code
    (subprocess.Popen(...).communicate(timeout=...) for run_command,
    blocking network calls for search_web/search_github) that used to be
    called directly inline, on the asyncio event loop's own thread --
    for however long that shell command or network request took (up to
    its own timeout, e.g. 120s for a pytest run), the event loop itself
    could not run at all, so there was no task scheduling and nothing to
    promptly act on a SIGINT-raised KeyboardInterrupt arriving mid-call.
    Running the actual dispatch in a worker thread (asyncio.to_thread)
    keeps the event loop free the whole time a tool is running, so
    Ctrl-C's cancellation reaches the awaiting task immediately instead
    of only once the blocking call happens to return on its own.
    """
    name = tc["function"]["name"]
    try:
        args = json.loads(tc["function"].get("arguments", "{}") or "{}")
    except Exception:
        args = {}
    if show:
        show_tool_call(name, args)
    result = await asyncio.to_thread(dispatch, name, args, root)
    if show:
        show_tool_result(name, result, ok=not result.startswith("["))
    if name == "view_image" and result.startswith(VIEW_IMAGE_MARKER):
        mime, _, b64 = result[len(VIEW_IMAGE_MARKER):].partition("|")
        return [
            {"role": "tool", "tool_call_id": tc["id"],
             "content": f"[image loaded: {args.get('path', '')} — see attached]"},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]},
        ]
    return [{"role": "tool", "tool_call_id": tc["id"], "content": result}]
