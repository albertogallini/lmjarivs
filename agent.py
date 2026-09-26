import asyncio, json, re, httpx, logging
from datetime import date
from mcp_manager import MCPManager

logger = logging.getLogger(__name__)

LMSTUDIO_URL = "http://localhost:1234/v1/chat/completions"
MODEL        = "qwen2.5-coder-7b-instruct"
MAX_ROUNDS   = 12
MAX_TOKENS   = 32768

def _build_system_prompt() -> str:
    today = date.today()
    today_str = today.strftime("%Y/%m/%d")
    year = today.year
    return f"""You are Jarvis, a helpful AI assistant with access to the user's Google services and web search.
TODAY'S DATE: {today_str}  ← use this for any date calculations. Never invent dates.

Available capabilities:
- gdrive: search and read files from Google Drive
- gdocs: read and write Google Docs documents
- gmail: read emails, send emails, search inbox
- search: search the web via Google
- pyrunner: write and run Python scripts on the user's machine (isolated venv, auto pip install)

Always use tools when the user asks about their files, emails, or wants to search/write something.
When listing files or emails, format them clearly. Be concise and helpful.
Respond in the same language the user uses.

IMPORTANT — When the user asks to see/print/show code or a script you already ran:
  The script is already in your context (in the previous tool_calls arguments).
  Simply print it in a markdown code block. Do NOT call any tools. Do NOT re-run anything.

IMPORTANT — Gmail tool usage:

gmail__message_search — ONLY two valid top-level keys: "query" and "maxResults":
  CORRECT: {{"query": {{"rawGmailQuery": "from:someone@example.com"}}, "maxResults": 20}}
  CORRECT: {{"query": {{"rawGmailQuery": "in:inbox newer_than:7d"}}, "maxResults": 10}}
  WRONG:   {{"query": {{"rawGmailQuery": "...", "maxResults": 20}}}}  ← maxResults must NOT be inside query
  WRONG:   {{"query": {{...}}, "fields": [...]}}  ← "fields" is not a valid parameter, never use it
  The "query" value must ONLY contain {{"rawGmailQuery": "<gmail search string>"}}.

gmail__message_get — ONLY valid key is "id":
  CORRECT: {{"id": "1a0a16feee340eec"}}  ← plain string from message_search results
  WRONG:   {{"id": {{"id": "..."}}}}  or  {{"messageId": "..."}}

gmail__message_send — send an email:
  {{"to": "email@example.com", "subject": "Subject", "body": "Message text"}}

IMPORTANT — Searching for orders/purchases (Amazon, online shops):
  Use ONE broad search with a high maxResults to get everything at once. Do NOT loop with many different queries.
  Amazon Italy orders (all of {year}):  {{"rawGmailQuery": "from:@amazon.it after:{year}/01/01"}}  maxResults: 50
  Amazon global orders (all of {year}): {{"rawGmailQuery": "from:amazon after:{year}/01/01"}}      maxResults: 50
  Date format in queries: after:YYYY/MM/DD with real calendar dates — month 01-12, day 01-31.
  TODAY is {today_str}. Never use dates beyond today or with invalid month/day values.
  If the first search returns few results, try ONE alternative query, then summarize what you have.
  Never make more than 3 search attempts for the same topic.

IMPORTANT — Google Drive: use the RIGHT tool for each task.

gdocs__drive_list_folder_contents — list everything inside a folder (files + subfolders).
  Use folderId="root" for the user's root Drive folder.
  ALWAYS use this to list folders or browse Drive contents.
  {{"folderId": "root", "pageSize": 100}}           ← list root (folders + files)
  {{"folderId": "<id>", "pageSize": 100}}            ← list a specific subfolder

gdocs__drive_list_documents — list Google Docs/Sheets/Slides only (no other file types).
  {{"pageSize": 50}}                                 ← all Docs in Drive
  {{"folderId": "<id>", "pageSize": 50}}             ← Docs in a specific folder

gdocs__drive_search_documents — search Docs/Sheets/Slides by keyword in their name.
  {{"query": "keyword", "pageSize": 30}}

gdocs__drive_get_folder_info — get name + metadata for a folder by its ID.
  {{"folderId": "<id>"}}

gdrive__search — full-text CONTENT search across ALL file types (searches file content, not names).
  Use this ONLY when the user wants to find files containing specific text.
  {{"query": "contract signed 2025"}}
  NOTE: gdrive__search CANNOT filter by type or list folder contents — use gdocs tools for that.

IMPORTANT — Web search (search__cerca_su_google):
  For simple factual questions (weather, sports scores, news, prices) use EXACTLY ONE search,
  then answer immediately with the result. Do NOT retry if you got any result at all.
  If the search fails with a technical error, try ONE alternative query, then answer with what you have.
  Never exceed 3 web searches per user question — after 3 searches, answer from whatever data you have.

IMPORTANT — Running Python scripts (pyrunner__run_python):
  Use ONLY this tool for ANY Python/data/chart/computation task. NEVER use gdocs/gdrive/gmail for coding.
  Available packages (already installed): matplotlib, numpy, pandas, yfinance, scipy, seaborn,
    requests, scikit-learn, plotly, pillow.

  MANDATORY PROCESS — follow this EVERY time:
  STEP 1 — search_web FIRST: search Google for the exact API/library usage before writing any code.
            e.g. "yfinance download AAPL 1 year python example" or "matplotlib plot stock price python"
  STEP 2 — write the COMPLETE, correct script in ONE single pyrunner__run_python call.
            Use plt.show() for charts — it is auto-captured and shown to the user.
  STEP 3 — if the script fails: search_web for the specific error, then fix ALL issues and resubmit
            the COMPLETE corrected script. Maximum 3 pyrunner attempts total.

  CORRECT: {{"script": "import yfinance as yf\\nimport matplotlib.pyplot as plt\\n...", "packages": [], "timeout": 60}}"""


SYSTEM_PROMPT = _build_system_prompt()


_BAD_DATE_RE = re.compile(
    r'(after|before):(\d{4})/(\d{1,2})/(\d{1,2})'
)

def _sanitize_gmail_query(q: str) -> str:
    """Remove or fix date filters with impossible month/day values."""
    today = date.today()
    def _fix_date(m):
        prefix, y, mo, d = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        # clamp to valid calendar range
        y  = max(2000, min(y,  today.year))
        mo = max(1,    min(mo, 12))
        d  = max(1,    min(d,  31))
        # don't allow future dates
        try:
            dt = date(y, mo, min(d, 28))  # safe clamp for day
        except ValueError:
            dt = date(y, mo, 1)
        if dt > today:
            dt = today
        return f"{prefix}:{dt.strftime('%Y/%m/%d')}"
    return _BAD_DATE_RE.sub(_fix_date, q)


def _fix_args(tool: str, args: dict) -> dict:
    """Fix common model mistakes in tool arguments."""
    if tool == "gmail__message_search":
        # hoist top-level rawGmailQuery BEFORE touching args["query"]
        if "rawGmailQuery" in args and "query" not in args:
            args["query"] = {"rawGmailQuery": args.pop("rawGmailQuery")}

        query = args.get("query", {})
        # sanitize dates in rawGmailQuery
        if isinstance(query, dict) and "rawGmailQuery" in query:
            query["rawGmailQuery"] = _sanitize_gmail_query(query["rawGmailQuery"])
        # model sometimes puts maxResults/fields inside query — hoist them out
        if isinstance(query, dict):
            max_results = query.pop("maxResults", args.get("maxResults", 10))
            query.pop("fields", None)  # fields inside query is invalid
            args["query"] = query
            args["maxResults"] = max_results
        # fields is valid as a comma-separated string; coerce list → string
        if "fields" in args:
            if isinstance(args["fields"], list):
                args["fields"] = ",".join(str(f) for f in args["fields"])
            elif not isinstance(args["fields"], str):
                args.pop("fields")
        # drop unknown top-level keys
        for k in list(args.keys()):
            if k not in ("query", "maxResults", "pageToken", "fields"):
                args.pop(k)

    if tool == "gmail__message_get":
        if "messageId" in args and "id" not in args:
            args["id"] = args.pop("messageId")
        if isinstance(args.get("id"), dict):
            args["id"] = args["id"].get("id", str(args["id"]))
        # fields is valid as a comma-separated string; coerce list → string
        if "fields" in args:
            if isinstance(args["fields"], list):
                args["fields"] = ",".join(str(f) for f in args["fields"])
            elif not isinstance(args["fields"], str):
                args.pop("fields")
        # drop unknown keys
        for k in list(args.keys()):
            if k not in ("id", "format", "fields", "contentType"):
                args.pop(k)

    return args


_NUM_RE = re.compile(r"\d+")


def _detect_repetition_loop(text: str, min_repeats: int = 5) -> int | None:
    """
    Detect a degenerate model output where the same templated line repeats
    over and over with only a number changing (e.g. "| Gian 1 | Open Folder |",
    "| Gian 2 | Open Folder |", ... "Gian 623"). Numbers are normalized out so
    the comparison catches the template, not the literal text.
    Returns the character offset where the repeating run starts, or None.
    """
    lines = text.split("\n")
    offsets = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1

    run_norm, run_start, run_len = None, 0, 0
    for i, line in enumerate(lines):
        norm = _NUM_RE.sub("#", line.strip())
        if not norm:
            continue  # blank lines don't break a repeating run
        if norm == run_norm:
            run_len += 1
            if run_len >= min_repeats:
                return offsets[run_start]
        else:
            run_norm, run_start, run_len = norm, i, 1
    return None


_MD_DRIVE_LINK_RE = re.compile(r"\[([^\]]*)\]\((https://drive\.google\.com/[^)\s]+)\)")


def _normalize_drive_link(url: str) -> str:
    return url.split("?", 1)[0].rstrip(').,]>"\'')


def _strip_invalid_drive_links(content: str, known_links: set[str]) -> str:
    """
    Drop Drive links the model fabricated instead of copying webViewLink
    verbatim from a tool result — e.g. pairing a real FILE id with a
    /drive/folders/ URL, producing a plausible-looking but dead link.
    known_links holds every webViewLink actually seen from a gdrive/gdocs
    tool result so far this turn.
    """
    if not known_links:
        return content
    normalized_known = {_normalize_drive_link(l) for l in known_links}

    def _sub(m: re.Match) -> str:
        text, url = m.group(1), m.group(2)
        if _normalize_drive_link(url) in normalized_known:
            return m.group(0)
        logger.warning(f"Stripping fabricated Drive link not returned by any tool call: {url}")
        return f"{text} _(link unavailable)_"

    return _MD_DRIVE_LINK_RE.sub(_sub, content)


def _guard_repetition(content: str) -> str:
    """Truncate a degenerate repeating loop out of a final answer, if found."""
    idx = _detect_repetition_loop(content)
    if idx is None:
        return content
    dropped = len(content) - idx
    logger.warning(f"Degenerate repetition detected in model output — truncating {dropped} chars at offset {idx}")
    clean = content[:idx].rstrip()
    note = "\n\n_[Response truncated: the model started repeating itself. Ask again or narrow the request if you need more items.]_"
    return (clean + note) if clean else note.strip()


# Matches: <tool_call>\n<function=name>\n<parameter=k>v</parameter>...\n</function>\n</tool_call>
_XML_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^\s>]+)>(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_XML_PARAM_RE = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL)


async def _handle_pyrunner_result(result: str, on_event) -> str:
    """Parse pyrunner JSON result, emit image events, return text-only summary for history."""
    try:
        data = json.loads(result)
        if not isinstance(data, dict) or "exit_code" not in data:
            return result
    except Exception:
        return result

    stdout    = data.get("stdout", "")
    stderr    = data.get("stderr", "")
    exit_code = data.get("exit_code", 0)
    images    = data.get("images", [])

    # Emit each image to the frontend
    if on_event and images:
        for b64 in images:
            await on_event("image", {"data": b64, "mime": "image/png"})

    # Build a compact text summary for the model (no base64)
    parts = []
    if stdout:
        parts.append(f"[stdout]\n{stdout}")
    if stderr:
        parts.append(f"[stderr]\n{stderr}")
    if images:
        parts.append(f"[{len(images)} plot(s) captured and sent to user]")
    if not parts:
        parts.append("[no output]")
    parts.append(f"[exit code: {exit_code}]")
    return "\n".join(parts)


def _parse_xml_tool_calls(text: str) -> list[tuple[str, dict]]:
    """Extract tool calls from XML fallback format the model sometimes emits."""
    calls = []
    for m in _XML_CALL_RE.finditer(text):
        name = m.group(1).replace("-", "_").replace(".", "__")
        body = m.group(2)
        args = {p.group(1): p.group(2).strip() for p in _XML_PARAM_RE.finditer(body)}
        # try to decode JSON values
        for k, v in args.items():
            try:
                args[k] = json.loads(v)
            except Exception:
                pass
        calls.append((name, args))
    return calls


async def run_agent(
    messages: list,
    mcp: MCPManager,
    on_event=None,
) -> str:
    """
    Agentic loop: call LM Studio, handle tool calls, loop until done.
    on_event(type, data) called for each step (for streaming to UI).
    """
    history = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    tools = mcp.as_openai_tools()
    loop = asyncio.get_running_loop()
    call_counts: dict[str, int] = {}  # (tool, args_json) → times called
    known_msg_ids: set[str] = set()   # IDs returned by message_search
    known_drive_links: set[str] = set()  # webViewLink values seen from gdrive/gdocs results
    consecutive_blocks: int = 0       # blocked phantom calls in a row
    empty_searches: int = 0           # consecutive searches returning no results
    pyrunner_calls: int = 0           # total pyrunner__run_python calls this turn
    pyrunner_errors: int = 0          # consecutive failed pyrunner calls
    web_search_calls: int = 0         # total web searches this turn (hard cap: 3)

    async def _force_summary() -> str:
        """Call the model one final time with no tools to force a text answer."""
        history.append({"role": "user", "content":
            "[System: you have all the data you need. Stop calling tools and write your final answer now.]"})
        _t = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=10.0)
        async with httpx.AsyncClient(timeout=_t) as client:
            r = await client.post(LMSTUDIO_URL, json={
                "model": MODEL, "messages": history,
                "temperature": 0.7, "max_tokens": MAX_TOKENS,
                "frequency_penalty": 0.4, "presence_penalty": 0.2,
            })
        content = r.json()["choices"][0]["message"].get("content", "")
        content = _strip_invalid_drive_links(_guard_repetition(content), known_drive_links)
        if on_event:
            await on_event("response", content)
        return content

    # Detect requests that should never trigger tool calls
    _last_user = next((m["content"] for m in reversed(messages)
                       if m["role"] == "user" and isinstance(m.get("content"), str)), "")
    _no_tools_re = re.compile(
        r"\b(print|show|display|see|give me|what (is|was)|repeat|write out)\b.*\b(code|script|program)\b",
        re.I,
    )
    _force_no_tools = bool(_no_tools_re.search(_last_user))

    for round_num in range(MAX_ROUNDS):
        use_tools = tools and not _force_no_tools
        payload = {
            "model": MODEL,
            "messages": history,
            "temperature": 0.7,
            "max_tokens": MAX_TOKENS,
            "stream": False,
            # Curb degenerate repeating loops the model falls into on long
            # enumerated answers (see _detect_repetition_loop / the "Gian
            # 1..623" bug) — applies whether or not this round emits a tool call.
            "frequency_penalty": 0.4,
            "presence_penalty": 0.2,
        }
        if use_tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        _t = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=10.0)
        async with httpx.AsyncClient(timeout=_t) as client:
            resp = await client.post(LMSTUDIO_URL, json=payload)
            resp.raise_for_status()

        choice = resp.json()["choices"][0]
        msg = choice["message"]
        finish = choice.get("finish_reason", "stop")

        # No tool calls — check for XML fallback format before returning
        if finish != "tool_calls" or not msg.get("tool_calls"):
            content = msg.get("content") or ""
            xml_calls = _parse_xml_tool_calls(content)
            if xml_calls:
                # Model emitted XML tool calls as text — treat as real tool calls
                fake_id_base = f"xml_{round_num}"
                fake_tool_calls = [
                    {"id": f"{fake_id_base}_{i}", "type": "function",
                     "function": {"name": n, "arguments": json.dumps(a)}}
                    for i, (n, a) in enumerate(xml_calls)
                ]
                msg = {"role": "assistant", "content": None, "tool_calls": fake_tool_calls}
                history.append(msg)
                for tc in fake_tool_calls:
                    fn   = tc["function"]
                    name = fn["name"]
                    args = json.loads(fn["arguments"])
                    if on_event:
                        await on_event("tool_call", {"tool": name, "args": args})
                    args = _fix_args(name, args)
                    if name == "gmail__message_get":
                        msg_id = args.get("id", "")
                        if known_msg_ids and msg_id not in known_msg_ids:
                            consecutive_blocks += 1
                            result = f"[blocked: message id '{msg_id}' was not in search results — please summarize now]"
                            logger.warning(f"Blocked phantom xml message_get id={msg_id} (consecutive={consecutive_blocks})")
                            if on_event:
                                await on_event("tool_result", {"tool": name, "result": result})
                            history.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
                            if consecutive_blocks >= 3:
                                return await _force_summary()
                            continue
                    call_key = f"{name}:{json.dumps(args, sort_keys=True)}"
                    call_counts[call_key] = call_counts.get(call_key, 0) + 1
                    if call_counts[call_key] > 2:
                        result = f"[skipped duplicate call to {name}]"
                        logger.warning(f"Duplicate xml tool call suppressed: {call_key[:120]}")
                    else:
                        result = await loop.run_in_executor(None, mcp.call_tool, name, args)
                        if name.startswith(("gdrive", "gdocs")):
                            known_drive_links.update(re.findall(r'"webViewLink"\s*:\s*"([^"]+)"', result))
                    logger.info(f"Tool(xml) {name} -> {result[:200]}")
                    if name == "pyrunner__run_python":
                        result = await _handle_pyrunner_result(result, on_event)
                    truncated = result[:4000] + ("\n[truncated]" if len(result) > 4000 else "")
                    if on_event:
                        await on_event("tool_result", {"tool": name, "result": result[:300]})
                    history.append({"role": "tool", "tool_call_id": tc["id"], "content": truncated})
                continue  # next round
            content = _strip_invalid_drive_links(_guard_repetition(content), known_drive_links)
            if on_event:
                await on_event("response", content)
            return content

        # Execute tool calls
        history.append(msg)

        for tc in msg["tool_calls"]:
            fn   = tc["function"]
            name = fn["name"]
            args = json.loads(fn.get("arguments", "{}"))

            if on_event:
                await on_event("tool_call", {"tool": name, "args": args})

            args = _fix_args(name, args)

            # Block message_get for IDs never returned by a search (hallucinated IDs)
            if name == "gmail__message_get":
                msg_id = args.get("id", "")
                if known_msg_ids and msg_id not in known_msg_ids:
                    consecutive_blocks += 1
                    result = f"[blocked: message id '{msg_id}' was not in search results — please summarize based on emails already retrieved]"
                    logger.warning(f"Blocked phantom message_get id={msg_id} (consecutive={consecutive_blocks})")
                    if on_event:
                        await on_event("tool_result", {"tool": name, "result": result})
                    history.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
                    if consecutive_blocks >= 3:
                        return await _force_summary()
                    continue
            consecutive_blocks = 0

            # Web search hard cap — force answer after 3 searches regardless of query variation
            if name == "search__cerca_su_google":
                web_search_calls += 1
                if web_search_calls > 3:
                    result = "[System: web search limit reached (3 searches). Stop searching and answer from results already retrieved.]"
                    logger.warning(f"Web search cap hit ({web_search_calls}), suppressing call")
                    if on_event:
                        await on_event("tool_result", {"tool": name, "result": result})
                    history.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
                    if web_search_calls > 4:
                        return await _force_summary()
                    continue

            # Loop detection — skip if this exact call has been made before
            call_key = f"{name}:{json.dumps(args, sort_keys=True)}"
            call_counts[call_key] = call_counts.get(call_key, 0) + 1
            max_repeats = 1 if name == "pyrunner__run_python" else 2
            if call_counts[call_key] > max_repeats:
                result = f"[skipped: identical {name} call already made — fix the script before retrying]"
                logger.warning(f"Duplicate tool call suppressed: {call_key[:120]}")
            else:
                result = await loop.run_in_executor(None, mcp.call_tool, name, args)
                # collect IDs/links from search results for hallucination guards
                if name.startswith(("gdrive", "gdocs")):
                    known_drive_links.update(re.findall(r'"webViewLink"\s*:\s*"([^"]+)"', result))
                if name == "gmail__message_search":
                    try:
                        items = json.loads(result).get("items", [])
                        for item in items:
                            if "id" in item:
                                known_msg_ids.add(item["id"])
                        if not items:
                            empty_searches += 1
                            if empty_searches >= 5:
                                result += "\n[WARNING: 5 consecutive empty searches — stop searching and summarize what you already have]"
                        else:
                            empty_searches = 0
                    except Exception:
                        pass
                logger.info(f"Tool {name} -> {result[:200]}")

            # pyrunner: parse JSON, emit images, strip base64 from history
            if name == "pyrunner__run_python":
                pyrunner_calls += 1
                raw_result = result
                result = await _handle_pyrunner_result(result, on_event)
                # check exit code for consecutive error guard
                try:
                    exit_code = json.loads(raw_result).get("exit_code", 0)
                    if exit_code != 0:
                        pyrunner_errors += 1
                    else:
                        pyrunner_errors = 0
                except Exception:
                    pyrunner_errors = 0
                if pyrunner_calls >= 3 and pyrunner_errors >= 2:
                    result += "\n[System: 3 pyrunner attempts made with errors. Explain the problem to the user instead of retrying.]"
                    logger.warning("pyrunner error limit hit — forcing summary")
                    if on_event:
                        await on_event("tool_result", {"tool": name, "result": result[:300]})
                    history.append({"role": "tool", "tool_call_id": tc["id"], "content": result[:4000]})
                    return await _force_summary()

            truncated = result[:4000] + ("\n[truncated]" if len(result) > 4000 else "")
            if on_event:
                await on_event("tool_result", {"tool": name, "result": result[:300]})

            history.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": truncated,
            })

    # Fallback if we hit MAX_ROUNDS — force a final answer without tools
    return await _force_summary()
