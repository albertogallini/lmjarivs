import subprocess, json, threading, os, time, logging, requests, queue
from pathlib import Path
from typing import Optional

MCP_CALL_TIMEOUT = 180  # seconds — a stuck subprocess (readline() never
                         # returns) must not hang the caller's thread forever.

logger = logging.getLogger(__name__)


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader — no new dependency. Never overrides a var
    that's already set in the real environment (real env wins over file)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_dotenv(Path(__file__).resolve().parent / ".env")

GDRIVE_CREDS  = "/Users/albertogallini/credentials.json"
GDRIVE_TOKEN  = "/Users/albertogallini/.lmstudio/credentials/mcp-oauth/gdrive-credentials.json"
GDOCS_CLIENT_ID     = os.environ.get("GDOCS_CLIENT_ID", "")
GDOCS_CLIENT_SECRET = os.environ.get("GDOCS_CLIENT_SECRET", "")

if not GDOCS_CLIENT_ID or not GDOCS_CLIENT_SECRET:
    logger.warning(
        "GDOCS_CLIENT_ID/GDOCS_CLIENT_SECRET not set — gdocs and gmail MCP servers "
        "will fail to authenticate. Set them in a local .env file (see .env.example) "
        "or export them in your shell."
    )

MCP_CONFIGS = {
    "gdrive": {
        "command": ["npx", "-y", "@modelcontextprotocol/server-gdrive"],
        "env": {"GDRIVE_OAUTH_PATH": GDRIVE_CREDS, "GDRIVE_CREDENTIALS_PATH": GDRIVE_TOKEN},
    },
    "gdocs": {
        "command": ["npx", "-y", "mcp-gdocs"],
        "env": {"GOOGLE_CLIENT_ID": GDOCS_CLIENT_ID, "GOOGLE_CLIENT_SECRET": GDOCS_CLIENT_SECRET},
    },
    "gmail": {
        "command": ["npx", "-y", "@mcp-z/mcp-gmail"],
        "env": {"GOOGLE_CLIENT_ID": GDOCS_CLIENT_ID, "GOOGLE_CLIENT_SECRET": GDOCS_CLIENT_SECRET},
    },
    "search": {
        "command": ["/Users/albertogallini/jarvis/venv/bin/python",
                    "/Users/albertogallini/jarvis/mcp_google_server.py"],
        "env": {},
    },
    "pyrunner": {
        "command": ["/Users/albertogallini/pythonprj/lmjarvis/venv/bin/python",
                    "/Users/albertogallini/pythonprj/lmjarvis/mcp_python_runner.py"],
        "env": {},
    },
}


class MCPServer:
    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config
        self.proc: Optional[subprocess.Popen] = None
        self.lock = threading.Lock()
        self._id = 0
        self.tools: list = []

    def _next_id(self):
        self._id += 1
        return self._id

    def start(self):
        env = {**os.environ, **self.config.get("env", {})}
        self.proc = subprocess.Popen(
            self.config["command"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env
        )
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        try:
            self._initialize()
            self.tools = self._list_tools()
            logger.info(f"[{self.name}] started — {len(self.tools)} tools: {[t['name'] for t in self.tools]}")
        except Exception as e:
            logger.warning(f"[{self.name}] failed to start: {e}")

    def restart(self):
        try:
            if self.proc:
                self.proc.terminate()
        except Exception:
            pass
        time.sleep(1)
        self.start()

    def _drain_stderr(self):
        try:
            for _ in self.proc.stderr:
                pass
        except Exception:
            pass

    def _send(self, msg: dict, timeout: float = MCP_CALL_TIMEOUT) -> dict:
        data = (json.dumps(msg) + "\n").encode()
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

        # readline() has no native timeout, and a stuck subprocess would
        # otherwise block this thread (and leak it — asyncio.wait_for at the
        # caller can cancel the awaiting coroutine but can't kill a blocked
        # OS thread). Read on a helper thread and give up after `timeout`.
        q: "queue.Queue" = queue.Queue(maxsize=1)

        def _reader():
            try:
                q.put(("ok", self.proc.stdout.readline()))
            except Exception as e:
                q.put(("err", e))

        threading.Thread(target=_reader, daemon=True).start()
        try:
            kind, val = q.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"[{self.name}] no response after {timeout}s — subprocess appears stuck")
        if kind == "err":
            raise val
        if not val:
            raise ConnectionError(f"[{self.name}] subprocess closed its output (crashed?)")
        return json.loads(val)

    def _initialize(self):
        self._send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
            "protocolVersion": "2024-11-05", "capabilities": {},
            "clientInfo": {"name": "lmjarvis", "version": "1.0"},
        }})
        self.proc.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}\n')
        self.proc.stdin.flush()

    def _list_tools(self) -> list:
        resp = self._send({"jsonrpc": "2.0", "id": self._next_id(), "method": "tools/list", "params": {}})
        return resp.get("result", {}).get("tools", [])

    def call(self, tool_name: str, arguments: dict) -> str:
        # pyrunner scripts carry their own requested timeout; give the outer
        # JSON-RPC round trip enough room to cover it plus a safety margin.
        call_timeout = MCP_CALL_TIMEOUT
        if isinstance(arguments, dict) and "timeout" in arguments:
            try:
                call_timeout = max(call_timeout, float(arguments["timeout"]) + 30)
            except (TypeError, ValueError):
                pass

        with self.lock:
            try:
                if self.proc is None or self.proc.poll() is not None:
                    logger.warning(f"[{self.name}] dead — restarting")
                    self.restart()
                resp = self._send({"jsonrpc": "2.0", "id": self._next_id(),
                                   "method": "tools/call",
                                   "params": {"name": tool_name, "arguments": arguments}},
                                   timeout=call_timeout)
                if "error" in resp:
                    return f"Tool error: {resp['error'].get('message', resp['error'])}"
                content = resp.get("result", {}).get("content", [])
                return content[0].get("text", str(resp)) if content else "No result"
            except (TimeoutError, ConnectionError) as e:
                logger.warning(f"[{self.name}] {e} — restarting for next call")
                self.restart()
                return f"MCP call failed: {e}"
            except Exception as e:
                return f"MCP call failed: {e}"


# Only these tools are exposed to the model to keep prompt size manageable.
# Full tool_map is still populated for routing; add names here to expose more.
ESSENTIAL_TOOLS = {
    "gdrive__search",
    "gdocs__drive_list_folder_contents",
    "gdocs__drive_list_documents",
    "gdocs__drive_search_documents",
    "gdocs__drive_get_folder_info",
    "gdocs__drive_create_document",
    "gdocs__docs_read_document",
    "gdocs__docs_append_text",
    "gdocs__docs_replace_all_text",
    "gdocs__docs_insert_text",
    "gmail__message_search",
    "gmail__message_send",
    "gmail__message_get",
    "gmail__message_respond",
    "gmail__labels_list",
    "search__cerca_su_google",
    "pyrunner__run_python",
}


class MCPManager:
    def __init__(self):
        self.servers: dict[str, MCPServer] = {}
        self.tool_map: dict[str, tuple[MCPServer, str]] = {}
        self.all_tools: list = []      # all registered (for routing)
        self.model_tools: list = []    # curated subset sent to the model

    @staticmethod
    def _sanitize(name: str) -> str:
        return name.replace("-", "_")

    @staticmethod
    def _slim(tool: dict) -> dict:
        """Strip outputSchema and trim description to keep token count low."""
        t = {k: v for k, v in tool.items() if k != "outputSchema"}
        if "description" in t and len(t["description"]) > 120:
            t["description"] = t["description"][:120]
        return t

    def start_all(self):
        for name, cfg in MCP_CONFIGS.items():
            srv = MCPServer(name, cfg)
            srv.start()
            self.servers[name] = srv
            for t in srv.tools:
                safe_name = f"{self._sanitize(name)}__{self._sanitize(t['name'])}"
                self.tool_map[safe_name] = (srv, t["name"])
                tool_def = {**t, "name": safe_name}
                self.all_tools.append(tool_def)
                if safe_name in ESSENTIAL_TOOLS:
                    self.model_tools.append(self._slim(tool_def))

    def refresh_gdrive_token(self) -> bool:
        """
        Refresh the gdrive OAuth access token and update expiry_date in the token file.
        Returns True if the token was refreshed (caller may need to restart gdrive server).
        """
        try:
            with open(GDRIVE_CREDS) as f:
                client = json.load(f)["installed"]
            with open(GDRIVE_TOKEN) as f:
                tok = json.load(f)

            # Check if current access_token is still fresh (> 5 min margin)
            expiry_ms = tok.get("expiry_date", 0)
            if expiry_ms > (time.time() + 300) * 1000:
                return False   # still valid, no refresh needed

            r = requests.post("https://oauth2.googleapis.com/token", data={
                "client_id": client["client_id"], "client_secret": client["client_secret"],
                "refresh_token": tok["refresh_token"], "grant_type": "refresh_token",
            }, timeout=10)
            new = r.json()
            if "access_token" in new:
                tok["access_token"] = new["access_token"]
                # Update expiry_date so the MCP server's OAuth2 client doesn't try to
                # re-refresh an already-valid token (googleapis checks expiry_date).
                expires_in = int(new.get("expires_in", 3600))
                tok["expiry_date"] = int((time.time() + expires_in) * 1000)
                with open(GDRIVE_TOKEN, "w") as f:
                    json.dump(tok, f)
                logger.info(f"gdrive token refreshed, expires in {expires_in}s")
                return True
            else:
                logger.warning(f"Token refresh returned no access_token: {new}")
                return False
        except Exception as e:
            logger.warning(f"Token refresh failed: {e}")
            return False

    def call_tool(self, prefixed_name: str, arguments: dict) -> str:
        if prefixed_name.startswith("gdrive_"):
            refreshed = self.refresh_gdrive_token()
            if refreshed:
                # Restart the gdrive server so it picks up the new token from disk.
                # The googleapis Node client reads credentials once at startup,
                # so a stale expiry_date causes all calls to fail with invalid_request.
                srv = self.servers.get("gdrive")
                if srv:
                    logger.info("Restarting gdrive server after token refresh")
                    srv.restart()
                    # Re-register tools after restart
                    for t in srv.tools:
                        safe_name = f"{self._sanitize('gdrive')}__{self._sanitize(t['name'])}"
                        self.tool_map[safe_name] = (srv, t["name"])
        if prefixed_name not in self.tool_map:
            return f"Unknown tool: {prefixed_name}"
        srv, orig = self.tool_map[prefixed_name]
        return srv.call(orig, arguments)

    def as_openai_tools(self) -> list:
        return [{"type": "function", "function": t} for t in self.model_tools]
