import asyncio, json, logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from mcp_manager import MCPManager
from agent import run_agent

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

AGENT_TURN_TIMEOUT = 900  # seconds — safety net so a stuck MCP server or LM
                          # Studio call surfaces as an error instead of
                          # hanging the websocket (and the UI) forever.

mcp = MCPManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting MCP servers...")
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, mcp.start_all)
    logger.info(f"MCP ready — {len(mcp.all_tools)} tools available")
    yield
    logger.info("Shutting down")


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/tools")
async def list_tools():
    return {"tools": [t["name"] for t in mcp.model_tools]}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    conversation: list = []

    async def send(type_: str, data):
        await ws.send_json({"type": type_, "data": data})

    await send("ready", {"tools": [t["name"] for t in mcp.all_tools]})

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)

            if msg.get("type") == "message":
                user_text = msg["content"]
                conversation.append({"role": "user", "content": user_text})
                await send("thinking", {})

                async def on_event(type_, data):
                    await send(type_, data)

                loop = asyncio.get_event_loop()
                try:
                    answer = await asyncio.wait_for(
                        run_agent(conversation.copy(), mcp, on_event),
                        timeout=AGENT_TURN_TIMEOUT,
                    )
                    conversation.append({"role": "assistant", "content": answer})
                    await send("done", {"content": answer})
                except asyncio.TimeoutError:
                    logger.error(f"Agent turn exceeded {AGENT_TURN_TIMEOUT}s — aborting")
                    await send("error", {"message":
                        f"The request took longer than {AGENT_TURN_TIMEOUT // 60} minutes and was aborted "
                        "(likely a stuck MCP server or LM Studio). Try again, or check the server logs."})
                except Exception as e:
                    logger.error(f"Agent error: {e}", exc_info=True)
                    msg = str(e).strip() or type(e).__name__
                    await send("error", {"message": msg})

            elif msg.get("type") == "reset":
                conversation.clear()
                await send("reset", {})

    except WebSocketDisconnect:
        logger.info("Client disconnected")
