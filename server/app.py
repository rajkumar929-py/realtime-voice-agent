"""HTTP + WebSocket entry point.

    GET  /          the browser client (served once client/ exists)
    GET  /healthz   liveness probe
    WS   /ws        one streaming Session per connection (see session.py, protocol.py)

Phase 1 carries no models: this is pure transport + VAD. The heavier stages are added
to the Session in later phases; this file barely changes.
"""
from __future__ import annotations

import logging
import os

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from .config import ROOT, load_config

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

cfg = load_config()
app = FastAPI(title="Realtime multimodal voice agent")


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    # Imported lazily so the heavy numpy/onnx import happens on first connect, not at
    # module import (keeps tests that only touch config/protocol fast).
    from .session import Session

    await ws.accept()
    await Session(ws, cfg).run()


# Serve the browser client at / if it has been built yet. Mounted last so it can't
# shadow the routes above.
_client_dir = ROOT / "client"
if _client_dir.is_dir():
    app.mount("/", StaticFiles(directory=_client_dir, html=True), name="client")


def main() -> None:
    import uvicorn

    uvicorn.run("server.app:app", host=cfg.host, port=cfg.port,
                ws_max_size=cfg.max_message_bytes, log_level="info")


if __name__ == "__main__":
    main()
