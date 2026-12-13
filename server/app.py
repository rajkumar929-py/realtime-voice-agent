"""HTTP + WebSocket entry point.

    GET  /          the browser client
    GET  /healthz   liveness probe
    GET  /metrics   latency histograms + counters (TTFAB, per-stage timings, ...)
    WS   /ws        one streaming Session per connection

Models are loaded once at startup and shared by every session. Set VA_PIPELINE=0 to run
transport + VAD + vision only, with no models — handy for transport tests and CI.
"""
from __future__ import annotations

import logging
import os

# Never block startup on a network fetch: models are expected to be present locally.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from .config import ROOT, load_config
from .metrics import METRICS

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("app")
cfg = load_config()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("VA_PIPELINE", "1") != "0":
        from .agent import Models
        t = time.perf_counter()
        models = Models(cfg)
        models.warmup()                         # pay the slow first-call cost now
        app.state.models = models
        log.info("models ready in %.1fs: %s", time.perf_counter() - t, models.describe())
    yield


app = FastAPI(title="Realtime multimodal voice agent", lifespan=lifespan)


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.get("/metrics")
def metrics() -> dict:
    return METRICS.summary()


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    from .session import Session

    models = getattr(ws.app.state, "models", None)
    await ws.accept()
    await Session(ws, cfg, models=models).run()


# Serve the browser client at / if it has been built. Mounted last so it can't shadow
# the routes above.
_client_dir = ROOT / "client"
if _client_dir.is_dir():
    app.mount("/", StaticFiles(directory=_client_dir, html=True), name="client")


def main() -> None:
    import uvicorn

    uvicorn.run("server.app:app", host=cfg.host, port=cfg.port,
                ws_max_size=cfg.max_message_bytes, log_level="info")


if __name__ == "__main__":
    main()
