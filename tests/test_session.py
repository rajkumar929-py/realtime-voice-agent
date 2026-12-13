"""End-to-end test of the Session over a fake WebSocket.

No real socket, no model mocking: we feed the real example utterance in as binary
audio frames and assert the server (a) completes the hello/ready handshake and
(b) emits a speech_start event as JSON. This exercises receiver -> vad_worker ->
forwarder -> sender together — the whole Phase 1 ingestion path.
"""
from __future__ import annotations

import asyncio
import json
import wave

import numpy as np

from server.config import FRAME_SAMPLES, ROOT, ServerConfig
from server.protocol import Kind, encode
from server.session import Session


def _load_frames(max_frames: int) -> list[bytes]:
    """Read the example wav and cut it into FRAME_SAMPLES int16 frames (as bytes)."""
    with wave.open(str(ROOT / "data" / "en_example.wav"), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    n = min(max_frames, len(pcm) // FRAME_SAMPLES)
    return [pcm[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES].tobytes() for i in range(n)]


class FakeWS:
    """Minimal stand-in for a Starlette WebSocket: scripted inbound, captured outbound."""

    def __init__(self, inbound: list[dict]):
        self._inbound = inbound
        self._i = 0
        self._blocked = asyncio.Event()  # never set: receive() parks here when drained
        self.sent: list[tuple[str, object]] = []

    async def accept(self) -> None:
        pass

    async def receive(self) -> dict:
        if self._i < len(self._inbound):
            msg = self._inbound[self._i]
            self._i += 1
            return msg
        await self._blocked.wait()  # keep the connection "open" until the task is cancelled
        return {"type": "websocket.disconnect"}

    async def send_text(self, s: str) -> None:
        self.sent.append(("text", s))

    async def send_bytes(self, b: bytes) -> None:
        self.sent.append(("bytes", b))

    def json_types(self) -> set[str]:
        return {json.loads(m)["type"] for k, m in self.sent if k == "text"}


def test_session_handshake_and_speech_event():
    async def run() -> FakeWS:
        frames = _load_frames(max_frames=1200)  # ~38 s of audio, plenty for one turn
        inbound = [{"type": "websocket.receive", "text": json.dumps({"type": "hello"})}]
        for seq, payload in enumerate(frames):
            inbound.append({"type": "websocket.receive",
                            "bytes": encode(Kind.AUDIO_IN, seq, 0.0, payload)})
        ws = FakeWS(inbound)
        session = Session(ws, ServerConfig())
        task = asyncio.create_task(session.run())

        loop = asyncio.get_running_loop()
        deadline = loop.time() + 15
        while loop.time() < deadline:
            await asyncio.sleep(0.05)
            if {"ready", "speech_start"} <= ws.json_types():
                break
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return ws

    ws = asyncio.run(run())
    types = ws.json_types()
    assert "ready" in types, "server never answered the hello handshake"
    assert "speech_start" in types, f"no speech detected; saw {types}"
