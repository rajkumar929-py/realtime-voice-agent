"""End-to-end latency benchmark.

Drives the *real* server pipeline — Session -> StreamingVAD -> Agent -> Outbox — over a
paced in-memory WebSocket, feeding real speech from data/en_example.wav at real time.
No uvicorn, no network: the only thing left out is the socket itself, which is not what
we are measuring.

It reports the metric that defines a conversational agent: TTFAB (time-to-first-audio-byte,
measured by the server from the true end of speech to the first audio packet), under three
pipeline configurations, and the barge-in pause/flush latency.

    ASR at end of turn          (relay)        -- the naive baseline
    + incremental ASR           (incremental)  -- transcribe while the user talks
    + speculative start         (speculative)  -- generate while the user talks

Run (with the project's reference interpreter):
    /home/raj/projects/asr/.venv/bin/python -m tools.bench_e2e --trials 6
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # models are local; never hit the network

import argparse
import asyncio
import json
import logging
import statistics
import time
import wave
from dataclasses import replace

import numpy as np

from server.config import FRAME_MS, FRAME_SAMPLES, ROOT, ServerConfig, load_config
from server.protocol import Kind, encode
from server.session import Session

logging.getLogger().setLevel(logging.WARNING)
FRAME_SEC = FRAME_MS / 1000.0


# --------------------------------------------------------------------------- fake socket
class PacedWS:
    """A WebSocket stand-in whose inbound frames are supplied by the bench at real time,
    and whose outbound messages are captured with a send timestamp."""

    def __init__(self):
        self.q: asyncio.Queue = asyncio.Queue()
        self.sent: list[tuple[float, str, object]] = []   # (perf_counter, "text"|"bytes", msg)

    async def accept(self) -> None:
        pass

    async def receive(self) -> dict:
        return await self.q.get()

    async def send_text(self, s: str) -> None:
        self.sent.append((time.perf_counter(), "text", s))

    async def send_bytes(self, b: bytes) -> None:
        self.sent.append((time.perf_counter(), "bytes", b))

    # producers (called by the bench)
    def hello(self) -> None:
        self.q.put_nowait({"type": "websocket.receive", "text": json.dumps({"type": "hello"})})

    def audio(self, seq: int, payload: bytes) -> None:
        self.q.put_nowait({"type": "websocket.receive",
                           "bytes": encode(Kind.AUDIO_IN, seq, 0.0, payload)})

    def jsons(self):
        return [(t, json.loads(m)) for t, k, m in self.sent if k == "text"]


# --------------------------------------------------------------------------- helpers
def load_pcm() -> np.ndarray:
    with wave.open(str(ROOT / "data" / "en_example.wav"), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def frames_of(pcm: np.ndarray) -> list[bytes]:
    n = len(pcm) // FRAME_SAMPLES
    return [pcm[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES].tobytes() for i in range(n)]


def silence_frames(n: int) -> list[bytes]:
    return [bytes(FRAME_SAMPLES * 2)] * n


async def feed(ws: PacedWS, frames: list[bytes], start_seq: int = 0,
               realtime: bool = True) -> int:
    for i, f in enumerate(frames):
        ws.audio(start_seq + i, f)
        if realtime:
            await asyncio.sleep(FRAME_SEC)
    return start_seq + len(frames)


async def wait_until(pred, timeout: float) -> bool:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        if pred():
            return True
        await asyncio.sleep(0.01)
    return False


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round((p / 100) * (len(xs) - 1)))))
    return xs[k]


# --------------------------------------------------------------------------- trials
async def ttfab_trial(cfg: ServerConfig, models, utt: list[bytes]) -> float | None:
    """Feed one utterance + trailing silence; return the first turn's TTFAB (ms)."""
    ws = PacedWS()
    ws.hello()
    session = Session(ws, cfg, models=models)
    task = asyncio.create_task(session.run())
    try:
        await feed(ws, utt + silence_frames(20))        # ~0.64 s trailing silence ends the turn
        ok = await wait_until(
            lambda: any(j["type"] == "turn_audio_start" for _, j in ws.jsons()), timeout=15)
        if not ok:
            return None
        start = next(j for _, j in ws.jsons() if j["type"] == "turn_audio_start")
        return start["ttfab_ms"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def barge_trial(cfg: ServerConfig, models, utt: list[bytes],
                      barge: list[bytes]) -> tuple[float, float] | None:
    """Start a reply, then interrupt it. Return (onset->pause, onset->flush) ms."""
    ws = PacedWS()
    ws.hello()
    session = Session(ws, cfg, models=models)
    task = asyncio.create_task(session.run())
    try:
        seq = await feed(ws, utt + silence_frames(20))
        if not await wait_until(lambda: any(k == "bytes" for _, k, _ in ws.sent), timeout=15):
            return None                                  # reply never started
        await asyncio.sleep(0.4)                         # let it play a little
        t0 = time.perf_counter()
        await feed(ws, barge, start_seq=seq)
        await wait_until(
            lambda: any(j["type"] == "playback_flush" and t >= t0 for t, j in ws.jsons()),
            timeout=5)
        after = [(t, j["type"]) for t, j in ws.jsons() if t >= t0]
        pause = next((t for t, ty in after if ty == "playback_pause"), None)
        flush = next((t for t, ty in after if ty == "playback_flush"), None)
        if pause is None or flush is None:
            return None
        return (pause - t0) * 1000, (flush - t0) * 1000
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


# --------------------------------------------------------------------------- drivers
def make_cfg(mode: str) -> ServerConfig:
    cfg = load_config()           # defaults + any VA_* environment overrides
    if mode == "relay":           # no incremental ASR (disable pauses), no speculation
        cfg = replace(cfg, vad=replace(cfg.vad, pause_ms=10 ** 9),
                      agent=replace(cfg.agent, speculative=False))
    elif mode == "incremental":   # incremental ASR, but start the turn only at the end
        cfg = replace(cfg, agent=replace(cfg.agent, speculative=False))
    elif mode == "speculative":   # full pipeline
        pass
    else:
        raise ValueError(mode)
    return cfg


def build_models(args):
    """ASR/TTS always run locally; the VLM is either the deterministic mock or a real
    OpenAI-compatible endpoint (e.g. vLLM reached over a tunnel) -- the rebuild's own
    pipeline, measured against a real model."""
    from server.agent import Models

    cfg = load_config()                              # defaults + any VA_* env overrides
    if args.vlm == "openai":
        cfg = replace(cfg, llm=replace(cfg.llm, backend="openai",
                                       base_url=args.base_url, model=args.model,
                                       api_key=args.api_key))
    models = Models(cfg)
    models.warmup()                                  # warms local ASR + TTS
    return models


async def run(args) -> None:
    print("loading models (this is the one-time warmup)...")
    t = time.perf_counter()
    models = build_models(args)
    print(f"  ready in {time.perf_counter() - t:.1f}s: {models.describe()}\n")

    pcm = load_pcm()
    secs = len(pcm) / 16000
    # Cut `trials` windows of ~`window` s of speech, evenly spaced across the clip.
    window = args.window
    span = max(1.0, secs - window - 1.0)
    offsets = [span * i / max(1, args.trials - 1) for i in range(args.trials)]
    utts = [frames_of(pcm[int(o * 16000):int((o + window) * 16000)]) for o in offsets]

    if args.vlm == "openai":                         # prime the connection + vLLM cache
        print("priming the remote VLM (first call discarded)...")
        await ttfab_trial(make_cfg("speculative"), models, utts[0])

    print(f"TTFAB over {args.trials} utterances of ~{window:.1f}s "
          f"(server-measured, ms after end of speech):\n")
    print(f"  {'pipeline':<14}{'p50':>8}{'p90':>8}{'max':>8}{'mean':>8}")
    results = {}
    for mode in ("relay", "incremental", "speculative"):
        cfg = make_cfg(mode)
        vals = []
        for utt in utts:
            v = await ttfab_trial(cfg, models, utt)
            if v is not None:
                vals.append(v)
        results[mode] = vals
        print(f"  {mode:<14}{pct(vals,50):>8.1f}{pct(vals,90):>8.1f}"
              f"{max(vals):>8.1f}{statistics.mean(vals):>8.1f}")

    # Speculative start pays off most on a longer utterance that contains a natural
    # mid-sentence pause (the common case in real speech): the reply is generated during
    # the pause and released the instant the user stops.
    print("\nLong utterance with a mid-sentence pause (ms after end of speech):\n")
    a = pcm[int(0.0 * 16000):int(1.3 * 16000)]
    b = pcm[int(2.0 * 16000):int(3.3 * 16000)]
    gap = np.zeros(int(0.15 * 16000), dtype=np.int16)        # 150 ms: a pause, not an endpoint
    long_utt = frames_of(np.concatenate([a, gap, b]))
    for mode in ("incremental", "speculative"):
        v = await ttfab_trial(make_cfg(mode), models, long_utt)
        print(f"  {mode:<14}{(v if v is not None else float('nan')):>8.1f}")

    # Barge-in: one representative interruption.
    print("\nBarge-in latency (server-measured, ms from first interrupting frame):\n")
    utt = frames_of(pcm[:int(1.6 * 16000)])
    barge = frames_of(pcm[int(5 * 16000):int(7 * 16000)])
    b = await barge_trial(make_cfg("speculative"), models, utt, barge)
    if b:
        print(f"  onset -> pause playback : {b[0]:6.1f} ms")
        print(f"  onset -> flush (cancel) : {b[1]:6.1f} ms   (target < 150)")
    else:
        print("  (barge-in trial inconclusive; re-run on a quiet machine)")

    print("\nDone. These are the numbers to cite in the report.")


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end TTFAB + barge-in benchmark.")
    ap.add_argument("--trials", type=int, default=6, help="utterances per configuration")
    ap.add_argument("--window", type=float, default=2.2, help="seconds of speech per utterance")
    ap.add_argument("--vlm", choices=("mock", "openai"), default="mock",
                    help="mock (local, reproducible) or openai (a real vLLM endpoint)")
    ap.add_argument("--base-url", default="http://localhost:8001",
                    help="OpenAI-compatible base URL (no /v1), e.g. the cloudflared tunnel")
    ap.add_argument("--model", default="vlm", help="served model name")
    ap.add_argument("--api-key", default="none")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
