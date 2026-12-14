"""Agent pipeline tests: a turn runs transcript -> VLM -> TTS -> audio with a TTFAB,
and a speculation started at a pause is committed when the user stops. Uses lightweight
fakes (and the real MockVLM), so it runs in milliseconds with no models on disk."""
from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from server.agent import Agent
from server.config import ServerConfig
from server.events import EventBus
from server.llm import MockVLM
from server.metrics import Metrics
from server.outbox import Outbox
from server.vision import VisualContext


class FakeASR:
    name = "fake-asr"

    def transcribe(self, audio):
        return "what colour is this"


class FakeTTS:
    name = "fake-tts"
    sample_rate = 24_000

    def synthesize(self, text):
        return np.zeros(2400, dtype=np.int16)   # 100 ms of (silent) audio per clause


class FakeModels:
    def __init__(self):
        self.asr = FakeASR()
        self.vlm = MockVLM(ttft_ms=5, tokens_per_s=2000)   # fast, for the test
        self.tts = FakeTTS()
        self.asr_exec = ThreadPoolExecutor(1)
        self.tts_exec = ThreadPoolExecutor(1)

    def describe(self):
        return {"asr": self.asr.name, "vlm": self.vlm.name, "tts": self.tts.name,
                "tts_sample_rate": self.tts.sample_rate}


def drive(events):
    """Run the agent, publish `events` (name, data) onto its bus, and collect everything
    sent until a turn_end arrives. Returns (parsed JSON messages, raw sent list, metrics)."""
    async def run():
        bus = EventBus()
        metrics = Metrics()
        out = Outbox(lead_ms=0)                 # no pacing: audio goes out immediately

        async def get_images(_speech_start):
            return VisualContext([])            # no camera for this test

        agent = Agent(ServerConfig(), FakeModels(), bus, metrics, out, get_images)
        agent_task = asyncio.create_task(agent.run())

        sent: list = []
        async def drain():
            while True:
                sent.append(await out.get())
        drain_task = asyncio.create_task(drain())

        for name, data in events:
            bus.publish(name, **data)
            await asyncio.sleep(0.01)           # let the agent act on each, in order

        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10
        jsons: list = []
        while loop.time() < deadline:
            await asyncio.sleep(0.02)
            jsons = [json.loads(m) for m in sent if isinstance(m, str)]
            if any(j["type"] == "turn_end" for j in jsons):
                break

        agent_task.cancel()
        drain_task.cancel()
        await asyncio.gather(agent_task, drain_task, return_exceptions=True)
        return jsons, sent, metrics

    return asyncio.run(run())


def _common(**extra):
    return {"detection_delay_ms": 288.0, "stream_ms": 0.0, "frame_client_ts": 0.0, **extra}


def test_agent_produces_a_turn_with_audio_and_ttfab():
    # A short (pause-free) utterance: start, then end carrying the whole thing as the tail.
    jsons, sent, metrics = drive([
        ("speech_start", _common(detection_delay_ms=64.0)),
        ("speech_end", _common(utterance_ms=1000.0, forced=False,
                               audio=np.zeros(16_000, dtype=np.int16),
                               chunk=np.zeros(16_000, dtype=np.int16),
                               chunk_speech_frames=30)),
    ])
    types = [j["type"] for j in jsons]
    for expected in ("transcript_final", "turn_images", "assistant_delta",
                     "turn_audio_start", "turn_end"):
        assert expected in types, f"missing {expected}; saw {types}"
    assert any(isinstance(m, (bytes, bytearray)) for m in sent), "no audio packets sent"

    final = next(j for j in jsons if j["type"] == "transcript_final")
    assert final["text"] == "what colour is this"

    end = next(j for j in jsons if j["type"] == "turn_end")
    assert "first_audio" in end["timings"]
    assert metrics.counters["turns"] == 1
    assert metrics.counters.get("no_speculation") == 1   # no pause -> no speculation
    assert "ttfab_ms" in metrics.summary()["latency_ms"]


def test_speculation_at_a_pause_is_committed_when_the_user_stops():
    # A pause hands over the speech; the end adds only silence (chunk_speech_frames=0),
    # so the speculation generated from the whole utterance and is committed.
    jsons, sent, metrics = drive([
        ("speech_start", _common(detection_delay_ms=64.0)),
        ("speech_pause", _common(chunk=np.zeros(20_000, dtype=np.int16),
                                 chunk_speech_frames=40)),
        ("speech_end", _common(utterance_ms=1500.0, forced=False,
                               audio=np.zeros(20_000, dtype=np.int16),
                               chunk=np.zeros(5_000, dtype=np.int16),
                               chunk_speech_frames=0)),
    ])
    types = [j["type"] for j in jsons]
    assert "turn_end" in types
    assert any(isinstance(m, (bytes, bytearray)) for m in sent), "no audio packets sent"
    assert metrics.counters.get("speculative_hit") == 1
    assert metrics.counters.get("turns") == 1
    # The committed turn's transcript came from the pause chunk.
    final = next(j for j in jsons if j["type"] == "transcript_final")
    assert final["text"] == "what colour is this"
