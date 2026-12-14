"""Agent pipeline test: a speech_end event should drive a full turn — transcript, VLM
stream, TTS audio packets — and record a TTFAB. Uses lightweight fakes (and the real
MockVLM) so it runs in milliseconds with no models on disk."""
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


def test_agent_produces_a_turn_with_audio_and_ttfab():
    async def run():
        cfg = ServerConfig()
        bus = EventBus()
        metrics = Metrics()
        out = Outbox(lead_ms=0)                 # no pacing: send audio immediately in the test

        async def get_images(_speech_start):
            return VisualContext([])            # no camera for this test

        agent = Agent(cfg, FakeModels(), bus, metrics, out, get_images)
        agent_task = asyncio.create_task(agent.run())

        sent: list = []
        async def drain():                      # stand in for the session's sender task
            while True:
                sent.append(await out.get())
        drain_task = asyncio.create_task(drain())

        # Fire the events the VAD would publish for a short (pause-free) utterance:
        # a start, then an end carrying the whole utterance as the final tail chunk.
        bus.publish("speech_start", detection_delay_ms=64.0, stream_ms=0.0,
                    frame_client_ts=0.0)
        bus.publish("speech_end", detection_delay_ms=288.0, stream_ms=0.0,
                    frame_client_ts=0.0, utterance_ms=1000.0, forced=False,
                    audio=np.zeros(16_000, dtype=np.int16),
                    chunk=np.zeros(16_000, dtype=np.int16), chunk_speech_frames=30)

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

    jsons, sent, metrics = asyncio.run(run())
    types = [j["type"] for j in jsons]
    for expected in ("transcript_final", "turn_images", "assistant_delta",
                     "turn_audio_start", "turn_end"):
        assert expected in types, f"missing {expected}; saw {types}"

    # Audio packets were actually emitted (binary messages).
    assert any(isinstance(m, (bytes, bytearray)) for m in sent), "no audio packets sent"

    # The transcript was carried through to the model's reply.
    final = next(j for j in jsons if j["type"] == "transcript_final")
    assert final["text"] == "what colour is this"

    # TTFAB was measured and recorded.
    end = next(j for j in jsons if j["type"] == "turn_end")
    assert "first_audio" in end["timings"]
    assert metrics.counters["turns"] == 1
    assert "ttfab_ms" in metrics.summary()["latency_ms"]
