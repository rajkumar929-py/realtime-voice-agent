"""Turn manager (Phase 3 core): transcript -> VLM stream -> clause chunks -> TTS -> audio.

The stages OVERLAP — this is "overlap, don't relay" made real. The VLM keeps generating
while the first clause is being synthesized, and the first clause is sent while later ones
are still being synthesized:

    VLM tokens ──► ClauseChunker ──► tts_q ──► TTS worker ──► AUDIO_OUT packets
                                              (own thread)

Each turn stamps every stage, all relative to the true end of speech. TTFAB is the time
from "user stopped talking" to the first audio packet handed to the outbox.

(Speculative start, VLM prefill/prewarm, and barge-in are added in later commits; this is
the straightforward pipeline they optimise.)
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .asr import ASRBackend, IncrementalTranscriber, load_asr
from .config import SAMPLE_RATE, ServerConfig
from .events import Event, EventBus, now_ms
from .llm import SYSTEM_PROMPT, Message, VLMBackend, load_vlm
from .metrics import Metrics
from .outbox import Outbox
from .protocol import Kind, encode
from .tts import ClauseChunker, TTSBackend, load_tts
from .vision import VisualContext

log = logging.getLogger("agent")


class Models:
    """Loaded once per process and shared by every session. Each model gets its own
    worker thread, so calls to it are serialised and never block the event loop."""

    def __init__(self, cfg: ServerConfig):
        self.asr: ASRBackend = load_asr(cfg.asr)
        self.vlm: VLMBackend = load_vlm(cfg.llm)
        self.tts: TTSBackend = load_tts(cfg.tts)
        self.asr_exec = ThreadPoolExecutor(1, thread_name_prefix="asr")
        self.tts_exec = ThreadPoolExecutor(1, thread_name_prefix="tts")

    def warmup(self) -> None:
        """First ONNX/CUDA calls are slow; pay that once at startup, not on turn 1. Each
        model is warmed on the very thread that will later run it."""
        self.asr_exec.submit(self.asr.transcribe, np.zeros(SAMPLE_RATE, np.int16)).result()
        self.tts_exec.submit(self.tts.synthesize, "Hello there.").result()

    def describe(self) -> dict:
        return {"asr": self.asr.name, "vlm": self.vlm.name, "tts": self.tts.name,
                "tts_sample_rate": self.tts.sample_rate}


@dataclass
class Turn:
    id: int
    speech_end_ms: float          # server time the user actually stopped speaking
    user_text: str = ""
    generated: str = ""           # full VLM output
    spoken: list[str] = field(default_factory=list)  # chunks whose audio was sent
    audio_ms: float = 0.0
    marks: dict[str, float] = field(default_factory=dict)

    def mark(self, name: str) -> float:
        """Stamp a stage the first time it happens (later calls are no-ops)."""
        return self.marks.setdefault(name, now_ms())

    def timings(self) -> dict[str, float]:
        """Each stage in ms after the true end of speech (TTFAB is timings['first_audio'])."""
        return {k: round(v - self.speech_end_ms, 1) for k, v in self.marks.items()}


class Agent:
    def __init__(self, cfg: ServerConfig, models: Models, bus: EventBus, metrics: Metrics,
                 out: Outbox, get_images: Callable[[float | None], Awaitable[VisualContext]]):
        self.cfg = cfg
        self.models = models
        self.bus = bus
        self.metrics = metrics
        self.out = out
        self.get_images = get_images
        self.history: list[Message] = []
        self.transcriber = IncrementalTranscriber(models.asr, models.asr_exec)
        self._events = bus.subscribe("speech_start", "speech_pause", "speech_end")
        self._turn_task: asyncio.Task | None = None
        self._turn_seq = 0
        self._out_seq = 0

    async def run(self) -> None:
        try:
            while True:
                ev = await self._events.get()
                if ev.name == "speech_start":
                    self.transcriber.reset()          # a fresh utterance begins
                elif ev.name == "speech_pause":
                    self._add_chunk(ev)               # transcribe the speech so far, now
                elif ev.name == "speech_end":
                    self._on_speech_end(ev)
        finally:
            # Session over (client gone): stop generating for a dead socket.
            if self._turn_task and not self._turn_task.done():
                self._turn_task.cancel()
                await asyncio.gather(self._turn_task, return_exceptions=True)

    def _send_json(self, **msg) -> None:
        self.out.put_json(json.dumps(msg))

    def _add_chunk(self, ev: Event) -> None:
        # Incremental ASR: transcribe the speech up to this pause while the user talks on.
        self.transcriber.add_chunk(ev.data["chunk"], ev.data["chunk_speech_frames"])

    def _on_speech_end(self, ev: Event) -> None:
        # A new utterance supersedes any turn still being produced.
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        self._turn_seq += 1
        turn = Turn(self._turn_seq, speech_end_ms=ev.t - ev.data["detection_delay_ms"])
        turn.marks["vad_end"] = ev.t
        self._turn_task = asyncio.create_task(
            self._run_turn(turn, ev.data["chunk"], ev.data["chunk_speech_frames"]))

    async def _run_turn(self, turn: Turn, tail: np.ndarray, tail_speech: int) -> None:
        tts_q: asyncio.Queue[str | None] = asyncio.Queue()
        tts_task: asyncio.Task | None = None
        try:
            # 1. Finish transcription: await the pause-chunks already running, plus the
            #    short tail. The bulk was done while the user was still speaking.
            text = (await self.transcriber.finish(tail, tail_speech)).strip()
            turn.mark("asr_done")
            if not text:
                self._send_json(type="turn_skipped", turn=turn.id, reason="empty transcript")
                return
            turn.user_text = text
            self._send_json(type="transcript_final", turn=turn.id, text=text)

            # 2. Pick the images for this question.
            visual = await self.get_images(None)
            turn.mark("images_selected")
            self._send_json(type="turn_images", turn=turn.id, tokens=visual.tokens,
                            images=[{"seq": i.seq, "role": i.role, "tokens": i.tokens}
                                    for i in visual.images])

            # 3. Stream the VLM; feed clauses to TTS as they form (the overlap).
            messages = self._build_messages(text, visual)
            turn.mark("llm_start")
            tts_task = asyncio.create_task(self._tts_worker(turn, tts_q))
            chunker = ClauseChunker(first_max_words=self.cfg.tts.first_clause_max_words)
            async for delta in self.models.vlm.stream(messages):
                turn.mark("llm_first_token")
                turn.generated += delta
                self._send_json(type="assistant_delta", turn=turn.id, text=delta)
                for chunk in chunker.feed(delta):
                    turn.mark("first_chunk")
                    tts_q.put_nowait(chunk)
            for chunk in chunker.flush():
                turn.mark("first_chunk")
                tts_q.put_nowait(chunk)
            turn.mark("llm_done")

            tts_q.put_nowait(None)          # signal end of text to the TTS worker
            await tts_task
            turn.mark("audio_done")
            self._finish(turn)
        except asyncio.CancelledError:
            if tts_task:
                tts_task.cancel()
            raise
        except Exception:
            log.exception("turn %s failed", turn.id)
            self._send_json(type="turn_error", turn=turn.id)
            if tts_task:
                tts_task.cancel()

    def _build_messages(self, text: str, visual: VisualContext) -> list[Message]:
        """Images go only with the newest question, so old frames never pile up in
        context. The note (which mentions times) comes after the images."""
        keep = self.cfg.llm.history_turns * 2
        prompt = f"{visual.describe(now_ms())}\n{text}" if visual.images else text
        return ([Message("system", SYSTEM_PROMPT)] + self.history[-keep:]
                + [Message("user", prompt, [i.jpeg for i in visual.images])])

    async def _tts_worker(self, turn: Turn, q: asyncio.Queue[str | None]) -> None:
        tts = self.models.tts
        loop = asyncio.get_running_loop()
        frame = tts.sample_rate * self.cfg.tts.out_frame_ms // 1000   # samples per packet
        while (chunk := await q.get()) is not None:
            turn.mark("tts_start")
            audio = await loop.run_in_executor(self.models.tts_exec, tts.synthesize, chunk)
            if len(audio) == 0:
                continue
            for i in range(0, len(audio), frame):
                slice_ = audio[i:i + frame]
                self._out_seq += 1
                pkt = encode(Kind.AUDIO_OUT, self._out_seq, now_ms(), slice_.tobytes())
                dur_ms = len(slice_) * 1000 / tts.sample_rate
                if "first_audio" not in turn.marks:   # first byte out = TTFAB
                    turn.mark("first_audio")
                    self._send_json(type="turn_audio_start", turn=turn.id,
                                    ttfab_ms=round(turn.marks["first_audio"] - turn.speech_end_ms, 1))
                self.out.put_audio(pkt, dur_ms)
                turn.audio_ms += dur_ms
            turn.spoken.append(chunk)

    def _finish(self, turn: Turn) -> None:
        said = " ".join(turn.spoken)
        self.history += [Message("user", turn.user_text), Message("assistant", said)]
        t = turn.timings()
        for name in ("asr_done", "llm_first_token", "first_chunk", "first_audio"):
            if name in t:
                self.metrics.observe(f"turn_{name}_ms", t[name])
        if "first_audio" in t:
            self.metrics.observe("ttfab_ms", t["first_audio"])
        self.metrics.inc("turns")
        self._send_json(type="turn_end", turn=turn.id, timings=t, text=said,
                        generated=turn.generated, audio_ms=round(turn.audio_ms))
        log.info("turn %d %s | %r -> %r", turn.id, t, turn.user_text, turn.generated)
