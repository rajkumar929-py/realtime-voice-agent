"""One client connection, as a set of independent async tasks.

This is the "streaming ingestion" half of Phase 1. A Session owns one WebSocket and
runs several tasks that hand work to each other through queues and the event bus — no
task ever blocks another:

    receiver     WebSocket -> audio_q / video_q      (just routes bytes, never computes)
    vad_worker   audio_q -> StreamingVAD -> event bus (speech_start / speech_end / level)
    video_worker video_q -> (Phase 2 will analyse)    (for now: count, keep the latest)
    forwarder    event bus -> send queue              (user-visible events, as JSON)
    sender       send queue -> WebSocket              (THE single writer to the socket)
    stats_ticker periodic transport/queue health report

Two policies from config.py show up here concretely:
  * audio is LOSSLESS — if we fall behind, we stop reading the socket and let TCP slow
    the client (backpressure); we never throw audio away.
  * video is LOSSY   — if the video queue is full, we drop the OLDEST frame, because a
    stale video frame is worthless; only the freshest matters.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from starlette.websockets import WebSocket, WebSocketDisconnect

from .agent import Agent, Models
from .config import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, ServerConfig
from .events import EventBus, now_ms
from .metrics import METRICS, Metrics
from .outbox import Outbox
from .protocol import Kind, Packet, ProtocolError, decode
from .vad import EventType, StreamingVAD
from .vision import Frame, FrameSelector, KeyframeBuffer, VisualContext, analyze

log = logging.getLogger("session")

# Events the browser cares about and we forward as JSON.
CLIENT_EVENTS = ("speech_start", "speech_end", "vad_level")
AUDIO_FRAME_BYTES = FRAME_SAMPLES * 2          # int16 => 2 bytes/sample
MAX_GAP_FILL_FRAMES = 32                        # ~1 s; a bigger gap = treat as a restart
LEVEL_EVERY_FRAMES = 3                          # ~10 Hz level-meter updates to the client
# Frame analysis is a few ms of CPU: keep it off the event loop (which runs the VAD).
# One thread is plenty at a few frames/second, and it serialises analyze + keyframes.add.
VISION_EXECUTOR = ThreadPoolExecutor(1, thread_name_prefix="vision")


@dataclass(slots=True)
class Inbound:
    packet: Packet
    arrived: float            # server clock (ms) when the frame arrived
    synthetic: bool = False   # True = silence we fabricated to cover a lost packet


class Session:
    def __init__(self, ws: WebSocket, cfg: ServerConfig, models: Models | None = None,
                 metrics: Metrics = METRICS):
        self.id = uuid.uuid4().hex[:8]
        self.ws = ws
        self.cfg = cfg
        self.models = models
        self.metrics = metrics
        self.bus = EventBus()
        # Subscribe *before* any task runs, so no early event is published to nobody.
        self._client_events = self.bus.subscribe(*CLIENT_EVENTS, maxsize=64)
        self.vad = StreamingVAD(cfg.vad)
        self.audio_q: asyncio.Queue[Inbound] = asyncio.Queue(cfg.audio_queue_frames)
        self.video_q: asyncio.Queue[Inbound] = asyncio.Queue(cfg.video_queue_frames)
        # The ONE place anything is written to the socket from: control (JSON) + paced audio.
        self.outbox = Outbox()
        self._next_seq: dict[Kind, int] = {}
        # Phase 2 vision: analyse frames, select keyframes, keep a budget-aware buffer.
        self.selector = FrameSelector(cfg.vision)
        self.keyframes = KeyframeBuffer(cfg.vision)
        self.latest_frame: Frame | None = None   # the most recent analysed frame
        # Phase 3 agent: present only when models are loaded (absent in transport-only mode).
        self.agent = Agent(cfg, models, self.bus, metrics, self.outbox,
                           self._images_for_model) if models else None
        self.stats = {k: 0 for k in (
            "audio_frames", "video_frames", "audio_gaps", "audio_gap_frames",
            "audio_backpressure", "video_dropped", "protocol_errors", "utterances")}

    # ---------------------------------------------------------------- lifecycle
    async def run(self) -> None:
        log.info("[%s] connected", self.id)
        coros = [self._receiver(), self._vad_worker(), self._video_worker(),
                 self._forwarder(), self._sender(), self._stats_ticker()]
        if self.agent:
            coros.append(self.agent.run())
        tasks = [asyncio.create_task(c, name=f"{self.id}:{c.__name__}") for c in coros]
        try:
            # When any task finishes (usually the receiver, on disconnect), tear down.
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                exc = t.exception() if not t.cancelled() else None
                if exc and not isinstance(exc, WebSocketDisconnect):
                    log.error("[%s] task %s failed", self.id, t.get_name(), exc_info=exc)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            log.info("[%s] closed %s", self.id, self.stats)

    def send_json(self, **msg) -> None:
        self.outbox.put_json(json.dumps(msg))

    async def _images_for_model(self, speech_start: float | None) -> VisualContext:
        """Pick the keyframes for a turn, on the vision thread (off the event loop and
        serialised with keyframes.add)."""
        return await asyncio.get_running_loop().run_in_executor(
            VISION_EXECUTOR, self.keyframes.select, now_ms(), self.latest_frame, speech_start)

    # ---------------------------------------------------------------- receive side
    async def _receiver(self) -> None:
        """Pull messages off the socket and route them. Does NO heavy work itself, so
        the socket is always being drained — the key to not dropping live audio."""
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if (data := msg.get("bytes")) is not None:
                await self._on_binary(data)
            elif (text := msg.get("text")) is not None:
                self._on_text(text)

    async def _on_binary(self, data: bytes) -> None:
        arrived = now_ms()
        try:
            if len(data) > self.cfg.max_message_bytes:
                raise ProtocolError("message too large")
            pkt = decode(data)
            if pkt.kind is Kind.AUDIO_IN and len(pkt.payload) != AUDIO_FRAME_BYTES:
                raise ProtocolError(f"audio frame must be {AUDIO_FRAME_BYTES} bytes")
        except ProtocolError as e:
            self.stats["protocol_errors"] += 1
            log.warning("[%s] %s", self.id, e)
            return

        if pkt.kind is Kind.AUDIO_IN:
            self.stats["audio_frames"] += 1
            await self._fill_audio_gap(pkt, arrived)      # patch any dropped frames first
            await self._put_audio(Inbound(pkt, arrived))
        elif pkt.kind is Kind.VIDEO_IN:
            self.stats["video_frames"] += 1
            if self.video_q.full():                       # lossy: discard the OLDEST
                self.video_q.get_nowait()
                self.stats["video_dropped"] += 1
            self.video_q.put_nowait(Inbound(pkt, arrived))

    async def _fill_audio_gap(self, pkt: Packet, arrived: float) -> None:
        """Audio must be continuous for the VAD or one lost packet looks like a pause
        and could split an utterance. So a gap in sequence numbers is filled with
        silence frames, marked synthetic so the VAD holds its last decision on them."""
        expected = self._next_seq.get(Kind.AUDIO_IN)
        self._next_seq[Kind.AUDIO_IN] = pkt.seq + 1
        if expected is None or pkt.seq == expected:
            return
        missing = pkt.seq - expected
        if missing < 0 or missing > MAX_GAP_FILL_FRAMES:  # reorder or restart: resync
            log.info("[%s] audio resync (seq %s, expected %s)", self.id, pkt.seq, expected)
            return
        self.stats["audio_gaps"] += 1
        self.stats["audio_gap_frames"] += missing
        silence = bytes(AUDIO_FRAME_BYTES)
        for i in range(missing):
            await self._put_audio(Inbound(
                Packet(Kind.AUDIO_IN, expected + i, pkt.client_ts, silence),
                arrived, synthetic=True))

    async def _put_audio(self, item: Inbound) -> None:
        if self.audio_q.full():
            self.stats["audio_backpressure"] += 1          # we'll await below = backpressure
        await self.audio_q.put(item)

    def _on_text(self, text: str) -> None:
        try:
            msg = json.loads(text)
            kind = msg["type"]
        except (ValueError, KeyError, TypeError):
            self.stats["protocol_errors"] += 1
            return
        if kind == "hello":
            self.send_json(type="ready", session=self.id,
                           sample_rate=SAMPLE_RATE, frame_samples=FRAME_SAMPLES,
                           models=self.models.describe() if self.models else None)
        elif kind == "ping":
            self.send_json(type="pong", t=msg.get("t"), server_t=now_ms())
        elif kind == "reset":
            self.vad.reset()
            self._next_seq.clear()

    # ---------------------------------------------------------------- workers
    async def _vad_worker(self) -> None:
        n = 0
        while True:
            item = await self.audio_q.get()
            pcm = np.frombuffer(item.packet.payload, dtype=np.int16)
            t0 = now_ms()
            ev = self.vad.process(pcm, synthetic=item.synthetic)
            self._observe_vad_ms(now_ms() - t0)
            n += 1
            # A low-rate level meter so the browser can show a live "are you heard?" bar.
            if n % LEVEL_EVERY_FRAMES == 0:
                self.bus.publish("vad_level", p=round(self.vad.last_prob, 3),
                                 speech=self.vad.segmenter.in_speech)
            if ev is None:
                continue
            common = dict(
                stream_ms=round(ev.speech_at * 1000 / SAMPLE_RATE, 1),
                detection_delay_ms=round(ev.detection_delay_ms, 1),
                frame_client_ts=item.packet.client_ts,  # lets the client time a round trip
            )
            if ev.type is EventType.SPEECH_ONSET:
                self.bus.publish("speech_onset", **common)
            elif ev.type is EventType.SPEECH_ONSET_CANCEL:
                self.bus.publish("speech_onset_cancel", **common)
            elif ev.type is EventType.SPEECH_START:
                self.bus.publish("speech_start", **common)
            elif ev.type is EventType.SPEECH_PAUSE:
                # Mid-utterance pause: hand the chunk to the agent for incremental ASR.
                self.bus.publish("speech_pause", **common, chunk=ev.chunk,
                                 chunk_speech_frames=ev.chunk_speech_frames)
            else:
                self.stats["utterances"] += 1
                dur_ms = len(ev.audio) * 1000 / SAMPLE_RATE
                # The numpy arrays (audio, chunk) ride the bus for the agent; the
                # forwarder strips them before anything is sent to the browser as JSON.
                self.bus.publish("speech_end", **common, utterance_ms=round(dur_ms, 1),
                                 forced=ev.forced, audio=ev.audio, chunk=ev.chunk,
                                 chunk_speech_frames=ev.chunk_speech_frames)

    async def _video_worker(self) -> None:
        """Analyse each webcam frame and feed the keyframe selector. When a keyframe is
        committed, buffer it and tell the browser which frame was chosen (and why)."""
        loop = asyncio.get_running_loop()
        while True:
            item = await self.video_q.get()
            jpeg = item.packet.payload
            try:
                # analyze() does JPEG decode + grid: a few ms, so run it on the vision thread.
                features = await loop.run_in_executor(VISION_EXECUTOR, analyze, jpeg)
            except Exception as e:                 # a corrupt JPEG: count it, keep going
                self.stats["protocol_errors"] += 1
                log.warning("[%s] bad video frame: %s", self.id, e)
                continue
            frame = Frame(item.packet.seq, item.arrived, jpeg, features)
            self.latest_frame = frame
            kf = self.selector.push(frame)
            if kf is None:
                continue
            await loop.run_in_executor(VISION_EXECUTOR, self.keyframes.add, kf)  # downscales
            self.send_json(type="keyframe", seq=kf.frame.seq, reason=kf.reason,
                           score=round(kf.score, 3),
                           kept=self.selector.stats["keyframes"],
                           seen=self.selector.stats["frames"])

    async def _forwarder(self) -> None:
        while True:
            ev = await self._client_events.get()
            # Drop any non-JSON-able payload (e.g. the raw audio array on speech_end).
            data = {k: v for k, v in ev.data.items() if not isinstance(v, np.ndarray)}
            self.send_json(type=ev.name, server_t=round(ev.t, 1), **data)

    async def _sender(self) -> None:
        """The single writer. Everything outbound funnels through here, so we never
        interleave two concurrent writes on one WebSocket."""
        while True:
            msg = await self.outbox.get()
            if isinstance(msg, bytes):
                await self.ws.send_bytes(msg)
            else:
                await self.ws.send_text(msg)

    async def _stats_ticker(self, every_s: float = 1.0) -> None:
        prev = dict(self.stats)
        while True:
            await asyncio.sleep(every_s)
            cur = dict(self.stats)
            self.send_json(
                type="stats",
                audio_fps=round((cur["audio_frames"] - prev["audio_frames"]) / every_s, 1),
                audio_realtime_fps=round(1000 / FRAME_MS, 2),   # what live audio should be
                video_fps=round((cur["video_frames"] - prev["video_frames"]) / every_s, 1),
                audio_queue=self.audio_q.qsize(),
                vad_infer_ms=self._avg_vad_ms(),
                **{k: cur[k] for k in ("audio_gaps", "audio_gap_frames",
                                       "audio_backpressure", "video_dropped",
                                       "protocol_errors", "utterances")},
            )
            prev = cur

    # ---------------------------------------------------------------- tiny metric
    _vad_ms_sum = 0.0
    _vad_ms_n = 0

    def _observe_vad_ms(self, ms: float) -> None:
        self._vad_ms_sum += ms
        self._vad_ms_n += 1

    def _avg_vad_ms(self) -> float:
        return round(self._vad_ms_sum / self._vad_ms_n, 3) if self._vad_ms_n else 0.0
