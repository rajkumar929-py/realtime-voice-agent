"""Everything a session sends goes through one Outbox, drained by the single sender task.

Two lanes:

* control (JSON text) — always sent before audio, so a "your turn starts now" message
  can't arrive after the audio it describes.
* audio (TTS packets) — PACED: at most `lead_ms` of audio is sent ahead of the client's
  playback clock. TTS produces a whole clause at once (often a second or more of audio);
  without pacing all of it would pile into the socket and OS buffers. Pacing keeps only a
  little audio in flight. (That also makes Phase 4's barge-in possible: there's barely any
  queued audio for an interruption to have to overtake.)

The sender calls get() in a loop; get() returns the next thing to send, waiting (with a
timeout tied to the pacing clock) when nothing may be sent yet.
"""
from __future__ import annotations

import asyncio
from collections import deque

from .events import now_ms


class Outbox:
    def __init__(self, lead_ms: float = 400.0):
        self.lead_ms = lead_ms            # <= 0 disables pacing
        self._control: deque[str] = deque()
        self._audio: deque[tuple[bytes, float]] = deque()  # (packet, duration_ms)
        self._wake = asyncio.Event()
        self._play_until = 0.0            # server time the client will finish playing what we sent

    # ------------------------------------------------------------ producers
    def put_json(self, text: str) -> None:
        self._control.append(text)
        self._wake.set()

    def put_audio(self, packet: bytes, dur_ms: float) -> None:
        self._audio.append((packet, dur_ms))
        self._wake.set()

    @property
    def audio_pending(self) -> int:
        return len(self._audio)

    def qsize(self) -> int:
        return len(self._control) + len(self._audio)

    # ------------------------------------------------------------ consumer
    async def get(self) -> str | bytes:
        while True:
            if self._control:                      # control always wins
                return self._control.popleft()
            timeout = None
            if self._audio:
                now = now_ms()
                ahead = self._play_until - now     # how far ahead of playback we already are
                if self.lead_ms <= 0 or ahead <= self.lead_ms:
                    packet, dur = self._audio.popleft()
                    self._play_until = max(self._play_until, now) + dur
                    return packet
                timeout = (ahead - self.lead_ms) / 1000   # wait until we may send the next packet
            # No await between these checks and clear(), so a wakeup can't be missed.
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), timeout)
            except asyncio.TimeoutError:
                pass
