"""The wire protocol: how bytes on the WebSocket are interpreted.

One WebSocket carries a whole session. Two kinds of frames travel on it:

* **Binary frames** — the hot path: raw audio and video, and later the synthesized
  audio coming back. These need to be small and cheap to parse, so we don't use JSON;
  we use a fixed 13-byte header followed by the raw payload.

      byte 0      kind          (see Kind below)
      bytes 1..4  seq  uint32   little-endian, per-kind counter -> lets us spot drops
      bytes 5..12 ts   float64  little-endian, client clock in ms (performance.now())
      bytes 13..  payload

      AUDIO_IN   payload = PCM int16 LE, mono, 16 kHz, exactly FRAME_SAMPLES samples
      VIDEO_IN   payload = JPEG bytes
      AUDIO_OUT  payload = PCM int16 LE, mono, 24 kHz   (server -> client, Phase 3)

* **Text frames** — the control/metadata path: JSON objects with a "type" field
  (events like speech_start, transcripts, metrics). Low-rate, so JSON is fine.

Why carry the client timestamp in every binary frame? Latency is the whole game, and
we want to measure it end-to-end. Stamping each frame when it leaves the browser lets
the server compute true one-way and round-trip latencies instead of guessing.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

# "<BId" = little-endian: 1 unsigned byte (kind) + uint32 (seq) + float64 (ts).
HEADER = struct.Struct("<BId")
HEADER_SIZE = HEADER.size  # 13 bytes


class Kind(IntEnum):
    AUDIO_IN = 1
    VIDEO_IN = 2
    AUDIO_OUT = 3


@dataclass(slots=True)
class Packet:
    kind: Kind
    seq: int
    client_ts: float  # milliseconds, from the client's monotonic clock
    payload: bytes


class ProtocolError(ValueError):
    """A binary frame we could not make sense of."""


def decode(data: bytes) -> Packet:
    if len(data) < HEADER_SIZE:
        raise ProtocolError(f"frame too short ({len(data)} bytes)")
    kind, seq, ts = HEADER.unpack_from(data)
    try:
        kind = Kind(kind)
    except ValueError as e:
        raise ProtocolError(f"unknown kind {kind}") from e
    return Packet(kind, seq, ts, data[HEADER_SIZE:])


def encode(kind: Kind, seq: int, client_ts: float, payload: bytes) -> bytes:
    # seq wraps at 2**32; mask so a long session can't overflow the struct.
    return HEADER.pack(int(kind), seq & 0xFFFFFFFF, client_ts) + payload
