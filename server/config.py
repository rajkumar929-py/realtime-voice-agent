"""All tunable knobs in one place, with sane defaults.

Two design choices worth calling out, because they pay off for the whole project:

1. **Config is data, not scattered constants.** Every latency/accuracy trade-off in
   this system is a number (a silence window, a token budget, a first-clause size).
   Keeping them here, named and commented, is what makes the system *tunable* and the
   benchmarks reproducible — you change one field, not ten call sites.

2. **Environment overrides.** Any field can be set from the environment as
   `VA_<SECTION>_<FIELD>`, e.g. `VA_VAD_MIN_SILENCE_MS=200`. That lets the benchmark
   scripts sweep a parameter without editing code, and lets the same image run on a
   laptop or a GPU box by flipping env vars.

This file starts small and grows one section per phase. Right now it holds only what
Phase 1 (ingestion + VAD) needs.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- Audio framing. These are not free parameters. --------------------------------
# Silero VAD v5 (our speech detector) consumes exactly 512 samples at 16 kHz per step,
# so the whole audio path is quantised to that frame. One frame = 32 ms of audio.
SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512
FRAME_MS = FRAME_SAMPLES * 1000 / SAMPLE_RATE  # 32.0


@dataclass
class VADConfig:
    model_path: str = str(ROOT / "models" / "silero_vad.onnx")
    # Hysteresis: cross *above* `threshold` to enter speech, fall *below*
    # `neg_threshold` to leave it. The gap stops a voice hovering near the line from
    # flickering between speech/silence every frame.
    threshold: float = 0.5
    neg_threshold: float = 0.35
    # Speech must persist this long before we declare a start — rejects a cough/click.
    min_speech_ms: int = 96
    # Silence after speech before we call the utterance finished. THIS is the main
    # latency/accuracy lever for end-of-turn: too short and we cut people off, too long
    # and we add dead air to every turn.
    min_silence_ms: int = 288
    # Keep this much audio from *before* the detected start, so the first syllable
    # (which is what tripped the detector) isn't clipped off the front.
    preroll_ms: int = 320
    # Safety cap: force an end so a detector stuck "open" can't hold the turn forever.
    max_utterance_ms: int = 30_000


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    # Audio is precious (never drop it): a full queue applies backpressure instead.
    audio_queue_frames: int = 256          # ~8 s buffer
    # Video is lossy by design: if we fall behind, the oldest frame is the one to drop.
    video_queue_frames: int = 4
    max_message_bytes: int = 2 * 1024 * 1024
    vad: VADConfig = field(default_factory=VADConfig)


def _coerce(current, raw: str):
    """Convert an env string to the type of the field it's overriding."""
    if isinstance(current, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return type(current)(raw)


def _apply_env(obj, prefix: str) -> None:
    for f in fields(obj):
        val = getattr(obj, f.name)
        key = f"{prefix}{f.name.upper()}"
        if hasattr(val, "__dataclass_fields__"):     # nested dataclass -> recurse
            _apply_env(val, f"{key}_")
        elif key in os.environ:
            setattr(obj, f.name, _coerce(val, os.environ[key]))


def load_config() -> ServerConfig:
    """Defaults, then VA_<SECTION>_<FIELD> environment overrides."""
    cfg = ServerConfig()
    _apply_env(cfg, "VA_")
    return cfg
