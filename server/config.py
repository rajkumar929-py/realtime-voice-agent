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
    # A mid-utterance pause this long triggers incremental ASR of the speech before it,
    # so at the true end only a short tail is left to transcribe. Must be shorter than
    # min_silence_ms (so it fires before end-of-turn), and only once >= min_chunk_ms of
    # audio is pending.
    pause_ms: int = 96
    min_chunk_ms: int = 800


@dataclass
class VisionConfig:
    """Phase 2: which camera frames the model gets to see. Every field is a dial on the
    'compute saved vs. information kept' trade-off."""
    # --- change detection, on a 28x21 grid of colour cells (see vision.py) ---
    cell_thresh: float = 0.6     # per-cell difference (normalised) that counts as changed
    shift_radius: int = 1        # tolerate a shift of up to 1 cell (~16 px): head sway, shake
    change_frac: float = 0.012   # >= 1.2% of cells changed vs the last keyframe = scene changed
    still_frac: float = 0.006    # consecutive frames differing less than this = scene is still
    settle_frames: int = 2       # still frames required before we commit a keyframe
    revert_frames: int = 2       # frames back at the last keyframe = transient, drop it
    max_settle_ms: int = 1500    # if it never settles, commit the sharpest changed frame
    max_keyframes: int = 8       # ring buffer size
    # --- query-time selection ---
    policy: str = "keyframes"    # keyframes | latest (baseline: only the current frame)
    token_budget: int = 600      # visual tokens per turn (a 448x336 frame ~ 194 tokens)
    context_width: int = 224     # older keyframes downscaled to this width (~50 tokens)
    context_window_ms: int = 15_000   # how far back scene history is offered
    max_frame_age_ms: int = 2000      # a "current" frame older than this is stale


@dataclass
class ASRConfig:
    """Phase 3: speech -> text."""
    backend: str = "moonshine"   # moonshine (CPU, scales with audio length) | whisper (GPU)
    model: str = ""              # empty = the backend's default model
    device: str = "cuda"         # whisper only
    device_index: int = 0        # which GPU (on a 2xT4 box, speech goes on GPU 1)


@dataclass
class LLMConfig:
    """Phase 3: the vision-language 'brain'."""
    backend: str = "mock"        # mock (CPU/dev) | openai (any OpenAI-compatible server, e.g. vLLM)
    base_url: str = "http://localhost:8001"
    model: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    api_key: str = "none"
    max_tokens: int = 120
    temperature: float = 0.3
    history_turns: int = 6       # past user+assistant exchanges kept in context
    # The mock stands in for a T4 serving a 3B VLM, so laptop timings are realistic:
    mock_ttft_ms: float = 200    # time to first token
    mock_tokens_per_s: float = 40


@dataclass
class TTSConfig:
    """Phase 3: text -> audio."""
    backend: str = "piper"       # piper (CPU, ~10x real time) | kokoro (nicer, needs GPU)
    piper_model: str = str(ROOT / "models" / "en_US-lessac-medium.onnx")
    kokoro_model: str = str(ROOT / "models" / "kokoro-v1.0.onnx")
    kokoro_voices: str = str(ROOT / "models" / "voices-v1.0.bin")
    voice: str = "af_heart"      # kokoro only
    device: str = "cpu"          # kokoro only: cpu | cuda
    device_index: int = 0
    out_frame_ms: int = 100      # size of each AUDIO_OUT packet sent to the browser
    # Words allowed in the very first spoken chunk: smaller = first audio out sooner
    # (shorter decode + synth), at the cost of a slightly choppier opening. The main
    # TTFAB lever on the TTS side.
    first_clause_max_words: int = 4


@dataclass
class AgentConfig:
    """Phase 3: how the turn manager trades work against latency."""
    # Speculative start: at a mid-utterance pause, begin the whole turn from the
    # transcript so far, holding its audio; release it the instant the user stops (if
    # they really did). Hides the VLM's think-time behind the end of speech. The biggest
    # TTFAB lever once ASR is off the critical path.
    speculative: bool = True
    # Barge-in: pause playback the instant speech is suspected (SPEECH_ONSET), then flush
    # and cancel the reply once it's confirmed (SPEECH_START) — so the user can interrupt.
    barge_in: bool = True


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
    vision: VisionConfig = field(default_factory=VisionConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)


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
