"""Speech recognition: pluggable backends behind a tiny interface.

Two backends, chosen by config, because the right model depends on the hardware:

  MoonshineASR  (CPU) — compute scales with the *length* of the audio, so a 1-second
                        utterance transcribes in a fraction of a second. Ideal on a laptop.
  WhisperASR    (GPU) — faster-whisper; pads to 30 s windows, so it only pays off on a GPU.

Both take int16 mono 16 kHz audio and return text. They block (real model inference), so
the agent always calls them on a worker thread, never on the event loop.
"""
from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from .config import SAMPLE_RATE, ASRConfig

log = logging.getLogger("asr")


class ASRBackend(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray) -> str:
        """audio: int16 mono 16 kHz. Blocking; call from a worker thread."""


class MoonshineASR:
    """Moonshine (ONNX). Compute scales with audio length: the CPU choice."""

    def __init__(self, model: str = "moonshine/tiny"):
        import moonshine_onnx

        self.name = model
        self._model = moonshine_onnx.MoonshineOnnxModel(model_name=model)
        self._tok = moonshine_onnx.load_tokenizer()

    def transcribe(self, audio: np.ndarray) -> str:
        x = (audio.astype(np.float32) / 32768.0)[None, :]
        # ~6 tokens per second of speech is plenty, and caps runaway decoding on noise.
        tokens = self._model.generate(x, max_len=int(len(audio) / SAMPLE_RATE * 6) + 10)
        return self._tok.decode_batch(tokens)[0].strip()


class WhisperASR:
    """faster-whisper (CTranslate2). Pads to 30 s windows: use it on a GPU."""

    def __init__(self, model: str = "distil-small.en", device: str = "cuda",
                 device_index: int = 0):
        from faster_whisper import WhisperModel

        self.name = f"whisper/{model}@{device}:{device_index}"
        compute = "float16" if device == "cuda" else "int8"
        self._model = WhisperModel(model, device=device, device_index=device_index,
                                   compute_type=compute)

    def transcribe(self, audio: np.ndarray) -> str:
        segs, _ = self._model.transcribe(
            audio.astype(np.float32) / 32768.0, language="en", beam_size=1,
            without_timestamps=True, condition_on_previous_text=False, vad_filter=False)
        return " ".join(s.text.strip() for s in segs).strip()


def load_asr(cfg: ASRConfig) -> ASRBackend:
    if cfg.backend == "moonshine":
        return MoonshineASR(cfg.model or "moonshine/tiny")
    if cfg.backend == "whisper":
        return WhisperASR(cfg.model or "distil-small.en", cfg.device, cfg.device_index)
    raise ValueError(f"unknown ASR backend {cfg.backend!r}")
