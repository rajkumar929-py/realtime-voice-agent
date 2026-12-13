"""Text-to-speech backends + the clause chunker that feeds them.

The chunker is the quiet hero of low latency. TTS can't start until it has *some* text,
so the sooner we can hand it a speakable piece, the sooner the first audio byte leaves.
The trick: cut the FIRST chunk as early as possible (the first comma, or just a few
words), because that is what sets Time-To-First-Audio-Byte. Later chunks are cut at
sentence ends — longer chunks sound more natural, and there's time to make them while the
first chunk is already playing. This is "overlap, don't relay" applied to speech output.
"""
from __future__ import annotations

import re
from typing import Protocol

import numpy as np

from .config import TTSConfig


class TTSBackend(Protocol):
    name: str
    sample_rate: int

    def synthesize(self, text: str) -> np.ndarray:
        """Return int16 mono audio at self.sample_rate. Blocking (worker thread)."""


class PiperTTS:
    """Piper (VITS, ONNX). ~10x faster than real time on a laptop CPU."""

    def __init__(self, model_path: str):
        from piper import PiperVoice

        self.name = "piper/" + model_path.rsplit("/", 1)[-1].removesuffix(".onnx")
        self._voice = PiperVoice.load(model_path)
        self.sample_rate = self._voice.config.sample_rate

    def synthesize(self, text: str) -> np.ndarray:
        parts = [c.audio_int16_array for c in self._voice.synthesize(text)]
        return np.concatenate(parts) if parts else np.zeros(0, np.int16)


class KokoroTTS:
    """Kokoro-82M (ONNX). Nicer voice; needs a GPU to run faster than real time."""

    def __init__(self, model_path: str, voices_path: str, voice: str = "af_heart",
                 device: str = "cpu", device_index: int = 0):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            providers.insert(0, ("CUDAExecutionProvider", {"device_id": device_index}))
        sess = ort.InferenceSession(model_path, providers=providers)
        used = sess.get_providers()   # ORT silently falls back to CPU: make it visible
        self.name = f"kokoro/{voice}@{'cuda:%d' % device_index if 'CUDAExecutionProvider' in used else 'cpu'}"
        self._k = Kokoro.from_session(sess, voices_path)
        self.voice = voice
        self.sample_rate = 24_000

    def synthesize(self, text: str) -> np.ndarray:
        audio, _ = self._k.create(text, voice=self.voice, lang="en-us")
        return (np.clip(audio, -1, 1) * 32767).astype(np.int16)


def load_tts(cfg: TTSConfig) -> TTSBackend:
    if cfg.backend == "piper":
        return PiperTTS(cfg.piper_model)
    if cfg.backend == "kokoro":
        return KokoroTTS(cfg.kokoro_model, cfg.kokoro_voices, cfg.voice, cfg.device,
                         cfg.device_index)
    raise ValueError(f"unknown TTS backend {cfg.backend!r}")


# Characters that must never be spoken aloud (markdown, bullets, emoji ranges).
_UNSPEAKABLE = re.compile(r"[*_#`~>|\[\]{}•\U0001F300-\U0001FAFF☀-➿]")
_SPACES = re.compile(r"\s+")


def clean_for_speech(text: str) -> str:
    return _SPACES.sub(" ", _UNSPEAKABLE.sub("", text)).strip()


class ClauseChunker:
    """Incrementally splits a streamed LLM reply into speakable chunks.

    Punctuation only counts as a boundary once the *next* character has arrived and is
    whitespace — so "3.5" and "1,000" are never split mid-number. The first chunk uses a
    small word cap (speak sooner); later chunks prefer sentence ends (sound better)."""

    SENTENCE = ".!?;:"
    CLAUSE = ","

    def __init__(self, first_max_words: int = 4, max_words: int = 24,
                 clause_min_words: int = 10):
        self.first_max_words = first_max_words
        self.max_words = max_words
        self.clause_min_words = clause_min_words
        self._buf = ""
        self._emitted = 0

    def _cut(self) -> int | None:
        """Index to cut the buffer at, or None if we should wait for more text."""
        first = self._emitted == 0
        words = 0
        for i, ch in enumerate(self._buf):
            nxt = self._buf[i + 1] if i + 1 < len(self._buf) else None
            if ch.isspace():
                if i > 0 and not self._buf[i - 1].isspace():
                    words += 1
                    limit = self.first_max_words if first else self.max_words
                    if words >= limit:       # hard word cap: cut even without punctuation
                        return i
                continue
            if nxt is None or not nxt.isspace():
                continue                     # punctuation only counts if whitespace follows
            n = words + 1                    # words including the one ending here
            if ch in self.SENTENCE and (first or n >= 2):
                return i + 1
            if ch in self.CLAUSE and (first or n >= self.clause_min_words):
                return i + 1
        return None

    def feed(self, delta: str) -> list[str]:
        """Add streamed text; return any complete chunks now ready to speak."""
        self._buf += delta
        out = []
        while (cut := self._cut()) is not None:
            chunk, self._buf = clean_for_speech(self._buf[:cut]), self._buf[cut:].lstrip()
            if chunk:
                out.append(chunk)
                self._emitted += 1
        return out

    def flush(self) -> list[str]:
        """Emit whatever is left when the stream ends."""
        chunk, self._buf = clean_for_speech(self._buf), ""
        if chunk:
            self._emitted += 1
            return [chunk]
        return []
