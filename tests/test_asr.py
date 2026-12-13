"""ASR smoke test: the CPU model loads and transcribes real speech.

Skipped (not failed) if the Moonshine model/package isn't available offline, so the
suite stays green on a machine without it.
"""
from __future__ import annotations

import wave

import numpy as np
import pytest

from server.config import ROOT, SAMPLE_RATE


def test_moonshine_transcribes_speech():
    try:
        from server.asr import MoonshineASR
        asr = MoonshineASR()
    except Exception as e:   # package missing or model not cached offline
        pytest.skip(f"Moonshine unavailable: {e}")

    with wave.open(str(ROOT / "data" / "en_example.wav"), "rb") as w:
        pcm = np.frombuffer(w.readframes(5 * SAMPLE_RATE), dtype=np.int16)  # first 5 s

    text = asr.transcribe(pcm)
    assert isinstance(text, str)
    assert text.strip(), "transcription of clear speech should not be empty"
