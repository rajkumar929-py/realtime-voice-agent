"""TTS tests: the clause chunker (pure logic) and a Piper smoke test."""
from __future__ import annotations

import numpy as np
import pytest

from server.config import TTSConfig
from server.tts import ClauseChunker, PiperTTS, clean_for_speech


def test_first_chunk_is_short_then_sentence_sized():
    ch = ClauseChunker(first_max_words=4)
    out = ch.feed("Red, the mug you showed me earlier was red.") + ch.flush()
    # First chunk cut at the opening comma -> speakable almost immediately.
    assert out[0] == "Red,"
    # Everything is preserved across the chunks.
    assert " ".join(out) == "Red, the mug you showed me earlier was red."


def test_numbers_are_never_split():
    ch = ClauseChunker()
    out = ch.feed("It is 3.5 meters, about 1,000 steps away.") + ch.flush()
    joined = " ".join(out)
    assert "3.5" in joined and "1,000" in joined
    assert not any(c.endswith("3.") or c.endswith("1,") for c in out)


def test_streaming_token_by_token_matches_whole_input():
    text = "Sure, I can see two frames. The nearest one shows a red mug."
    whole = ClauseChunker()
    pieces = whole.feed(text) + whole.flush()

    streamed = ClauseChunker()
    out = []
    for tok in text.split(" "):           # arrive one word at a time, with spaces
        out += streamed.feed(tok + " ")
    out += streamed.flush()
    assert out == pieces


def test_clean_for_speech_strips_markup_and_emoji():
    assert clean_for_speech("**Hello**  `world`  😀") == "Hello world"


def test_piper_synthesizes_audio():
    tts = PiperTTS(TTSConfig().piper_model)
    audio = tts.synthesize("Hello there.")
    assert audio.dtype == np.int16
    assert len(audio) > 0
    assert tts.sample_rate > 0
