"""VAD tests.

The Segmenter is a pure function of (frames, probabilities), so we drive it with
hand-made probability sequences and assert exact sample-accurate boundaries. The
SileroVAD model gets one real smoke test (it loads and returns sane probabilities).
"""
from __future__ import annotations

import numpy as np
import pytest

from server.config import FRAME_SAMPLES, VADConfig
from server.vad import EventType, Segmenter, SileroVAD, _ms_to_frames


def drive(seg: Segmenter, probs, frame_val: int = 1000):
    """Feed a list of probabilities (one per frame) and collect the events emitted.
    Returns [(event, frame_index), ...]. frame_val just makes the audio non-zero."""
    frame = np.full(FRAME_SAMPLES, frame_val, dtype=np.int16)
    out = []
    for i, p in enumerate(probs):
        ev = seg.push(frame, p)
        if ev is not None:
            out.append((ev, i))
    return out


def test_start_requires_min_speech():
    """A speech run shorter than min_speech_ms must NOT produce a start (cough/click)."""
    cfg = VADConfig(min_speech_ms=96)          # 96 ms = 3 frames @32 ms
    assert _ms_to_frames(cfg.min_speech_ms) == 3
    seg = Segmenter(cfg)
    # Two loud frames then back to silence: one frame short of the 3 needed.
    events = drive(seg, [0.9, 0.9, 0.0, 0.0])
    # An onset hint may fire and then cancel, but speech must never be confirmed.
    assert EventType.SPEECH_START not in [e.type for e, _ in events]
    assert not seg.in_speech


def test_start_and_end_boundaries_are_sample_accurate():
    cfg = VADConfig(min_speech_ms=96, min_silence_ms=96, preroll_ms=0)
    seg = Segmenter(cfg)
    # 3 speech frames (start fires on frame 2), 2 speech, then 3 silence (end on the 3rd).
    probs = [0.9, 0.9, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0]
    events = drive(seg, probs)
    # Ignore the early onset hint; check the confirmed start/end boundaries.
    decisions = [(e.type, i) for e, i in events
                 if e.type in (EventType.SPEECH_START, EventType.SPEECH_END)]
    assert decisions == [(EventType.SPEECH_START, 2), (EventType.SPEECH_END, 7)]

    start = next(e for e, _ in events if e.type == EventType.SPEECH_START)
    # Speech truly began at frame 0 (3-frame run ending at frame 2).
    assert start.speech_at == 0
    assert start.decided_at == 3 * FRAME_SAMPLES
    assert start.detection_delay_ms == pytest.approx(96.0)

    end = next(e for e, _ in events if e.type == EventType.SPEECH_END)
    # 5 speech frames were seen; silence began after them, at sample 5*FRAME_SAMPLES.
    assert end.speech_at == 5 * FRAME_SAMPLES
    assert end.audio is not None and not end.forced


def test_hysteresis_keeps_turn_alive_in_the_dip():
    """A frame below `threshold` but above `neg_threshold` is neither speech nor
    silence: it must not accumulate toward an end-of-turn."""
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_speech_ms=96,
                    min_silence_ms=96, preroll_ms=0)
    seg = Segmenter(cfg)
    # start, then dips into the hysteresis band (0.4) repeatedly: no end should fire.
    events = drive(seg, [0.9, 0.9, 0.9, 0.4, 0.4, 0.4, 0.4, 0.4])
    decisions = [e.type for e, _ in events if e.type not in
                 (EventType.SPEECH_ONSET, EventType.SPEECH_ONSET_CANCEL)]
    assert decisions == [EventType.SPEECH_START]   # no end fires in the dip
    assert seg.in_speech  # still mid-turn


def test_preroll_is_included_in_the_utterance():
    cfg = VADConfig(min_speech_ms=96, min_silence_ms=96, preroll_ms=96)
    seg = Segmenter(cfg)
    # 3 silent frames (go into preroll), then speech, then silence to end the turn.
    probs = [0.0, 0.0, 0.0, 0.9, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0]
    events = drive(seg, probs)
    end = next(e for e, _ in events if e.type == EventType.SPEECH_END)
    # The captured audio should be longer than just the speech frames — preroll is in.
    speech_frames = 4
    assert len(end.audio) > speech_frames * FRAME_SAMPLES


def test_forced_end_at_max_utterance():
    cfg = VADConfig(min_speech_ms=32, min_silence_ms=10_000,
                    max_utterance_ms=round(32 * 5), preroll_ms=0)  # cap at ~5 frames
    seg = Segmenter(cfg)
    events = drive(seg, [0.9] * 10)  # never goes silent
    end = next(e for e, _ in events if e.type == EventType.SPEECH_END)
    assert end.forced is True


def test_mid_utterance_pause_emits_a_chunk():
    """A short pause (>= pause_ms) once enough audio is pending emits SPEECH_PAUSE with
    the speech so far, without ending the turn."""
    cfg = VADConfig(min_speech_ms=64, min_silence_ms=320, pause_ms=64, min_chunk_ms=96,
                    preroll_ms=0)   # 64ms=2 frames, 320ms=10 frames, 96ms=3 frames
    seg = Segmenter(cfg)
    # 5 speech frames (start on frame 1), 2 silence (the pause), then speech resumes.
    events = drive(seg, [0.9, 0.9, 0.9, 0.9, 0.9, 0.0, 0.0, 0.9, 0.9])
    kinds = [e.type for e, _ in events]
    assert EventType.SPEECH_START in kinds
    assert EventType.SPEECH_PAUSE in kinds
    assert EventType.SPEECH_END not in kinds          # min_silence (10) never reached
    pause = next(e for e, _ in events if e.type == EventType.SPEECH_PAUSE)
    assert pause.chunk is not None and len(pause.chunk) > 0
    assert pause.chunk_speech_frames > 0


def test_onset_precedes_start_for_barge_in():
    """SPEECH_ONSET fires on the first speech frame, well before SPEECH_START is confirmed
    min_speech_ms later — that early frame is what pauses playback for barge-in."""
    cfg = VADConfig(min_speech_ms=96, preroll_ms=0)   # 96 ms = 3 frames
    seg = Segmenter(cfg)
    events = drive(seg, [0.9, 0.9, 0.9])
    kinds = [e.type for e, _ in events]
    assert kinds[0] == EventType.SPEECH_ONSET          # first frame
    assert EventType.SPEECH_START in kinds             # confirmed at frame 3
    assert kinds.index(EventType.SPEECH_ONSET) < kinds.index(EventType.SPEECH_START)


def test_onset_is_cancelled_on_a_false_alarm():
    """A single stray frame emits SPEECH_ONSET, then SPEECH_ONSET_CANCEL when it doesn't
    hold — so paused playback can resume instead of hanging."""
    cfg = VADConfig(min_speech_ms=96, preroll_ms=0)
    seg = Segmenter(cfg)
    kinds = [e.type for e, _ in drive(seg, [0.9, 0.0])]
    assert kinds == [EventType.SPEECH_ONSET, EventType.SPEECH_ONSET_CANCEL]


def test_silero_model_smoke():
    """Real model: silence scores low, and it always returns a probability in [0,1]."""
    vad = SileroVAD(VADConfig().model_path)
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    p_silence = vad(silence)
    assert 0.0 <= p_silence <= 1.0
    assert p_silence < 0.5
    # A loud noisy frame is still a valid probability (not asserting speech vs noise).
    noise = (np.random.default_rng(0).standard_normal(FRAME_SAMPLES) * 0.3).astype(np.float32)
    assert 0.0 <= vad(noise) <= 1.0
