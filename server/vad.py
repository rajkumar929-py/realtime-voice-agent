"""Voice activity detection: Silero VAD v5 (ONNX, CPU) + an utterance segmenter.

Two pieces, deliberately separate:

* `SileroVAD`  — the model. Frame of audio in -> speech probability out. Stateful:
                 Silero carries a hidden state between frames, so it must see the
                 stream in order and be reset between sessions.
* `Segmenter`  — a pure state machine over those probabilities. Probabilities in ->
                 speech_start / speech_end events out, applying hysteresis, minimum
                 durations, a pre-roll buffer, and a hard length cap.

Everything in the Segmenter is counted in **stream samples**, never wall-clock time.
That makes segmentation deterministic and replayable: the same audio always yields the
same boundaries, which is exactly what lets us unit-test it (tests/test_vad.py) without
a real microphone. Wall-clock timestamps are attached by the caller, not in here.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import onnxruntime as ort

from .config import FRAME_SAMPLES, SAMPLE_RATE, VADConfig

# Silero v5 wants the previous frame's last 64 samples prepended as "context", so the
# model sees a little of the past and doesn't clip energy at frame boundaries.
_CONTEXT = 64


class SileroVAD:
    """Wraps the ONNX model. Call it with one FRAME_SAMPLES frame, get a probability."""

    def __init__(self, model_path: str):
        opts = ort.SessionOptions()
        # Pin to a single thread each: this runs once per 32 ms frame, so the overhead
        # of spinning up thread pools would cost more than it saves, and single-thread
        # keeps latency predictable (no scheduler jitter).
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._sess = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        # The model's recurrent hidden state + the rolling 64-sample context window.
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """frame: float32 in [-1, 1], exactly FRAME_SAMPLES long."""
        if frame.shape[-1] != FRAME_SAMPLES:
            raise ValueError(f"expected {FRAME_SAMPLES} samples, got {frame.shape[-1]}")
        x = np.concatenate([self._context, frame.reshape(1, -1)], axis=1)
        out, self._state = self._sess.run(
            None, {"input": x, "state": self._state, "sr": self._sr}
        )
        self._context = x[:, -_CONTEXT:]  # remember the tail for next frame
        return float(out[0, 0])


class EventType(str, Enum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"
    # A short pause inside an utterance: a safe point to transcribe the speech before it,
    # so at SPEECH_END only the remaining tail is left (incremental ASR).
    SPEECH_PAUSE = "speech_pause"
    # The very first frame above threshold, before SPEECH_START is confirmed: the earliest
    # possible signal, used to pause playback for barge-in. CANCEL retracts it if the run
    # dies before confirming (a false alarm) so playback can resume.
    SPEECH_ONSET = "speech_onset"
    SPEECH_ONSET_CANCEL = "speech_onset_cancel"


@dataclass
class VADEvent:
    type: EventType
    decided_at: int        # stream position (samples) where we *made* the decision
    speech_at: int         # best estimate of where speech actually started/stopped
    audio: np.ndarray | None = field(default=None, repr=False)  # SPEECH_END: whole utterance (int16)
    # SPEECH_PAUSE / SPEECH_END: audio not yet handed out in an earlier pause chunk.
    chunk: np.ndarray | None = field(default=None, repr=False)
    chunk_speech_frames: int = 0  # how many frames in `chunk` were speech (0 => skip ASR)
    forced: bool = False   # SPEECH_END hit the max_utterance_ms cap rather than silence

    @property
    def detection_delay_ms(self) -> float:
        """How long after the true boundary we actually decided. This is the latency
        the VAD itself contributes, and what min_silence_ms directly controls."""
        return (self.decided_at - self.speech_at) * 1000 / SAMPLE_RATE


def _ms_to_frames(ms: float) -> int:
    return max(1, round(ms * SAMPLE_RATE / 1000 / FRAME_SAMPLES))


class Segmenter:
    """Pure state machine over per-frame speech probabilities. No I/O, no clock."""

    def __init__(self, cfg: VADConfig):
        self.cfg = cfg
        self._min_speech = _ms_to_frames(cfg.min_speech_ms)
        self._min_silence = _ms_to_frames(cfg.min_silence_ms)
        self._max_frames = _ms_to_frames(cfg.max_utterance_ms)
        self._pause = _ms_to_frames(cfg.pause_ms)
        self._min_chunk = _ms_to_frames(cfg.min_chunk_ms)
        # Pre-roll buffer: hold the recent past so the utterance includes the audio
        # just before the detected start. Sized to cover preroll + the min_speech we
        # "spend" confirming the start.
        self._preroll = deque(maxlen=_ms_to_frames(cfg.preroll_ms) + self._min_speech)
        self.reset()

    def reset(self) -> None:
        self.position = 0          # total samples consumed
        self.in_speech = False
        self._speech_run = 0       # consecutive frames >= threshold
        self._onset_sent = False   # a SPEECH_ONSET is outstanding for the current run
        self._silence_run = 0      # consecutive frames < neg_threshold (while in speech)
        self._utterance: list[np.ndarray] = []
        self._utt_start = 0
        self._chunk_from = 0       # index of the first utterance frame not yet chunked out
        self._chunk_speech = 0     # speech frames accumulated since the last chunk
        self._preroll.clear()

    def push(self, frame: np.ndarray, prob: float) -> VADEvent | None:
        """frame: int16 samples for this step; prob: its speech probability."""
        self.position += len(frame)
        cfg = self.cfg

        if not self.in_speech:
            # --- Waiting for speech to start -----------------------------------------
            self._preroll.append(frame)
            if prob >= cfg.threshold:
                self._speech_run += 1
                if self._speech_run >= self._min_speech:
                    self.in_speech = True
                    self._silence_run = 0
                    self._onset_sent = False
                    self._utterance = list(self._preroll)   # start with the pre-roll
                    self._chunk_from = 0
                    self._chunk_speech = self._speech_run
                    self._preroll.clear()
                    # Speech really began min_speech frames ago, at the start of the run.
                    self._utt_start = self.position - self._speech_run * FRAME_SAMPLES
                    return VADEvent(EventType.SPEECH_START, self.position, self._utt_start)
                if not self._onset_sent:                    # earliest hint, for barge-in
                    self._onset_sent = True
                    return VADEvent(EventType.SPEECH_ONSET, self.position, self.position)
            else:
                broke = self._speech_run > 0
                self._speech_run = 0
                if self._onset_sent and broke:              # the hint didn't pan out
                    self._onset_sent = False
                    return VADEvent(EventType.SPEECH_ONSET_CANCEL, self.position, self.position)
            return None

        # --- In speech: accumulate, watch for the end -------------------------------
        self._utterance.append(frame)
        self._chunk_speech += prob >= cfg.threshold
        # Hysteresis: silence only counts below neg_threshold, not merely below threshold.
        self._silence_run = self._silence_run + 1 if prob < cfg.neg_threshold else 0
        speech_frames = (self.position - self._utt_start) // FRAME_SAMPLES

        forced = speech_frames >= self._max_frames
        if self._silence_run >= self._min_silence or forced:
            # The turn ended where the trailing silence began, not now.
            end_at = self.position - self._silence_run * FRAME_SAMPLES
            audio = np.concatenate(self._utterance)
            # The tail = everything not already handed out in a pause chunk.
            tail = np.concatenate(self._utterance[self._chunk_from:] or [frame[:0]])
            self.in_speech = False
            self._speech_run = self._silence_run = 0
            self._utterance = []
            return VADEvent(EventType.SPEECH_END, self.position, end_at, audio, tail,
                            self._chunk_speech, forced)

        # Mid-utterance pause: hand the speech so far to incremental ASR, keep listening.
        pending = len(self._utterance) - self._chunk_from
        if self._silence_run == self._pause and pending >= self._min_chunk:
            chunk = np.concatenate(self._utterance[self._chunk_from:])
            speech, self._chunk_speech = self._chunk_speech, 0
            self._chunk_from = len(self._utterance)
            at = self.position - self._silence_run * FRAME_SAMPLES
            return VADEvent(EventType.SPEECH_PAUSE, self.position, at, chunk=chunk,
                            chunk_speech_frames=speech)
        return None


class StreamingVAD:
    """SileroVAD + Segmenter wired together, fed int16 frames. This is the one the
    session layer uses; it hides the float conversion and state management."""

    def __init__(self, cfg: VADConfig):
        self.model = SileroVAD(cfg.model_path)
        self.segmenter = Segmenter(cfg)
        self.last_prob = 0.0

    def reset(self) -> None:
        self.model.reset()
        self.segmenter.reset()

    def process(self, pcm: np.ndarray, synthetic: bool = False) -> VADEvent | None:
        """pcm: one int16 frame. synthetic=True marks filler inserted for a *lost*
        packet: we reuse the last probability instead of scoring artificial audio,
        so one dropped packet can't look like a pause and split an utterance in two."""
        if not synthetic:
            self.last_prob = self.model(pcm.astype(np.float32) / 32768.0)
        return self.segmenter.push(pcm, self.last_prob)
