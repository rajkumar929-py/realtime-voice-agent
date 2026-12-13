"""Phase 2 — Visual buffering: decide which camera frames the model ever sees.

The camera sends a few frames per second, but almost every frame repeats the one
before it. Feeding them all to a vision-language model would multiply its prefill cost
(~194 tokens per 448x336 image for Qwen2.5-VL) for zero new information. So this module
is one long exercise in *throwing frames away safely*:

  1. Describe each frame cheaply — a 28x21 grid of average colours + a sharpness score
     (~2 ms of CPU, using libjpeg's reduced-size decode). We never compare full images.
  2. Detect *real* change, while ignoring the things a webcam changes on its own:
       - auto-exposure / white-balance drift  -> histogram-match before comparing
       - small head sway or camera shake      -> match each cell to the best nearby cell
       - sensor / JPEG noise                   -> averaged away inside each 16x16 cell
  3. "Settle": after a real change, wait for the scene to hold still, then keep the
     *sharpest* frame (not a motion-blurred one). If the scene snaps back (a hand waved
     past), drop the change entirely.
  4. Keep the committed keyframes in a small buffer and, at question time, pick a subset
     that fits a token budget — the live frame at full res, recent keyframes behind it.

The whole point is item (2): a dumb pixel-diff would fire on every exposure flicker and
keep hundreds of redundant frames. The robustness here is what turns "filtering" into
"compute saved *without* losing information".
"""
from __future__ import annotations

import io
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter

from .config import VisionConfig

GRID_W, GRID_H = 28, 21                     # analysis grid; one cell ~ 16x16 px of a 448x336 frame
_ANALYSIS_SIZE = (GRID_W * 4, GRID_H * 4)   # 112x84 analysis image (4x4 px per cell before pooling)


# ============================================================= per-frame features
@dataclass
class FrameFeatures:
    grid: np.ndarray   # (GRID_H, GRID_W, 3) float32, per-channel normalised
    sharpness: float   # variance of an edge image: high = crisp, low = motion-blurred
    width: int
    height: int


def analyze(jpeg: bytes) -> FrameFeatures:
    """Turn JPEG bytes into a tiny, comparison-ready fingerprint. Cheap on purpose."""
    im = Image.open(io.BytesIO(jpeg))
    width, height = im.size
    im.draft("RGB", _ANALYSIS_SIZE)   # ask libjpeg to decode at reduced size: very cheap
    small = im.convert("RGB").resize(_ANALYSIS_SIZE, Image.BILINEAR)
    a = np.asarray(small, dtype=np.float32)
    # Pool 4x4 blocks down to one cell each -> (GRID_H, GRID_W, 3).
    grid = a.reshape(GRID_H, 4, GRID_W, 4, 3).mean(axis=(1, 3))
    # Per-channel gain/offset normalisation: auto-exposure & white-balance shift and
    # scale a whole channel together, so subtracting the mean and dividing by the std
    # cancels them out (the +8 keeps a flat channel from exploding).
    grid = (grid - grid.mean(axis=(0, 1))) / (grid.std(axis=(0, 1)) + 8.0)
    lap = np.asarray(small.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    return FrameFeatures(grid.astype(np.float32), float(lap[1:-1, 1:-1].var()), width, height)


def match_histogram(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Remap each channel of `a` so its value *distribution* matches `b`'s.

    Any brightness change that preserves the ORDER of values — exposure, gamma, white
    balance, even the clipping a webcam does when over-exposed — disappears after this.
    A genuinely new object still differs, because its colours land in the wrong place."""
    n = a.shape[0] * a.shape[1]
    out = np.empty_like(a)
    for c in range(a.shape[2]):
        av, bv = a[..., c].ravel(), np.sort(b[..., c].ravel())
        srt = np.sort(av)
        # average rank of each value; ties (e.g. clipped cells) share a rank
        rank = (np.searchsorted(srt, av, "left") + np.searchsorted(srt, av, "right") - 1) / 2
        out[..., c] = np.interp(rank, np.arange(n), bv).reshape(a.shape[:2])
    return out


def _one_way(a: np.ndarray, b: np.ndarray, cell_thresh: float, radius: int) -> np.ndarray:
    """Cells of `a` with NO close match anywhere within +-radius cells of `b`, searched
    in half-cell steps. Half-cell positions are bilinear blends of neighbouring cells,
    so a scene nudged by ~8 px is matched by the average of two cells — which whole-cell
    shifts alone would miss on textured backgrounds. This is the shake/sway tolerance."""
    h, w = a.shape[:2]
    pb = np.pad(b, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    # Upsample by 2 (insert half-cell samples) so we can slide in half-cell steps.
    up = np.empty((2 * pb.shape[0] - 1, 2 * pb.shape[1] - 1, 3), dtype=np.float32)
    up[::2, ::2] = pb
    up[1::2, ::2] = (pb[:-1] + pb[1:]) / 2
    up[::2, 1::2] = (pb[:, :-1] + pb[:, 1:]) / 2
    up[1::2, 1::2] = (pb[:-1, :-1] + pb[1:, :-1] + pb[:-1, 1:] + pb[1:, 1:]) / 4
    best = np.full((h, w), np.inf, dtype=np.float32)
    for sy in range(4 * radius + 1):
        for sx in range(4 * radius + 1):
            cand = up[sy:sy + 2 * h:2, sx:sx + 2 * w:2]
            best = np.minimum(best, np.abs(a - cand).max(axis=2))  # worst channel diff
    return best > cell_thresh


def change_score(a: np.ndarray, b: np.ndarray, cell_thresh: float = 0.6,
                 radius: int = 1) -> float:
    """Fraction of grid cells that genuinely changed between two frames' grids.

    Symmetric (checked both directions), so new content AND removed content both count.
    The outer ring of cells is ignored: when the camera pans, new pixels slide in at the
    edges, which isn't information the user is trying to show; a held-up object lands in
    the interior."""
    a2b, b2a = match_histogram(a, b), match_histogram(b, a)
    changed = _one_way(a2b, b, cell_thresh, radius) | _one_way(b2a, a, cell_thresh, radius)
    return float(changed[1:-1, 1:-1].mean())


# ============================================================= keyframe selection
@dataclass
class Frame:
    seq: int
    t: float          # arrival time, server ms
    jpeg: bytes
    features: FrameFeatures


@dataclass
class Keyframe:
    frame: Frame
    reason: str       # initial | settled | timeout
    score: float      # change vs the previous keyframe
    small_jpeg: bytes = b""   # downscaled copy, filled lazily for low-priority context

    @property
    def t(self) -> float:
        return self.frame.t


class FrameSelector:
    """A per-frame state machine. Feed every camera frame to push(); it returns a
    Keyframe only when one is committed.

        IDLE      --(change vs last keyframe >= change_frac)--> CHANGING
        CHANGING  --(scene still for settle_frames)----------> commit the sharpest still frame
        CHANGING  --(max_settle_ms without ever settling)----> commit the sharpest changed frame
        CHANGING  --(scene back at last keyframe revert_frames)--> IDLE, keep nothing (transient)
    """

    def __init__(self, cfg: VisionConfig):
        self.cfg = cfg
        self.ref: Keyframe | None = None     # the last committed keyframe (our reference)
        self._prev: Frame | None = None
        self._changing_since: float | None = None
        self._still: list[Frame] = []        # current run of still frames while CHANGING
        self._changed: list[Frame] = []      # frames differing from ref while CHANGING
        self._reverted = 0
        self.stats = {"frames": 0, "keyframes": 0, "transients_dropped": 0}

    def _score(self, a: Frame, b: Frame) -> float:
        return change_score(a.features.grid, b.features.grid,
                            self.cfg.cell_thresh, self.cfg.shift_radius)

    def _commit(self, frame: Frame, reason: str, score: float) -> Keyframe:
        kf = Keyframe(frame, reason, score)
        self.ref = kf
        self._changing_since = None
        self._still, self._changed, self._reverted = [], [], 0
        self.stats["keyframes"] += 1
        return kf

    def push(self, frame: Frame) -> Keyframe | None:
        self.stats["frames"] += 1
        prev, self._prev = self._prev, frame
        cfg = self.cfg
        if self.ref is None:                      # the very first frame is always a keyframe
            return self._commit(frame, "initial", 1.0)

        vs_ref = self._score(frame, self.ref.frame)
        if self._changing_since is None:          # IDLE
            if vs_ref < cfg.change_frac:
                return None                        # nothing new; drop it
            self._changing_since = frame.t         # a change began — enter CHANGING
            self._still, self._changed, self._reverted = [], [], 0

        # ---- CHANGING ----
        if vs_ref < cfg.change_frac:               # back to how the scene was
            self._reverted += 1
            if self._reverted >= cfg.revert_frames:   # it was just a transient (a hand waved by)
                self._changing_since = None
                self._still, self._changed = [], []
                self.stats["transients_dropped"] += 1
            return None
        self._reverted = 0
        self._changed.append(frame)

        still = prev is not None and self._score(frame, prev) < cfg.still_frac
        self._still = self._still + [frame] if still else []
        if len(self._still) >= cfg.settle_frames:      # scene has settled: keep the crispest
            best = max(self._still, key=lambda f: f.features.sharpness)
            return self._commit(best, "settled", self._score(best, self.ref.frame))
        if frame.t - self._changing_since >= cfg.max_settle_ms:  # never settled: keep best anyway
            best = max(self._changed, key=lambda f: f.features.sharpness)
            return self._commit(best, "timeout", self._score(best, self.ref.frame))
        return None


# ============================================================= query-time selection
def image_tokens(width: int, height: int, patch: int = 28) -> int:
    """How many visual tokens Qwen2.5-VL spends on an image: one per 28x28 block (14 px
    patches, 2x2 merged), plus the two vision start/end markers. This is the currency
    the token_budget is spent in."""
    return math.ceil(width / patch) * math.ceil(height / patch) + 2


def downscale(jpeg: bytes, width: int, quality: int = 80) -> tuple[bytes, int, int]:
    im = Image.open(io.BytesIO(jpeg))
    h = round(im.height * width / im.width)
    im.draft("RGB", (width, h))
    small = im.convert("RGB").resize((width, h), Image.BILINEAR)
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=quality)
    return buf.getvalue(), width, h


@dataclass
class ImageForModel:
    jpeg: bytes
    seq: int
    t: float
    width: int
    height: int
    tokens: int
    role: str   # current | during_speech | context


@dataclass
class VisualContext:
    images: list[ImageForModel] = field(default_factory=list)  # oldest first

    @property
    def tokens(self) -> int:
        return sum(i.tokens for i in self.images)

    def describe(self, now: float) -> str:
        """One line for the prompt so the model knows when each image was taken."""
        if not self.images:
            return "(No camera image available.)"
        ages = ["live view now" if i.role == "current" else f"{(now - i.t) / 1000:.0f} s ago"
                for i in self.images]
        return f"(Camera images in time order, taken: {', '.join(ages)}.)"


class KeyframeBuffer:
    """Holds recent keyframes and builds the per-question image set within a budget."""

    def __init__(self, cfg: VisionConfig):
        self.cfg = cfg
        self.keyframes: deque[Keyframe] = deque(maxlen=cfg.max_keyframes)

    def add(self, kf: Keyframe) -> None:
        if not kf.small_jpeg:
            kf.small_jpeg, _, _ = downscale(kf.frame.jpeg, self.cfg.context_width)
        self.keyframes.append(kf)

    def select(self, now: float, latest: Frame | None,
               speech_start: float | None = None) -> VisualContext:
        """Pick images that fit cfg.token_budget, in priority order:
          1. the live frame (what the user is showing right now), full resolution;
          2. keyframes from while the user was speaking, full res if they fit;
          3. other recent keyframes, downscaled, as scene context.
        A keyframe almost identical to one already chosen is skipped (no wasted budget)."""
        cfg = self.cfg
        chosen: list[ImageForModel] = []
        grids: list[np.ndarray] = []
        budget = cfg.token_budget

        def redundant(f: Frame) -> bool:
            return any(change_score(f.features.grid, g, cfg.cell_thresh, cfg.shift_radius)
                       < cfg.change_frac for g in grids)

        def take(f: Frame, jpeg: bytes, w: int, h: int, role: str) -> bool:
            nonlocal budget
            tok = image_tokens(w, h)
            if tok > budget:
                return False
            budget -= tok
            chosen.append(ImageForModel(jpeg, f.seq, f.t, w, h, tok, role))
            grids.append(f.features.grid)
            return True

        if latest is not None and now - latest.t <= cfg.max_frame_age_ms:
            take(latest, latest.jpeg, latest.features.width, latest.features.height, "current")
        if cfg.policy == "latest":           # baseline mode: only ever the current frame
            return VisualContext(chosen)

        # A keyframe describes the scene until the NEXT keyframe, so the last one taken
        # before the window still shows what was visible at the window's start.
        window_start = now - cfg.context_window_ms
        kfs = list(self.keyframes)
        recent = [k for i, k in enumerate(kfs)
                  if k.t >= window_start or (i + 1 < len(kfs) and kfs[i + 1].t > window_start)]
        recent.reverse()                     # newest first: most relevant gets budget first
        during = [k for k in recent if speech_start is not None and k.t >= speech_start]
        for kf in during:
            f = kf.frame
            if redundant(f):
                continue
            if not take(f, f.jpeg, f.features.width, f.features.height, "during_speech"):
                take(f, kf.small_jpeg, *self._small_size(f), "during_speech")
        for kf in recent:
            if kf in during or redundant(kf.frame):
                continue
            take(kf.frame, kf.small_jpeg, *self._small_size(kf.frame), "context")

        chosen.sort(key=lambda i: i.t)       # back to oldest-first for the prompt
        return VisualContext(chosen)

    def _small_size(self, f: Frame) -> tuple[int, int]:
        w = self.cfg.context_width
        return w, round(f.features.height * w / f.features.width)
