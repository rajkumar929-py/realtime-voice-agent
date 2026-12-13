"""Synthetic webcam scenario with ground truth, for evaluating frame selection.

Renders a 90 s, 448x336 "webcam" stream at 4 fps (JPEG q70, like the browser sends).
Real content changes ("states") are mixed with the nuisances a real webcam produces
that must NOT create keyframes:

  always  : head/torso sway (up to ~9 px), sensor noise, JPEG artefacts, slow
            auto-exposure drift
  events  : an exposure jump, a hand passing through, camera shake, the room dimming

Every frame carries ground truth: which content state is visible, and whether the frame
is mid-motion (blurred / partial). That is what lets eval_frames.py score a selector for
coverage, sharpness and redundancy against the truth.

    python -m tools.synth_video out_dir/   # writes frames + labels.json to inspect
"""
from __future__ import annotations

import io
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 448, 336
FPS = 4
DURATION_S = 90


@dataclass
class State:
    id: int
    label: str
    start: float  # seconds
    end: float


@dataclass
class FrameGT:
    t_ms: float
    state: int
    motion: bool


# ------------------------------------------------------------------ props
def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _prop(kind: str) -> Image.Image:
    """RGBA sprite for a held-up or placed object."""
    if kind in ("red mug", "blue mug"):
        col = (200, 40, 40) if kind == "red mug" else (40, 70, 200)
        im = Image.new("RGBA", (110, 100))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((5, 5, 80, 95), 12, fill=col)
        d.ellipse((70, 25, 105, 70), outline=col, width=9)
        return im
    if kind == "text card":
        im = Image.new("RGBA", (150, 95), (245, 245, 240, 255))
        d = ImageDraw.Draw(im)
        d.text((12, 12), "SALE", fill=(10, 10, 10), font=_font(30))
        d.text((12, 50), "42%", fill=(200, 20, 20), font=_font(30))
        return im
    if kind == "green phone":
        im = Image.new("RGBA", (38, 66))
        ImageDraw.Draw(im).rounded_rectangle((0, 0, 37, 65), 6, fill=(30, 160, 60))
        return im
    if kind == "physics book":
        im = Image.new("RGBA", (120, 150), (230, 200, 40, 255))
        d = ImageDraw.Draw(im)
        d.text((10, 60), "PHYSICS", fill=(20, 20, 90), font=_font(20))
        return im
    if kind == "orange ball":
        im = Image.new("RGBA", (80, 80))
        ImageDraw.Draw(im).ellipse((0, 0, 79, 79), fill=(240, 140, 20))
        return im
    if kind == "purple box":
        im = Image.new("RGBA", (100, 80))
        ImageDraw.Draw(im).rectangle((0, 0, 99, 79), fill=(130, 50, 170))
        return im
    if kind == "hand":
        im = Image.new("RGBA", (120, 90))
        ImageDraw.Draw(im).ellipse((0, 0, 119, 89), fill=(205, 160, 130))
        return im
    raise ValueError(kind)


def _room(rng: np.random.Generator, alt: bool = False) -> np.ndarray:
    """Static background: wall + desk + furniture, with low-frequency texture."""
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    if not alt:
        d.rectangle((0, 0, W, 230), fill=(170, 175, 160))
        d.rectangle((0, 230, W, H), fill=(120, 85, 55))        # desk
        d.rectangle((20, 30, 110, 200), fill=(90, 60, 40))     # bookshelf
        for i, c in enumerate([(160, 30, 30), (30, 90, 150), (200, 170, 60), (60, 120, 60)]):
            d.rectangle((28 + i * 20, 45, 42 + i * 20, 100), fill=c)
        d.rectangle((340, 40, 420, 120), fill=(200, 210, 220))  # picture frame
        d.line((380, 230, 395, 150), fill=(40, 40, 40), width=5)  # lamp
        d.ellipse((370, 130, 420, 160), fill=(230, 220, 150))
    else:  # camera turned towards a window
        d.rectangle((0, 0, W, H), fill=(205, 200, 190))
        d.rectangle((90, 40, 360, 250), fill=(150, 195, 235))  # sky
        d.rectangle((90, 190, 360, 250), fill=(80, 140, 70))   # trees
        d.rectangle((215, 40, 230, 250), fill=(240, 240, 240))
        d.rectangle((0, 280, W, H), fill=(100, 100, 110))
    a = np.asarray(im, dtype=np.float32)
    tex = rng.normal(0, 8, (H // 16 + 1, W // 16 + 1, 1))
    tex = np.kron(tex, np.ones((16, 16, 1)))[:H, :W]
    return np.clip(a + tex, 0, 255)


# ------------------------------------------------------------------ scenario
# (start_s, end_s, prop, mode): mode "hold" = enters, held, leaves; "place" = stays;
# "wave" = moves the whole time it is in view, then is held still
SCRIPT = [
    (10, 15, "red mug", "hold"),
    (22, 27.5, "text card", "hold"),
    (34, 90, "green phone", "place"),
    (45, 49.5, "blue mug", "hold"),
    (72, 77, "physics book", "wave"),
    (80, 81.75, "orange ball", "hold"),
    (82.25, 84, "purple box", "hold"),
]
HAND = (18, 18.5)            # transient: passes through in 0.5 s
EXPOSURE_JUMP = (5, 9, 1.25)
SHAKE = (30, 32)
DIM = (40, 41, 0.75)        # ramps to 75 % brightness and stays
SCENE_CUT = (52, 60)        # camera pointed elsewhere
AWAY = (63, 69)             # person leaves the frame
ENTER_S, LEAVE_S = 0.75, 0.5


def _prop_pose(mode: str, t: float, start: float, end: float, place_xy):
    """(x, y, moving) for a prop at time t, or None if not visible."""
    if not (start <= t < end):
        return None
    hold_xy = (150, 120)
    if mode == "place":
        k = min(1.0, (t - start) / 0.5)
        x0, y0 = place_xy
        return x0, y0 + (1 - k) * 60, k < 1.0
    if mode == "wave" and t < end - 2.0:
        x = 150 + 90 * math.sin(2 * math.pi * (t - start) / 1.4)
        return x, 110, True
    if t < start + ENTER_S:  # entering from below
        k = (t - start) / ENTER_S
        return hold_xy[0], H - k * (H - hold_xy[1]), True
    if t >= end - LEAVE_S:   # leaving downwards
        k = (t - (end - LEAVE_S)) / LEAVE_S
        return hold_xy[0], hold_xy[1] + k * (H - hold_xy[1]), True
    return hold_xy[0], hold_xy[1], False


def _paste(base: Image.Image, sprite: Image.Image, x: float, y: float, blur: bool) -> None:
    if blur:
        sprite = sprite.filter(ImageFilter.GaussianBlur(3))
    base.paste(sprite, (int(x), int(y)), sprite)


def states_at(t: float) -> tuple[str, bool]:
    """Ground-truth content label and motion flag at time t."""
    parts, moving = [], False
    if SCENE_CUT[0] <= t < SCENE_CUT[1]:
        return "window view", False
    if not (AWAY[0] <= t < AWAY[1] + 1.0):
        parts.append("person")
    if AWAY[0] - 1.0 <= t < AWAY[0] or AWAY[1] <= t < AWAY[1] + 1.0:
        moving = True  # walking out / back in
    for start, end, prop, mode in SCRIPT:
        pose = _prop_pose(mode, t, start, end, (300, 200))
        if pose is not None:
            parts.append(prop)
            moving |= pose[2]
    return " + ".join(parts) or "empty room", moving


def render(seed: int = 0):
    """Yield (t_ms, jpeg_bytes, label, motion) for every frame."""
    rng = np.random.default_rng(seed)
    room, window = _room(rng), _room(rng, alt=True)
    props = {p: _prop(p) for _, _, p, _ in SCRIPT}
    hand = _prop("hand")
    for i in range(DURATION_S * FPS):
        t = i / FPS
        label, motion = states_at(t)
        if label == "window view":
            img = Image.fromarray(window.astype(np.uint8))
        else:
            img = Image.fromarray(room.astype(np.uint8))
            d = ImageDraw.Draw(img)
            # person, swaying continuously (a talking head)
            if "person" in label or AWAY[0] - 1.0 <= t < AWAY[0] or AWAY[1] <= t < AWAY[1] + 1.0:
                sx = 6 * math.sin(2 * math.pi * t / 3.1) + 3 * math.sin(2 * math.pi * t / 1.7)
                sy = 2 * math.sin(2 * math.pi * t / 2.3)
                if AWAY[0] - 1.0 <= t < AWAY[0]:
                    sx += (t - (AWAY[0] - 1.0)) * 260         # walks out to the right
                elif AWAY[1] <= t < AWAY[1] + 1.0:
                    sx += (AWAY[1] + 1.0 - t) * 260           # walks back in
                cx, cy = 224 + sx, 120 + sy
                d.ellipse((cx - 150, cy + 70, cx + 150, cy + 330), fill=(50, 80, 140))  # torso
                d.ellipse((cx - 48, cy - 60, cx + 48, cy + 60), fill=(205, 160, 130))   # head
                d.ellipse((cx - 50, cy - 66, cx + 50, cy - 20), fill=(50, 35, 25))       # hair
            for start, end, prop, mode in SCRIPT:
                pose = _prop_pose(mode, t, start, end, (300, 200))
                if pose is not None:
                    _paste(img, props[prop], pose[0], pose[1], pose[2])
            if HAND[0] <= t < HAND[1]:
                k = (t - HAND[0]) / (HAND[1] - HAND[0])
                _paste(img, hand, -120 + k * (W + 120), 150, True)
        a = np.asarray(img, dtype=np.float32)
        gain = 1 + 0.04 * math.sin(2 * math.pi * t / 20)      # slow auto-exposure drift
        if EXPOSURE_JUMP[0] <= t < EXPOSURE_JUMP[1]:
            gain *= EXPOSURE_JUMP[2]
        if t >= DIM[0]:
            gain *= 1 - (1 - DIM[2]) * min(1.0, (t - DIM[0]) / (DIM[1] - DIM[0]))
        a = a * gain + rng.normal(0, 4, a.shape)
        if SHAKE[0] <= t < SHAKE[1]:
            a = np.roll(a, (int(rng.integers(-3, 4)), int(rng.integers(-3, 4))), axis=(0, 1))
        buf = io.BytesIO()
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=70)
        yield t * 1000, buf.getvalue(), label, motion


def scenario(seed: int = 0):
    """Render everything. Returns (frames, states), where frames are
    (t_ms, jpeg, FrameGT) and states are the distinct content periods."""
    frames, states = [], []
    for t_ms, jpeg, label, motion in render(seed):
        if not states or states[-1].label != label:
            if states:
                states[-1].end = t_ms / 1000
            states.append(State(len(states), label, t_ms / 1000, DURATION_S))
        frames.append((t_ms, jpeg, FrameGT(t_ms, states[-1].id, motion)))
    return frames, states


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic")
    out.mkdir(parents=True, exist_ok=True)
    frames, states = scenario()
    for t_ms, jpeg, gt in frames:
        (out / f"{int(t_ms):06d}.jpg").write_bytes(jpeg)
    (out / "labels.json").write_text(json.dumps(
        {"states": [asdict(s) for s in states], "frames": [asdict(f) for _, _, f in frames]},
        indent=1))
    print(f"{len(frames)} frames, {len(states)} states -> {out}/")
    for s in states:
        print(f"  {s.start:5.2f}-{s.end:5.2f}s  {s.label}")
