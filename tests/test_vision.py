"""Vision tests: robust change detection, the keyframe selector, and token budgeting.

Real JPEGs are synthesized with PIL so analyze() runs for real, then the change
detector and selector are driven with them.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from server.config import VisionConfig
from server.vision import (Frame, FrameSelector, Keyframe, KeyframeBuffer,
                           analyze, change_score, image_tokens)

W, H = 448, 336


def make_jpeg(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), "RGB").save(buf, "JPEG", quality=90)
    return buf.getvalue()


def base_image() -> np.ndarray:
    """A horizontal gradient + light texture: non-degenerate histogram, some sharpness."""
    rng = np.random.default_rng(0)
    grad = np.linspace(30, 170, W)[None, :, None] * np.ones((H, 1, 3))
    noise = rng.integers(0, 12, size=(H, W, 3))
    return np.clip(grad + noise, 0, 255)


BASE = base_image()
CFG = VisionConfig()


def _grid(arr: np.ndarray):
    return analyze(make_jpeg(arr)).grid


def test_change_score_ignores_exposure_and_shake_but_sees_a_new_object():
    base = _grid(BASE)

    # Re-encode of the same scene: essentially no change.
    same = change_score(base, _grid(BASE), CFG.cell_thresh, CFG.shift_radius)

    # Monotonic brightness change (exposure/white balance) -> histogram match cancels it.
    brighter = change_score(base, _grid(np.clip(BASE * 1.15, 0, 255)),
                            CFG.cell_thresh, CFG.shift_radius)

    # Small horizontal shift (~8 px = half a cell): within the shake tolerance.
    shifted = change_score(base, _grid(np.roll(BASE, 8, axis=1)),
                           CFG.cell_thresh, CFG.shift_radius)

    # A solid object dropped into the interior: a real change.
    obj = BASE.copy()
    obj[120:240, 160:300] = [210, 40, 40]
    object_score = change_score(base, _grid(obj), CFG.cell_thresh, CFG.shift_radius)

    assert same < CFG.change_frac, f"re-encode flagged as change ({same})"
    assert brighter < CFG.change_frac, f"exposure change not neutralised ({brighter})"
    assert shifted < CFG.change_frac, f"small shift not tolerated ({shifted})"
    assert object_score >= CFG.change_frac, f"new object missed ({object_score})"
    assert object_score > 5 * max(same, brighter, shifted)  # clearly separable


def _frame(seq, t, feats):
    return Frame(seq, t, b"", feats)


def test_selector_commits_initial_then_on_a_settled_change():
    sel = FrameSelector(CFG)
    base_f = analyze(make_jpeg(BASE))
    obj = BASE.copy(); obj[120:240, 160:300] = [210, 40, 40]
    obj_f = analyze(make_jpeg(obj))

    # Frame 0: first frame is always the initial keyframe.
    kf0 = sel.push(_frame(0, 0.0, base_f))
    assert kf0 is not None and kf0.reason == "initial"

    # A second identical frame: no new information, no keyframe.
    assert sel.push(_frame(1, 100.0, base_f)) is None

    # Object appears and holds still: commit once it settles (settle_frames = 2).
    assert sel.push(_frame(2, 200.0, obj_f)) is None   # change begins, not yet still
    assert sel.push(_frame(3, 300.0, obj_f)) is None   # 1 still frame
    kf = sel.push(_frame(4, 400.0, obj_f))             # 2 still frames -> settled
    assert kf is not None and kf.reason == "settled"
    assert sel.stats["keyframes"] == 2


def test_selector_drops_a_transient():
    sel = FrameSelector(CFG)
    base_f = analyze(make_jpeg(BASE))
    obj = BASE.copy(); obj[120:240, 160:300] = [210, 40, 40]
    obj_f = analyze(make_jpeg(obj))

    sel.push(_frame(0, 0.0, base_f))                   # initial
    sel.push(_frame(1, 100.0, obj_f))                  # change begins
    sel.push(_frame(2, 200.0, base_f))                 # reverted 1
    sel.push(_frame(3, 300.0, base_f))                 # reverted 2 -> transient dropped
    assert sel.stats["keyframes"] == 1                 # only the initial survived
    assert sel.stats["transients_dropped"] == 1


def test_image_tokens_matches_qwen_accounting():
    assert image_tokens(448, 336) == 194   # 16*12 + 2
    assert image_tokens(224, 168) == 50    # 8*6 + 2


def test_select_respects_token_budget_and_prefers_the_live_frame():
    cfg = VisionConfig(token_budget=260)   # room for the live frame + ~1 small context
    buf = KeyframeBuffer(cfg)
    # Two visually distinct keyframes in the buffer.
    for seq, color in ((0, [200, 40, 40]), (1, [40, 200, 40])):
        arr = BASE.copy(); arr[120:240, 160:300] = color
        jpeg = make_jpeg(arr)
        buf.add(Keyframe(Frame(seq, float(seq * 1000), jpeg, analyze(jpeg)), "settled", 0.5))

    live_arr = BASE.copy(); live_arr[120:240, 160:300] = [40, 40, 200]
    live = Frame(99, 5000.0, make_jpeg(live_arr), analyze(make_jpeg(live_arr)))

    ctx = buf.select(now=5000.0, latest=live, speech_start=None)
    assert ctx.tokens <= cfg.token_budget
    assert ctx.images[-1].role == "current" or any(i.role == "current" for i in ctx.images)
    assert any(i.seq == 99 for i in ctx.images), "the live frame must be included"

    # 'latest' policy is the baseline: only ever the current frame.
    cfg_latest = VisionConfig(policy="latest")
    only = KeyframeBuffer(cfg_latest).select(now=5000.0, latest=live)
    assert len(only.images) == 1 and only.images[0].role == "current"
