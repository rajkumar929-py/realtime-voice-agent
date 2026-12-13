"""Evaluate frame selection: compute spent vs. visual information kept.

Replays the synthetic scenario (tools/synth_video.py) frame by frame, exactly as the
server's video worker would see it, through several policies. Every 2 s it asks each
policy "which images would you send to the model right now?" and scores the answer
against ground truth. This is the concrete "compute saved vs. information retained"
measurement for the report.

Frame-level (selectors only):
  keyframes   how many frames were kept (fewer = less compute)
  coverage    content states (>= 1 s long) captured by at least one keyframe
  sharp       keyframes that are not motion-blurred / mid-transition
  redundant   keyframes repeating the previous keyframe's state (false triggers)
  delay       state start -> keyframe committed (median)

Query-level (all policies; 15 s window, user started speaking 2 s ago):
  tokens      visual tokens sent per question (Qwen2.5-VL counting)
  recall      distinct contents in the window that appear in the images sent
  current     the images include what is on screen right now
  sharp imgs  images sent that are not motion-blurred

    python -m tools.eval_frames              # prints a markdown table
    python -m tools.eval_frames --ablation   # also runs component ablations
"""
from __future__ import annotations

import argparse
import io
import time

import numpy as np
from PIL import Image

from server.config import VisionConfig
from server.vision import (Frame, FrameSelector, Keyframe, KeyframeBuffer, analyze,
                           image_tokens)
from tools.synth_video import scenario

WINDOW_S = 15
QUERY_EVERY_S = 2
SPEECH_S = 2         # the question took 2 s to ask
MIN_STATE_S = 1.0    # states shorter than this are not required to be captured


class NaiveSelector:
    """Baseline: keyframe whenever raw pixels differ from the last keyframe by more than
    a mean-absolute threshold. No normalisation, shift tolerance or settling — i.e. what
    you get without the robustness work. It is the thing our selector must beat."""

    def __init__(self, threshold: float = 6.0):
        self.threshold = threshold
        self.ref = None
        self.stats = {"frames": 0, "keyframes": 0}

    @staticmethod
    def _gray(jpeg: bytes) -> np.ndarray:
        im = Image.open(io.BytesIO(jpeg))
        im.draft("L", (112, 84))
        return np.asarray(im.convert("L").resize((112, 84)), dtype=np.float32)

    def push(self, frame: Frame) -> Keyframe | None:
        self.stats["frames"] += 1
        g = self._gray(frame.jpeg)
        if self.ref is None or np.abs(g - self.ref).mean() > self.threshold:
            self.ref = g
            self.stats["keyframes"] += 1
            return Keyframe(frame, "naive", 1.0)
        return None


def _cpu_name() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or "unknown CPU"


def run(cfg: VisionConfig, seed: int = 0) -> tuple[dict, list[str]]:
    frames_raw, states = scenario(seed)
    must = {s.id for s in states if s.end - s.start >= MIN_STATE_S}
    state_of, motion_of = {}, {}
    frames: list[Frame] = []
    t0 = time.perf_counter()
    for i, (t_ms, jpeg, gt) in enumerate(frames_raw):
        frames.append(Frame(i, t_ms, jpeg, analyze(jpeg)))
        state_of[i], motion_of[i] = gt.state, gt.motion
    analyze_ms = (time.perf_counter() - t0) * 1000 / len(frames)

    selectors = {"ours": FrameSelector(cfg), "naive-diff": NaiveSelector()}
    buffers = {k: KeyframeBuffer(cfg) for k in selectors}
    committed: dict[str, list[tuple[float, Keyframe]]] = {k: [] for k in selectors}
    queries: dict[str, list[dict]] = {k: [] for k in
                                      ("latest only", "uniform 1 fps", "uniform 0.2 fps",
                                       "all frames", "naive-diff", "ours")}
    select_ms = []
    full_tok = image_tokens(448, 336)
    label = {s.id: s.label for s in states}
    frames_by_t = {f.t: f for f in frames}

    def score(name: str, now: float, seqs: list[int], tokens: int) -> None:
        # Recall is over distinct *content*: the same scene at 40 s and 50 s looks
        # identical, so one image of it answers questions about both.
        in_window = {state_of[f.seq] for f in frames if now - WINDOW_S * 1000 <= f.t <= now}
        need = {label[s] for s in in_window & must}
        seen = {label[state_of[s]] for s in seqs}
        queries[name].append({
            "tokens": tokens,
            "recall": len(need & seen) / len(need) if need else 1.0,
            "current": label[state_of[frames_by_t[now].seq]] in seen,
            "sharp": np.mean([not motion_of[s] for s in seqs]) if seqs else 0.0,
            "images": len(seqs),
        })

    for f in frames:
        t_cpu = time.perf_counter()
        for name, sel in selectors.items():
            kf = sel.push(f)
            if kf is not None:
                buffers[name].add(kf)
                committed[name].append((f.t, kf))
        select_ms.append((time.perf_counter() - t_cpu) * 1000)

        if f.t < 4000 or f.t % (QUERY_EVERY_S * 1000):
            continue
        now = f.t
        window = [g for g in frames if now - WINDOW_S * 1000 <= g.t <= now]
        score("latest only", now, [f.seq], full_tok)
        u1 = [g.seq for g in window if (now - g.t) % 1000 == 0]
        score("uniform 1 fps", now, u1, full_tok * len(u1))
        u5 = [g.seq for g in window if (now - g.t) % 5000 == 0]
        score("uniform 0.2 fps", now, u5, full_tok * len(u5))
        score("all frames", now, [g.seq for g in window], full_tok * len(window))
        for name in selectors:
            ctx = buffers[name].select(now, f, speech_start=now - SPEECH_S * 1000)
            score(name, now, [i.seq for i in ctx.images], ctx.tokens)

    # ------------------------------------------------------------ report
    lines = [f"Synthetic scenario: {len(frames)} frames ({frames[-1].t / 1000 + 0.25:.0f} s at "
             f"{round(1000 * len(frames) / frames[-1].t)} fps), {len(states)} content states, "
             f"{len(must)} lasting >= {MIN_STATE_S:.0f} s.",
             f"Frame analysis {analyze_ms:.1f} ms/frame; selector update "
             f"{np.mean(select_ms) / 2:.2f} ms/frame ({_cpu_name()}).", "",
             "**Keyframe selection**", "",
             "| selector | keyframes kept | coverage | sharp | redundant | median delay |",
             "|---|---|---|---|---|---|"]
    summary = {}
    for name, items in committed.items():
        kept = [kf for _, kf in items]
        covered = {state_of[kf.frame.seq] for kf in kept} & must
        sharp = np.mean([not motion_of[kf.frame.seq] for kf in kept])
        redundant = sum(1 for a, b in zip(kept, kept[1:])
                        if state_of[a.frame.seq] == state_of[b.frame.seq])
        delays = []
        for s in states:
            if s.id not in must:
                continue
            hits = [t for t, kf in items if state_of[kf.frame.seq] == s.id]
            if hits:
                delays.append(min(hits) / 1000 - s.start)
        summary[name] = dict(keyframes=len(kept), coverage=len(covered) / len(must))
        lines.append(f"| {name} | {len(kept)} / {len(frames)} ({len(kept) / len(frames):.0%}) | "
                     f"{len(covered)}/{len(must)} ({len(covered) / len(must):.0%}) | {sharp:.0%} | "
                     f"{redundant} | {np.median(delays):.2f} s |")
    lines += ["", f"**What the model receives per question** ({len(queries['ours'])} questions, "
              f"{WINDOW_S} s window)", "",
              "| policy | images | visual tokens | recall | current scene | sharp images |",
              "|---|---|---|---|---|---|"]
    for name, qs in queries.items():
        m = {k: np.mean([q[k] for q in qs]) for k in qs[0]}
        summary[name + " (query)"] = m
        lines.append(f"| {name} | {m['images']:.1f} | {m['tokens']:.0f} | {m['recall']:.0%} | "
                     f"{m['current']:.0%} | {m['sharp']:.0%} |")
    return summary, lines


ABLATIONS = {
    "full method": {},
    "no shift tolerance (radius 0)": {"shift_radius": 0},
    "no settling (commit on first changed frame)": {"settle_frames": 1, "still_frac": 1.0},
    "no transient rejection": {"revert_frames": 10_000},
    "budget 300 tokens": {"token_budget": 300},
    "budget 1000 tokens": {"token_budget": 1000},
}


def ablation(seeds: list[int]) -> list[str]:
    lines = ["", f"**Ablation** (mean over seeds {seeds})", "",
             "| variant | keyframes | coverage | tokens / question | recall |",
             "|---|---|---|---|---|"]
    for name, over in ABLATIONS.items():
        rows = [run(VisionConfig(**over), seed)[0] for seed in seeds]
        kf = np.mean([r["ours"]["keyframes"] for r in rows])
        cov = np.mean([r["ours"]["coverage"] for r in rows])
        tok = np.mean([r["ours (query)"]["tokens"] for r in rows])
        rec = np.mean([r["ours (query)"]["recall"] for r in rows])
        lines.append(f"| {name} | {kf:.1f} | {cov:.0%} | {tok:.0f} | {rec:.0%} |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ablation", action="store_true", help="also run component ablations")
    ap.add_argument("--out", help="also write the markdown report here")
    args = ap.parse_args()
    _, lines = run(VisionConfig(), args.seed)
    if args.ablation:
        lines += ablation([0, 1, 2])
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
