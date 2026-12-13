"""Latency histograms and counters, shared across sessions, exposed at /metrics.

Every number the benchmarks and the report quote comes through here: observe() records
a timing sample (keeping a rolling window), inc() counts an event, and summary() returns
percentiles. Percentiles, not just the mean, because a real-time target is about the
bad case — a p90/p99 TTFAB over 500 ms matters even if the mean is fine.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np


class Metrics:
    def __init__(self, window: int = 2000):
        self.counters: dict[str, int] = defaultdict(int)
        self._samples: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))

    def inc(self, name: str, by: int = 1) -> None:
        self.counters[name] += by

    def observe(self, name: str, value_ms: float) -> None:
        self._samples[name].append(value_ms)

    def summary(self) -> dict:
        lat = {}
        for name, vals in self._samples.items():
            if not vals:
                continue
            a = np.fromiter(vals, dtype=float)
            lat[name] = {
                "n": len(a),
                "mean": round(float(a.mean()), 2),
                "p50": round(float(np.percentile(a, 50)), 2),
                "p90": round(float(np.percentile(a, 90)), 2),
                "p99": round(float(np.percentile(a, 99)), 2),
                "max": round(float(a.max()), 2),
            }
        return {"counters": dict(self.counters), "latency_ms": lat}


METRICS = Metrics()
