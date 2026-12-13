"""An in-process async event bus — the backbone of the "event-driven" design.

The challenge explicitly rewards *decoupling of ingestion, inference, and rendering*.
The way we get that: components never call each other directly. They **publish** named
events and **subscribe** to the ones they care about. VAD publishes `speech_end`; the
turn manager subscribes to it; ASR publishes `transcript`; and so on. No component
holds a reference to another, so any one can be swapped, tested, or re-timed in
isolation.

Each subscriber gets its own asyncio.Queue. That is what makes the pipeline naturally
concurrent: a producer drops an event into every interested queue and moves on, while
each consumer drains its own queue at its own pace in its own task.

One rule matters for a real-time system: **a slow consumer must never stall the
pipeline.** So a bounded queue, when full, drops its *oldest* event to make room rather
than blocking the publisher. Backpressure is a choice we make per subscriber (via
maxsize), not something imposed on everyone by the slowest link.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any


def now_ms() -> float:
    """Monotonic clock in milliseconds. Used for every latency measurement, so it must
    be perf_counter (monotonic), never wall-clock time."""
    return time.perf_counter() * 1000


@dataclass(slots=True)
class Event:
    name: str
    data: dict[str, Any] = field(default_factory=dict)
    t: float = field(default_factory=now_ms)  # when it was published


class EventBus:
    def __init__(self) -> None:
        # Each entry: (names this subscriber wants or None = all, its queue).
        self._subs: list[tuple[set[str] | None, asyncio.Queue[Event]]] = []

    def subscribe(self, *names: str, maxsize: int = 0) -> asyncio.Queue[Event]:
        """Return a queue that will receive the named events (or all events if none are
        named). maxsize=0 means unbounded; a positive maxsize opts into oldest-drops."""
        q: asyncio.Queue[Event] = asyncio.Queue(maxsize)
        self._subs.append((set(names) or None, q))
        return q

    def unsubscribe(self, q: asyncio.Queue[Event]) -> None:
        self._subs = [s for s in self._subs if s[1] is not q]

    def publish(self, name: str, **data: Any) -> Event:
        ev = Event(name, data)
        for names, q in self._subs:
            if names is None or name in names:
                try:
                    q.put_nowait(ev)
                except asyncio.QueueFull:
                    # Drop the oldest so a lagging observer can't back up the whole bus.
                    q.get_nowait()
                    q.put_nowait(ev)
        return ev
