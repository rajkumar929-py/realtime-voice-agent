"""Vision-language model backends. Both stream text deltas and are cancellable.

  MockVLM          deterministic, needs no model or GPU. Its time-to-first-token and
                   token rate are configurable, so the whole pipeline can be built and
                   timed on a laptop against numbers a real 3B VLM would produce.
  OpenAICompatVLM  any OpenAI-compatible streaming endpoint — which is how a real model
                   served by vLLM (e.g. Qwen2.5-VL on a GPU) is reached. Switching to it
                   is a config change (VA_LLM_BACKEND=openai), no code change.

Streaming + cancellable is the whole point: the agent consumes tokens as they arrive
(so TTS can start early), and abandoning the consumer aborts generation.
"""
from __future__ import annotations

import asyncio
import base64
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol

from .config import LLMConfig

SYSTEM_PROMPT = (
    "You are a real-time voice assistant that can see the user through their camera. "
    "Your replies are spoken aloud, so: give the direct answer first in one to three "
    "words followed by a comma, then at most one or two short sentences (for example: "
    "'Red, the mug you showed me was red.'). Never use lists, markdown, emoji or symbols, "
    "and describe only what is actually visible in the images. The images are camera "
    "frames in time order: the LAST image is the live view right now; earlier images show "
    "what the camera saw before, as the note says."
)


@dataclass
class Message:
    role: str  # system | user | assistant
    text: str
    images: list[bytes] = field(default_factory=list)  # JPEG bytes, only on the newest question


class VLMBackend(Protocol):
    name: str

    def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield text deltas. Cancelling the consumer must abort generation."""


class MockVLM:
    """Fakes a real VLM's timing so the pipeline is realistic without a GPU."""

    def __init__(self, ttft_ms: float = 200, tokens_per_s: float = 40):
        self.name = "mock"
        self.ttft = ttft_ms / 1000
        self.tok_delay = 1 / tokens_per_s

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        user = messages[-1]
        seen = (f"I can see {len(user.images)} camera frame{'s' * (len(user.images) != 1)}"
                if user.images else "I can't see the camera right now")
        said = user.text.splitlines()[-1]  # drop the leading camera-note line, if any
        reply = (f"Sure, you said: {said.rstrip('.?!')}. {seen}, "
                 f"and this is turn {sum(m.role == 'user' for m in messages)} of our chat.")
        await asyncio.sleep(self.ttft)                       # time to first token
        for tok in re.findall(r"\S+\s*", reply):             # then token by token
            yield tok
            await asyncio.sleep(self.tok_delay)


class OpenAICompatVLM:
    """Talks to any OpenAI-compatible server (vLLM, etc.) with streaming."""

    def __init__(self, base_url: str, model: str, api_key: str = "none",
                 max_tokens: int = 120, temperature: float = 0.3, transport=None):
        import httpx

        self.name = f"openai/{model}"
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(30.0, connect=5.0), transport=transport)

    @staticmethod
    def _content(m: Message):
        if not m.images:
            return m.text

        def img_part(img: bytes):
            return {"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(img).decode()}}

        # Images first, then the (time-dependent) text note last.
        return [img_part(img) for img in m.images] + [{"type": "text", "text": m.text}]

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        body = {
            "model": self.model, "stream": True, "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": m.role, "content": self._content(m)} for m in messages],
        }
        # Leaving this context (including by cancellation) closes the HTTP stream, which
        # makes vLLM abort the request and free its slot — that's our cancel path.
        async with self._client.stream("POST", "/v1/chat/completions", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta


def load_vlm(cfg: LLMConfig) -> VLMBackend:
    if cfg.backend == "mock":
        return MockVLM(cfg.mock_ttft_ms, cfg.mock_tokens_per_s)
    if cfg.backend == "openai":
        return OpenAICompatVLM(cfg.base_url, cfg.model, cfg.api_key, cfg.max_tokens,
                               cfg.temperature)
    raise ValueError(f"unknown LLM backend {cfg.backend!r}")
