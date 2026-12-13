# Real-Time Multimodal Voice Agent

A low-latency, event-driven voice assistant. The browser streams webcam video and
microphone audio over a WebSocket; the server watches the video, listens for the end
of your sentence, reasons about what it saw and heard with a vision-language model,
and streams synthesized speech back — aiming for a **Time-To-First-Audio-Byte (TTFAB)
under 500 ms** from the moment you stop talking. If you start talking again while it's
answering, it stops within ~150 ms (barge-in).

> **Status:** a from-scratch rebuild in progress, committed phase by phase so the git
> history reads as the design story. See the commit log for the journey.

## The pipeline

```
Browser  ──(audio 32ms chunks + video JPEGs)──►  WebSocket  ──►  Server
                                                                   │
   VAD        is the user talking? did they just stop? ────────────┤
   ASR        speech → text                                        │
   Vision     pick the few frames worth showing the model ────────┤
   VLM        text + frames → reasoning → text tokens             │
   TTS        text → audio chunks, streamed as produced ──────────┤
Browser  ◄──(audio chunks, played as they arrive)◄── WebSocket ◄───┘

   Barge-in: user talks mid-answer → cancel generation + playback (<150 ms)
```

The design is built in four phases, matching the challenge's task breakdown:

1. **Streaming ingestion & VAD** — robust transport, precise speech-boundary detection.
2. **Dynamic visual buffering** — send the model only the frames that carry new
   information, to protect its context budget.
3. **Pipelined streaming inference** — overlap VLM decoding and TTS so the first audio
   byte leaves before the full answer exists.
4. **Barge-in** — detect interruption and cancel generation + playback instantly.

## Quick start

_(Filled in as the phases land.)_

## Layout

```
server/      the async pipeline (one module per responsibility)
client/      browser capture + playback (added in Phase 1)
tools/       benchmarks and offline evaluation (added per phase)
tests/       one suite per component
models/      ONNX weights — git-ignored, not committed
```
