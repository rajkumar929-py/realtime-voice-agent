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

### Docker (one command)

```bash
docker build -t voice-agent .
docker run --rm -p 8000:8000 -v "$PWD/models:/app/models" voice-agent
# open http://localhost:8000  (weights are fetched into models/ on first run)
```

### Local

```bash
# 1. install dependencies (a virtualenv is recommended)
pip install -r requirements.txt          # runtime
pip install -r requirements-dev.txt      # + test tooling

# 2. fetch the model weights into models/ (silero VAD + Piper TTS; Moonshine ASR
#    auto-downloads on first use). Names are in server/config.py.
bash scripts/fetch_models.sh

# 3. run the server, then open http://localhost:8000 in a browser
python -m uvicorn server.app:app --port 8000
#    hard-refresh the page (Ctrl+Shift+R) after any client change

# transport + VAD + vision only, with no models loaded:
VA_PIPELINE=0 python -m uvicorn server.app:app --port 8000
```

## Testing & benchmarks

```bash
pytest -q                          # 26 tests: VAD, vision, ASR/TTS, session, agent
python -m tools.bench_e2e --trials 6   # end-to-end TTFAB + barge-in latency
curl -s localhost:8000/metrics         # live latency percentiles + counters
```

## Layout

```
server/      the async pipeline (one module per responsibility)
client/      browser capture + playback
tools/       benchmarks and offline evaluation
tests/       one suite per component
report/      the project report (LaTeX + PDF)
models/      ONNX weights — git-ignored, not committed
```
