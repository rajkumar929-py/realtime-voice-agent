# Submission — Real-Time Multimodal Voice Agent

**Name:** K Raj Kumar  **Roll No.:** 2025MCS2744

## Deliverables

1. **Codebase** — this archive, and the Git history at
   https://github.com/rajkumar929-py/realtime-voice-agent
2. **Report** — `report/report.pdf` (source: `report/report.tex`, editable on Overleaf)
3. **Demo video** — `demo/demo.mp4`

## What this is

A low-latency streaming multimodal voice agent. The browser streams webcam video and
microphone audio over a WebSocket; the server detects the end of speech, transcribes it,
selects the few video frames worth reasoning over, queries a vision-language model, and
streams synthesized speech back — targeting Time-To-First-Audio-Byte (TTFAB) under 500 ms
and barge-in (interruption) under 150 ms. Built in four phases; see the report for the
design and measured results.

## Contents

```
server/      the async pipeline (one module per responsibility)
client/      browser capture + playback (plain HTML/JS, no build step)
tools/       end-to-end benchmark + offline frame-selection evaluation
tests/       26 automated tests, one suite per component
scripts/     model fetch + container entrypoint
report/      the project report (LaTeX + compiled PDF)
demo/        the demo video
Dockerfile / .dockerignore
requirements.txt / requirements-dev.txt
```

Model weights (ONNX) are **not** included (they are large and license-bound). The server
expects them under `models/`; names are in `server/config.py`. `scripts/fetch_models.sh`
downloads them, and the Docker image fetches them automatically on first run.

## How to run

### Docker (one command — recommended for the demo)

```bash
docker build -t voice-agent .
docker run --rm -p 8000:8000 -v "$PWD/models:/app/models" voice-agent
# open http://localhost:8000  (the container fetches the VAD/TTS weights on first run)
```

### Local

```bash
pip install -r requirements.txt           # + requirements-dev.txt for tests
bash scripts/fetch_models.sh              # download VAD + Piper weights into models/
python -m uvicorn server.app:app --port 8000     # open http://localhost:8000
pytest -q                                  # 26 passed
```

## Reproducing the latency numbers

```bash
# Laptop / CI, no GPU — deterministic mock VLM (architecture + barge-in):
python -m tools.bench_e2e --trials 8

# Against the real Qwen2.5-VL-3B (any OpenAI-compatible endpoint, e.g. vLLM):
python -m tools.bench_e2e --trials 8 --vlm openai \
    --base-url http://localhost:8001 --model Qwen/Qwen2.5-VL-3B-Instruct

# Phase 2 frame-selection efficiency (reproduces the report's Table 1):
python -m tools.eval_frames

# Live latency percentiles + counters while the server runs:
curl -s localhost:8000/metrics
```

> **Note on the benchmark.** The mock VLM mimics a T4-served 3B model's token timing
> (`VA_LLM_MOCK_TTFT_MS`, `VA_LLM_MOCK_TOKENS_PER_S`) so the pipeline can be timed on a
> laptop. Absolute TTFAB on a slow CPU is dominated by local TTS and will be higher than
> the report's T4 figures; the report's sub-500 ms numbers are from the real Qwen2.5-VL-3B
> served by vLLM on a T4 (run the `--vlm openai` command above to reproduce them). The
> **barge-in** and **frame-selection** tables reproduce on any machine.
