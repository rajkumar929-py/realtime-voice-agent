#!/usr/bin/env bash
# Download the model weights the server needs into ./models.
#
#   silero_vad.onnx              — VAD (Phase 1)
#   en_US-lessac-medium.onnx     — Piper TTS (Phase 3)  (+ its .json config)
#
# The ASR model (Moonshine) is fetched automatically by useful-moonshine-onnx on first
# use, so it is not downloaded here. The VLM is a separate service (mock, or an
# OpenAI-compatible endpoint such as vLLM) and needs no local weights.
#
# Re-running is cheap: files already present are left untouched.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${VA_MODELS_DIR:-$ROOT/models}"
mkdir -p "$MODELS"

SILERO_URL="https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
PIPER_BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium"

fetch() {  # fetch <url> <dest>
  local url="$1" dest="$2"
  if [ -s "$dest" ]; then
    echo "  ok   $(basename "$dest") (already present)"
    return
  fi
  echo "  get  $(basename "$dest")"
  curl -fsSL --retry 3 -o "$dest" "$url"
}

echo "Fetching model weights into $MODELS"
fetch "$SILERO_URL"                              "$MODELS/silero_vad.onnx"
fetch "$PIPER_BASE/en_US-lessac-medium.onnx"     "$MODELS/en_US-lessac-medium.onnx"
fetch "$PIPER_BASE/en_US-lessac-medium.onnx.json" "$MODELS/en_US-lessac-medium.onnx.json"
echo "Done."
