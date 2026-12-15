# Real-Time Multimodal Voice Agent — CPU demo image.
#
#   docker build -t voice-agent .
#   docker run --rm -p 8000:8000 -v "$PWD/models:/app/models" voice-agent
#   # then open http://localhost:8000
#
# The VAD + TTS weights are fetched on first run (into /app/models; mount a volume
# there to cache them). The VLM defaults to the deterministic mock, so the image needs
# no GPU; point it at a real model with VA_LLM_BACKEND=openai + VA_LLM_BASE_URL.
FROM python:3.11-slim

# onnxruntime needs libgomp; curl fetches the weights at startup.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so the layer caches across code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code (see .dockerignore for what is left out).
COPY server/ server/
COPY client/ client/
COPY scripts/ scripts/
RUN chmod +x scripts/*.sh

EXPOSE 8000
# Keep local weights out of the image; mount or let the entrypoint fetch them.
VOLUME ["/app/models"]
ENTRYPOINT ["bash", "scripts/docker-entrypoint.sh"]
