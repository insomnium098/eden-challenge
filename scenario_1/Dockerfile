FROM python:3.12-slim

# ffmpeg/libsndfile cover audio decoding paths used by faster-whisper (PyAV).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Model weights (Whisper via HF, VAD via onnxruntime) cache here; mount a volume
# at this path so the ~3 GB large-v3 download survives container restarts.
ENV HF_HOME=/app/.cache/huggingface \
    XDG_CACHE_HOME=/app/.cache \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default to the full pipeline; compose services override `command` per stage.
ENTRYPOINT ["python"]
CMD ["scripts/run_all.py"]
