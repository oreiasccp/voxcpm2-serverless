FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache \
    VOXCPM_MODEL_ID=openbmb/VoxCPM2 \
    WHISPER_MODEL_ID=large-v3-turbo \
    VOXCPM_OPTIMIZE=0 \
    VOXCPM_LOAD_DENOISER=0

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg libsndfile1 git curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.7 /uv /uvx /bin/

WORKDIR /app
COPY requirements.txt .
RUN uv venv --python 3.12 /app/.venv && \
    uv pip install -p /app/.venv/bin/python --no-cache \
      torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 && \
    uv pip install -p /app/.venv/bin/python --no-cache -r requirements.txt

ENV PATH="/app/.venv/bin:$PATH"

# BAKE_MODELS=1 embute VoxCPM2 (~5 GB) + Whisper large-v3-turbo (~1.6 GB) na imagem p/ cold start rápido.
# Use BAKE_MODELS=0 se preferir guardar pesos num RunPod Network Volume em /runpod-volume/hf_cache.
ARG BAKE_MODELS=1
RUN if [ "$BAKE_MODELS" = "1" ]; then \
      python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/VoxCPM2')" && \
      python -c "from faster_whisper.utils import download_model; download_model('large-v3-turbo')"; \
    fi

COPY ptbr_normalizer.py engine.py handler.py ./

CMD ["python", "-u", "handler.py"]
