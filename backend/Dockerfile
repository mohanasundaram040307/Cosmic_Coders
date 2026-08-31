# The model is baked into this image.  Deploy this image to an always-on container
# provider (Railway, Fly Machines with min_machines_running=1, ECS, etc.), not a
# scale-to-zero/free Render service.
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/opt/models \
    TORCH_HOME=/opt/torch

WORKDIR /app

# libGL is required by OpenCV even when using the headless package on some hosts.
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY scripts/download_weights.py ./scripts/download_weights.py
RUN python scripts/download_weights.py --destination "$MODEL_DIR/loftr_outdoor.ckpt"

COPY app ./app

# A request may take longer than the web server's default keep-alive on CPU.
EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--timeout-keep-alive", "120"]
