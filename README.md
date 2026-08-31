# Cosmic Coders — Lunar Frame Registration

One deployable FastAPI application: the browser UI is served at `/`, while real image matching is available at `POST /api/match`.

* **SIFT** uses OpenCV's native implementation plus MAGSAC homography estimation.
* **LoFTR** loads Kornia's pretrained outdoor checkpoint from the Docker image and warms it before readiness succeeds.
* `/readyz` is the deployment health check; it stays unavailable until the model is genuinely ready.

## Railway

Deploy this repository with Railway's Dockerfile builder. Keep at least one instance running and allocate a minimum of 2 vCPU / 4 GB RAM. The Docker build downloads the LoFTR checkpoint once; no request downloads weights.
