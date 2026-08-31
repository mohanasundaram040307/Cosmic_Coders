# Cosmic Coders — Lunar Frame Registration

One deployable FastAPI application: the browser UI is served at `/`, while real image matching is available at `POST /api/match`.

* **SIFT** uses OpenCV's native implementation plus MAGSAC homography estimation.
* **LoFTR** loads Kornia's pretrained outdoor checkpoint from the Docker image and warms it before readiness succeeds.
* `/readyz` is the deployment health check; it stays unavailable until the model is genuinely ready.

## Mission data workflow

Mission imagery is user-supplied rather than copied into this repository. The web UI links directly to the official Chandrayaan Data Explorer for OHRC, TMC, and IIRS (the portal requires an account for download), LROC QuickMap for NAC imagery, and the JAXA DARTS SELENE/Kaguya archive. Export the two selected scenes as compatible 8-bit PNG/JPG files, upload them as reference and target frames, and record the optional ground-sample distance for the run.

`Run all (bake-off)` evaluates the real SIFT and LoFTR backend matchers on the same uploaded image pair and ranks them by MAGSAC geometric-inlier score. RIFT in the UI is explicitly a local browser demonstrator, not a claim of a server-side scientific implementation.

## Railway

Deploy this repository with Railway's Dockerfile builder. Keep at least one instance running and allocate a minimum of 2 vCPU / 4 GB RAM. The Docker build downloads the LoFTR checkpoint once; no request downloads weights.
