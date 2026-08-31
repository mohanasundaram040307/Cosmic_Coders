# Lunar Registration backend

FastAPI endpoint for matching two lunar images with either OpenCV SIFT or the pretrained **Kornia LoFTR outdoor** checkpoint. The LoFTR checkpoint is downloaded while the Docker image is built, then loaded and warmed before the service reports ready. It is never downloaded during a user request.

## Run locally

```bash
cd backend
python -m venv .venv
.venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/download_weights.py --destination models/loftr_outdoor.ckpt
$env:LOFTR_CHECKPOINT = "$(Get-Location)\models\loftr_outdoor.ckpt"
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

## API

`POST /api/match?method=loftr&include_visualization=true` uses multipart fields `image0` and `image1`. It returns the number of matches, MAGSAC homography/inlier count, individual correspondences, and an optional base64 JPEG match visualisation.

Example frontend call:

```js
const body = new FormData();
body.append("image0", beforeFile);
body.append("image1", afterFile);
const response = await fetch(`${API_URL}/api/match?method=loftr`, { method: "POST", body });
const result = await response.json();
```

## Deploy without cold-start failures

1. Deploy `backend/` with Docker to Railway, Fly.io (keep one machine running), Google Cloud Run with **minimum instances = 1**, or any always-on VM/container service. Avoid Render's free scale-to-zero tier for this CPU model.
2. Configure its health check as `/readyz`, not `/healthz`: deployment traffic only begins after the baked model has loaded and warmed.
3. Allocate at least 2 vCPU and 4 GB RAM for usable CPU LoFTR latency; use a GPU service for demos under heavy concurrency.
4. Set `CORS_ORIGINS` to the public frontend origin before production. It defaults to `*` only for hackathon development.

Railway automatically honours `railway.toml`. Its root directory must be `backend`.
