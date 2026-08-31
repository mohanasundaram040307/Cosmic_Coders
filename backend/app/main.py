"""Image-registration API using classical SIFT and pretrained LoFTR matching."""
from __future__ import annotations

import asyncio
import base64
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

import cv2
import kornia as K
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_EDGE = 1600
LOFTR_EDGE = 840  # keeps CPU inference practical; each dimension is rounded to a multiple of 8


@dataclass
class MatcherState:
    device: torch.device
    loftr: K.feature.LoFTR | None = None
    error: str | None = None


state = MatcherState(device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def load_loftr() -> None:
    """Load only a locally baked checkpoint; no runtime network fallback is allowed."""
    checkpoint_path = os.getenv("LOFTR_CHECKPOINT", "/opt/models/loftr_outdoor.ckpt")
    if not os.path.isfile(checkpoint_path):
        raise RuntimeError(f"LoFTR checkpoint missing at {checkpoint_path}")
    model = K.feature.LoFTR(pretrained=None)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    weights = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(weights, strict=True)
    model.eval().to(state.device)
    state.loftr = model


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        load_loftr()
        # First inference warms PyTorch kernels before traffic arrives.
        with torch.inference_mode():
            state.loftr({"image0": torch.zeros(1, 1, 32, 32, device=state.device),
                         "image1": torch.zeros(1, 1, 32, 32, device=state.device)})
    except Exception as exc:  # readiness will remain false; do not silently serve bad results
        state.error = f"{type(exc).__name__}: {exc}"
    yield


app = FastAPI(title="Lunar Registration API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def decode_image(upload: UploadFile) -> np.ndarray:
    if upload.content_type and not upload.content_type.startswith("image/"):
        raise HTTPException(415, f"{upload.filename or 'upload'} is not an image")
    raw = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds 12 MB limit")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(422, "Could not decode image")
    height, width = image.shape[:2]
    if max(height, width) > MAX_IMAGE_EDGE:
        scale = MAX_IMAGE_EDGE / max(height, width)
        image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return image


def robust_homography(points0: np.ndarray, points1: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    if len(points0) < 4:
        return None, np.zeros(len(points0), dtype=bool)
    homography, mask = cv2.findHomography(points0, points1, cv2.USAC_MAGSAC, 4.0)
    return homography, mask.ravel().astype(bool) if mask is not None else np.zeros(len(points0), dtype=bool)


def sift_matches(image0: np.ndarray, image1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.015)
    keypoints0, desc0 = sift.detectAndCompute(image0, None)
    keypoints1, desc1 = sift.detectAndCompute(image1, None)
    if desc0 is None or desc1 is None:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc0, desc1, k=2)
    accepted = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance]
    return (
        np.float32([keypoints0[m.queryIdx].pt for m in accepted]),
        np.float32([keypoints1[m.trainIdx].pt for m in accepted]),
        np.float32([1.0 - min(m.distance / 512.0, 1.0) for m in accepted]),
    )


def loftr_matches(image0: np.ndarray, image1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if state.loftr is None:
        raise HTTPException(503, f"LoFTR is unavailable: {state.error or 'not initialized'}")

    def prepare(image: np.ndarray) -> tuple[torch.Tensor, tuple[float, float]]:
        h, w = image.shape[:2]
        factor = min(1.0, LOFTR_EDGE / max(h, w))
        target_w, target_h = max(8, int(w * factor) // 8 * 8), max(8, int(h * factor) // 8 * 8)
        gray = cv2.cvtColor(cv2.resize(image, (target_w, target_h)), cv2.COLOR_BGR2GRAY)
        tensor = torch.from_numpy(gray).float().div(255).unsqueeze(0).unsqueeze(0).to(state.device)
        return tensor, (w / target_w, h / target_h)

    tensor0, scale0 = prepare(image0)
    tensor1, scale1 = prepare(image1)
    with torch.inference_mode():
        result = state.loftr({"image0": tensor0, "image1": tensor1})
    points0 = result["keypoints0"].detach().cpu().numpy() * np.array(scale0, dtype=np.float32)
    points1 = result["keypoints1"].detach().cpu().numpy() * np.array(scale1, dtype=np.float32)
    scores = result["confidence"].detach().cpu().numpy()
    return points0, points1, scores


def visualise(image0: np.ndarray, image1: np.ndarray, pts0: np.ndarray, pts1: np.ndarray, inliers: np.ndarray) -> str:
    # Make side-by-side drawing valid when uploads have different aspect ratios.
    if image0.shape[0] != image1.shape[0]:
        original_height, original_width = image1.shape[:2]
        image1 = cv2.resize(image1, (round(original_width * image0.shape[0] / original_height), image0.shape[0]))
        pts1 = pts1 * np.array([image1.shape[1] / original_width, image1.shape[0] / original_height], dtype=np.float32)
    combined = cv2.hconcat([image0, image1])
    offset = image0.shape[1]
    for p0, p1, good in zip(pts0[:150], pts1[:150], inliers[:150]):
        colour = (56, 210, 117) if good else (70, 90, 220)
        a, b = tuple(np.int32(p0)), tuple(np.int32(p1 + [offset, 0]))
        cv2.circle(combined, a, 3, colour, -1)
        cv2.circle(combined, b, 3, colour, -1)
        cv2.line(combined, a, b, colour, 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", combined, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(encoded).decode("ascii") if ok else ""


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> dict[str, str]:
    if state.loftr is None:
        raise HTTPException(503, {"status": "not_ready", "detail": state.error})
    return {"status": "ready", "device": str(state.device)}


@app.get("/api/datasets")
def datasets() -> dict:
    """Authoritative source links for the user-supplied lunar image pairs."""
    return {"sources": [
        {"mission": "Chandrayaan-2", "instruments": "OHRC · TMC-2 · IIRS", "url": "https://chmapbrowse.issdc.gov.in/", "access": "Registration required for image download"},
        {"mission": "LRO", "instruments": "NAC", "url": "https://quickmap.lroc.asu.edu/", "access": "Public map and image search"},
        {"mission": "SELENE (Kaguya)", "instruments": "TC · MI · HDTV", "url": "https://darts.isas.jaxa.jp/app/pdap/selene/", "access": "Public JAXA data archive"},
    ]}


def make_result(method: str, left: np.ndarray, right: np.ndarray, points0: np.ndarray, points1: np.ndarray,
                confidence: np.ndarray, include_visualization: bool) -> dict:
    homography, inliers = robust_homography(points0, points1)
    result = {
        "method": method,
        "total_matches": int(len(points0)),
        "inlier_matches": int(inliers.sum()),
        "inlier_ratio": round(float(inliers.mean()) if len(inliers) else 0.0, 4),
        "homography": homography.round(6).tolist() if homography is not None else None,
        "matches": [
            {"source": [round(float(a), 2), round(float(b), 2)], "target": [round(float(c), 2), round(float(d), 2)],
             "confidence": round(float(score), 4), "inlier": bool(good)}
            for (a, b), (c, d), score, good in zip(points0[:500], points1[:500], confidence[:500], inliers[:500])
        ],
    }
    if include_visualization:
        result["visualization_jpeg_base64"] = visualise(left, right, points0, points1, inliers)
    return result


@app.post("/api/match")
async def match(
    image0: UploadFile = File(...),
    image1: UploadFile = File(...),
    method: Literal["sift", "loftr", "all"] = Query("loftr"),
    include_visualization: bool = Query(True),
) -> dict:
    left, right = await asyncio.gather(decode_image(image0), decode_image(image1))
    matchers = [("sift", sift_matches), ("loftr", loftr_matches)] if method == "all" else [
        (method, sift_matches if method == "sift" else loftr_matches)
    ]
    results = []
    for name, matcher in matchers:
        points0, points1, confidence = await asyncio.to_thread(matcher, left, right)
        results.append(make_result(name, left, right, points0, points1, confidence, include_visualization))
    return {"method": "all", "results": results} if method == "all" else results[0]


# The demo UI and API intentionally share an origin in production, so there is
# no browser CORS or mixed-content failure during a hackathon presentation.
frontend_dir = os.getenv("FRONTEND_DIR", "/app/frontend")
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
