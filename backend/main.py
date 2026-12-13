"""FastAPI server exposing the Portrait & Digital Makeup image processing engine."""

from __future__ import annotations

import gc
import io
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.engine.pipeline import FaceAnalysis, LOOK_PRESETS, PortraitEngine
from backend.schemas import ReferenceUploadResponse, RenderParams, SessionCreateResponse
from backend.session_store import FULL_MAX_SIDE, PREVIEW_MAX_SIDE, ReferenceBundle, SessionStore, resize_max_side

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "model_pth"
SAMPLE_DIR = REPO_ROOT / "image_folder" / "anime_pic" / "3d_anime"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
DEFAULT_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def _load_allowed_origins() -> List[str]:
    raw = os.environ.get("ALLOWED_ORIGINS", "").strip()
    extra = [o.strip().rstrip("/") for o in raw.split(",") if o.strip() and o.strip() != "*"]
    return list(dict.fromkeys([*DEFAULT_ORIGINS, *extra]))


ALLOWED_ORIGINS = _load_allowed_origins()
ALLOWED_ORIGIN_REGEX = os.environ.get("ALLOWED_ORIGIN_REGEX", "").strip() or None

# 仅允许白名单内的 3D 动漫示例图供前端一键试玩（均已验证支持 BiSeNet + 478 关键点）
CURATED_SAMPLES = [
    {"id": "sora_smile.jpg", "label": "Sora · Natural Smile", "role": "portrait"},
    {"id": "aerith.jpg", "label": "Aerith · Golden Bokeh", "role": "portrait"},
    {"id": "xiaowu.jpg", "label": "Xiao Wu · Cool Fantasy", "role": "portrait"},
    {"id": "yuna_glam.jpg", "label": "Yuna · Crimson Glam Ref", "role": "reference"},
]

engine: PortraitEngine | None = None
store = SessionStore()
# 限制并发重计算数（Render 免费版 0.1 vCPU / 512MB 下串行化可防止多滑杆并发撑爆内存）
_COMPUTE_SEM = threading.Semaphore(max(1, int(os.environ.get("MAX_CONCURRENT_RENDERS", "1"))))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine
    engine = PortraitEngine(MODEL_DIR)
    yield


app = FastAPI(title="Lumina Portrait & Makeup Studio API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
    expose_headers=["X-Render-Time-Ms"],
)


def _require_engine() -> PortraitEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Processing engine is not initialized")
    return engine


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Image must be non-empty and under 15 MB")
    try:
        with Image.open(io.BytesIO(raw)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            rgb = np.array(pil_img, dtype=np.uint8)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Unsupported or corrupted image file")

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 32 or rgb.shape[1] < 32:
        raise HTTPException(status_code=400, detail="Image dimensions are too small")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _encode_image(bgr: np.ndarray, fmt: str = "jpeg", quality: int = 92) -> Tuple[bytes, str]:
    if fmt == "png":
        ok, buf = cv2.imencode(".png", bgr)
        mime = "image/png"
    else:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        mime = "image/jpeg"
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode output image")
    return buf.tobytes(), mime


def _build_mask_overlay(bgr: np.ndarray, analysis: FaceAnalysis) -> np.ndarray:
    """生成可视化分割叠层，方便用户核对 AI 识别到的五官与发丝区域。"""
    overlay = bgr.astype(np.float32).copy()
    palette = [
        ("hair", (220, 110, 235), 0.42),
        ("skin", (105, 195, 255), 0.24),
        ("lips", (85, 70, 245), 0.55),
        ("brows", (80, 210, 175), 0.50),
        ("eyeshadow", (245, 175, 95), 0.48),
        ("blush", (150, 115, 255), 0.40),
        ("iris", (125, 235, 120), 0.60),
        ("teeth", (255, 245, 130), 0.55),
    ]
    for key, color_bgr, weight in palette:
        if key not in analysis.masks_u8:
            continue
        m = analysis.get_mask(key)
        if float(m.max()) < 0.05:
            continue
        alpha = (m * weight)[..., None]
        tint = np.array(color_bgr, dtype=np.float32)[None, None, :]
        overlay = overlay * (1.0 - alpha) + tint * alpha
    return np.clip(np.round(overlay), 0, 255).astype(np.uint8)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    eng = _require_engine()
    return {"status": "ok", "device": str(eng.parser.device), "runtime": eng.parser.runtime}


@app.get("/api/presets")
def list_presets() -> Dict[str, Any]:
    available_samples: List[Dict[str, str]] = []
    for item in CURATED_SAMPLES:
        if (SAMPLE_DIR / item["id"]).exists():
            available_samples.append(item)
    return {"presets": LOOK_PRESETS, "samples": available_samples}


@app.get("/api/samples/{sample_id}/thumb")
def sample_thumbnail(sample_id: str) -> Response:
    allowed_ids = {s["id"] for s in CURATED_SAMPLES}
    if sample_id not in allowed_ids:
        raise HTTPException(status_code=404, detail="Sample not found")
    path = SAMPLE_DIR / sample_id
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample file missing")
    bgr = _decode_image_bytes(path.read_bytes())
    thumb = resize_max_side(bgr, 480)
    data, mime = _encode_image(thumb, fmt="jpeg", quality=90)
    return Response(content=data, media_type=mime, headers={"Cache-Control": "public, max-age=3600"})


def _create_session_from_bgr(bgr: np.ndarray) -> SessionCreateResponse:
    eng = _require_engine()
    full_bgr = resize_max_side(bgr, FULL_MAX_SIDE)
    preview_bgr = resize_max_side(full_bgr, PREVIEW_MAX_SIDE)

    t0 = time.perf_counter()
    with _COMPUTE_SEM:
        preview_analysis = eng.analyze(preview_bgr)
    analyze_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    session = store.create(full_bgr=full_bgr, preview_bgr=preview_bgr, preview_analysis=preview_analysis)
    fh, fw = full_bgr.shape[:2]
    ph, pw = preview_bgr.shape[:2]
    return SessionCreateResponse(
        session_id=session.session_id,
        width=fw,
        height=fh,
        preview_width=pw,
        preview_height=ph,
        detected_parts=preview_analysis.detected_parts,
        has_landmarks=preview_analysis.landmarks is not None,
        analyze_ms=analyze_ms,
    )


@app.post("/api/sessions", response_model=SessionCreateResponse)
async def create_session(file: UploadFile = File(...)) -> SessionCreateResponse:
    # 限流读取上限 + 1 字节，避免恶意大文件撑爆内存
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    bgr = _decode_image_bytes(raw)
    return _create_session_from_bgr(bgr)


@app.post("/api/sessions/sample", response_model=SessionCreateResponse)
def create_sample_session(name: str = Query(...)) -> SessionCreateResponse:
    allowed_ids = {s["id"] for s in CURATED_SAMPLES}
    if name not in allowed_ids:
        raise HTTPException(status_code=404, detail="Sample not found")
    path = SAMPLE_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample file missing")
    bgr = _decode_image_bytes(path.read_bytes())
    return _create_session_from_bgr(bgr)


@app.get("/api/sessions/{session_id}/original")
def get_original(session_id: str) -> Response:
    session = store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    data, mime = _encode_image(session.preview_bgr, fmt="jpeg", quality=92)
    return Response(content=data, media_type=mime, headers={"Cache-Control": "no-store"})


@app.get("/api/sessions/{session_id}/masks")
def get_mask_overlay(session_id: str) -> Response:
    session = store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    vis = _build_mask_overlay(session.preview_bgr, session.preview_analysis)
    data, mime = _encode_image(vis, fmt="jpeg", quality=90)
    return Response(content=data, media_type=mime, headers={"Cache-Control": "no-store"})


def _attach_reference_bgr(session_id: str, bgr: np.ndarray) -> ReferenceUploadResponse:
    eng = _require_engine()
    session = store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired")

    ref_full = resize_max_side(bgr, FULL_MAX_SIDE)
    ref_preview = resize_max_side(ref_full, PREVIEW_MAX_SIDE)
    t0 = time.perf_counter()
    with _COMPUTE_SEM:
        ref_analysis = eng.analyze(ref_preview)
    analyze_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    bundle = ReferenceBundle(
        full_bgr=ref_full,
        preview_bgr=ref_preview,
        preview_analysis=ref_analysis,
    )
    with session.lock:
        session.reference = bundle
    return ReferenceUploadResponse(
        has_reference=True,
        detected_parts=ref_analysis.detected_parts,
        analyze_ms=analyze_ms,
    )


@app.post("/api/sessions/{session_id}/reference", response_model=ReferenceUploadResponse)
async def upload_reference(session_id: str, file: UploadFile = File(...)) -> ReferenceUploadResponse:
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    bgr = _decode_image_bytes(raw)
    return _attach_reference_bgr(session_id, bgr)


@app.post("/api/sessions/{session_id}/reference/sample", response_model=ReferenceUploadResponse)
def set_sample_reference(session_id: str, name: str = Query(...)) -> ReferenceUploadResponse:
    allowed_ids = {s["id"] for s in CURATED_SAMPLES}
    if name not in allowed_ids:
        raise HTTPException(status_code=404, detail="Sample not found")
    path = SAMPLE_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample file missing")
    bgr = _decode_image_bytes(path.read_bytes())
    return _attach_reference_bgr(session_id, bgr)


@app.delete("/api/sessions/{session_id}/reference")
def remove_reference(session_id: str) -> Dict[str, bool]:
    session = store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    with session.lock:
        session.reference = None
    return {"has_reference": False}


@app.post("/api/sessions/{session_id}/render")
def render_preview(session_id: str, params: RenderParams) -> Response:
    eng = _require_engine()
    session = store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired")

    # 原子快照参考图引用，避免并发删除参考图导致半截状态
    ref = session.reference
    t0 = time.perf_counter()
    with _COMPUTE_SEM:
        rendered = eng.render(
            bgr=session.preview_bgr,
            analysis=session.preview_analysis,
            params=params.model_dump(),
            ref_bgr=ref.preview_bgr if ref is not None else None,
            ref_analysis=ref.preview_analysis if ref is not None else None,
        )
    render_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    data, mime = _encode_image(rendered, fmt="jpeg", quality=90)
    return Response(
        content=data,
        media_type=mime,
        headers={
            "Cache-Control": "no-store",
            "X-Render-Time-Ms": str(render_ms),
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.post("/api/sessions/{session_id}/export")
def export_full_res(session_id: str, params: RenderParams) -> Response:
    eng = _require_engine()
    session = store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired")

    # 低内存容器启用 FAST_EXPORT 时直接复用已精修的 768px 软蒙版上采样，避免重复推理冲破 512MB
    fast_export = os.environ.get("LOW_MEMORY_EXPORT", "0") == "1"
    t0 = time.perf_counter()
    with _COMPUTE_SEM:
        if session.full_bgr.shape[:2] == session.preview_bgr.shape[:2]:
            full_analysis = session.preview_analysis
        elif fast_export:
            full_analysis = session.preview_analysis.scaled_to(session.full_bgr.shape[:2])
        else:
            full_analysis = eng.analyze(session.full_bgr)

        ref = session.reference
        ref_full_bgr = ref.full_bgr if ref is not None else None
        if ref is None:
            ref_full_analysis = None
        elif ref.full_bgr.shape[:2] == ref.preview_bgr.shape[:2]:
            ref_full_analysis = ref.preview_analysis
        elif fast_export:
            ref_full_analysis = ref.preview_analysis.scaled_to(ref.full_bgr.shape[:2])
        else:
            ref_full_analysis = eng.analyze(ref.full_bgr)

        rendered = eng.render(
            bgr=session.full_bgr,
            analysis=full_analysis,
            params=params.model_dump(),
            ref_bgr=ref_full_bgr,
            ref_analysis=ref_full_analysis,
        )
    render_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    fmt = params.export_format
    ext = "png" if fmt == "png" else "jpg"
    data, mime = _encode_image(rendered, fmt=fmt, quality=95)
    del rendered, full_analysis, ref_full_analysis
    gc.collect()
    return Response(
        content=data,
        media_type=mime,
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": f'attachment; filename="portrait-studio.{ext}"',
            "X-Render-Time-Ms": str(render_ms),
            "X-Content-Type-Options": "nosniff",
        },
    )
