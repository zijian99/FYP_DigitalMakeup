"""MediaPipe Tasks FaceLandmarker wrapper and geometric region mask builders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# MediaPipe 478 关键点索引（左右以画面观察视角命名，避免歧义）
LEFT_EYE_POLY = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE_POLY = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]

LEFT_UPPER_LID = [33, 246, 161, 160, 159, 158, 157, 173, 133]
RIGHT_UPPER_LID = [263, 466, 388, 387, 386, 385, 384, 398, 362]

LEFT_LOWER_LID = [33, 7, 163, 144, 145, 153, 154, 155, 133]
RIGHT_LOWER_LID = [263, 249, 390, 373, 374, 380, 381, 382, 362]

LEFT_UNDER_EYE_OUTER = [111, 117, 118, 119, 120, 121, 128]
RIGHT_UNDER_EYE_OUTER = [340, 346, 347, 348, 349, 350, 357]

LEFT_BROW_LOWER = [46, 53, 52, 65, 55]
RIGHT_BROW_LOWER = [276, 283, 282, 295, 285]

LEFT_CHEEK_ANCHORS = [50, 101, 118, 117, 123, 187, 205]
RIGHT_CHEEK_ANCHORS = [280, 330, 347, 346, 352, 411, 425]

LEFT_IRIS_IDS = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDS = [473, 474, 475, 476, 477]

INNER_MOUTH_POLY = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
]


@dataclass
class FaceLandmarksResult:
    points: np.ndarray  # shape (478, 2) float32 像素坐标
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    face_width: float


class LandmarkDetector:
    """基于 MediaPipe Tasks FaceLandmarker 的 478 点人脸与虹膜关键点检测器。"""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"FaceLandmarker model not found at {self.model_path}")

        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._lock = threading.Lock()

    def detect(self, bgr_img: np.ndarray) -> Optional[FaceLandmarksResult]:
        h, w = bgr_img.shape[:2]
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # MediaPipe Tasks 推理实例非线程安全，并发请求下需加锁串行调用
        with self._lock:
            result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None

        lm = result.face_landmarks[0]
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
        x1 = max(0, int(np.floor(pts[:, 0].min())))
        y1 = max(0, int(np.floor(pts[:, 1].min())))
        x2 = min(w, int(np.ceil(pts[:, 0].max())))
        y2 = min(h, int(np.ceil(pts[:, 1].max())))
        return FaceLandmarksResult(points=pts, bbox=(x1, y1, x2, y2), face_width=float(max(1, x2 - x1)))


def _poly_pts(pts: np.ndarray, indices: list[int]) -> np.ndarray:
    return np.round(pts[indices]).astype(np.int32)


def build_eye_open_mask(shape: Tuple[int, int], lm: FaceLandmarksResult) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(mask, [_poly_pts(lm.points, LEFT_EYE_POLY)], 1.0)
    cv2.fillPoly(mask, [_poly_pts(lm.points, RIGHT_EYE_POLY)], 1.0)
    return mask


def build_iris_mask(shape: Tuple[int, int], lm: FaceLandmarksResult) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (iris_ring_mask, pupil_core_mask)，仅落在睁眼区域内且保留中心黑瞳。"""
    h, w = shape
    if lm.points.shape[0] < 478:
        empty = np.zeros((h, w), dtype=np.float32)
        return empty, empty

    eye_open = build_eye_open_mask(shape, lm)
    iris_mask = np.zeros((h, w), dtype=np.float32)
    pupil_mask = np.zeros((h, w), dtype=np.float32)

    for ids in (LEFT_IRIS_IDS, RIGHT_IRIS_IDS):
        center = lm.points[ids[0]]
        rim = lm.points[ids[1:]]
        radius = float(np.mean(np.linalg.norm(rim - center[None, :], axis=1)))
        if radius < 1.5:
            continue
        cx, cy = int(round(center[0])), int(round(center[1]))
        cv2.circle(iris_mask, (cx, cy), max(2, int(round(radius * 0.96))), 1.0, -1)
        cv2.circle(pupil_mask, (cx, cy), max(1, int(round(radius * 0.38))), 1.0, -1)

    sigma = max(1.0, lm.face_width * 0.004)
    iris_soft = cv2.GaussianBlur(iris_mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    pupil_soft = cv2.GaussianBlur(pupil_mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    eye_soft = cv2.GaussianBlur(eye_open, (0, 0), sigmaX=sigma * 0.7, sigmaY=sigma * 0.7)

    iris_ring = np.clip((iris_soft - pupil_soft) * eye_soft, 0.0, 1.0)
    return iris_ring, np.clip(pupil_soft * eye_soft, 0.0, 1.0)


def build_eyeshadow_mask(shape: Tuple[int, int], lm: FaceLandmarksResult) -> np.ndarray:
    """在上眼睑与眉骨下方之间构造自然渐隐的眼影区域，并严格扣掉眼球。"""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)

    pairs = [
        (LEFT_UPPER_LID, LEFT_BROW_LOWER),
        (RIGHT_UPPER_LID, RIGHT_BROW_LOWER),
    ]
    for upper_ids, brow_ids in pairs:
        lid_pts = lm.points[upper_ids]
        brow_pts = lm.points[brow_ids]
        # 按上眼睑和下眉缘插值生成柔和眼窝上缘（停在眉眼间距的 58% 处，不碰眉毛）
        lid_resamp = np.array(
            [
                np.interp(np.linspace(0, len(lid_pts) - 1, len(brow_pts)), np.arange(len(lid_pts)), lid_pts[:, 0]),
                np.interp(np.linspace(0, len(lid_pts) - 1, len(brow_pts)), np.arange(len(lid_pts)), lid_pts[:, 1]),
            ],
            dtype=np.float32,
        ).T
        crease_pts = lid_resamp * 0.42 + brow_pts * 0.58
        # 眼尾略向外延伸形成自然晕染
        outer_dir = lid_pts[0] - lid_pts[-1]
        crease_pts[0] = crease_pts[0] + outer_dir * 0.14
        poly = np.vstack([lid_pts, crease_pts[::-1]])
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1.0)

    # 晕染羽化后扣除眼球区域
    blur_sigma = max(2.0, lm.face_width * 0.022)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    eye_open = build_eye_open_mask(shape, lm)
    eye_cut = cv2.GaussianBlur(eye_open, (0, 0), sigmaX=max(1.0, blur_sigma * 0.35))
    return np.clip(mask * (1.0 - eye_cut), 0.0, 1.0)


def build_eyeliner_mask(shape: Tuple[int, int], lm: FaceLandmarksResult) -> np.ndarray:
    """沿上睫毛根部绘制贴合眼型的柔和眼线蒙版。"""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    thickness = max(1, int(round(lm.face_width * 0.0085)))

    for upper_ids in (LEFT_UPPER_LID, RIGHT_UPPER_LID):
        pts = lm.points[upper_ids].copy()
        # 眼线贴在睫毛根上方微偏 1px，避免盖住眼球
        pts[:, 1] -= max(1.0, lm.face_width * 0.003)
        # 眼尾轻微上扬收尖
        wing_vec = pts[0] - pts[2]
        wing_tip = pts[0] + np.array([wing_vec[0] * 0.32, wing_vec[1] * 0.15 - lm.face_width * 0.005], dtype=np.float32)
        curve = np.vstack([wing_tip[None, :], pts])
        cv2.polylines(mask, [np.round(curve).astype(np.int32)], isClosed=False, color=1.0, thickness=thickness, lineType=cv2.LINE_AA)

    eye_open = build_eye_open_mask(shape, lm)
    sigma = max(0.8, lm.face_width * 0.004)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(mask * (1.0 - eye_open * 0.9), 0.0, 1.0)


def build_blush_mask(shape: Tuple[int, int], lm: FaceLandmarksResult) -> np.ndarray:
    """基于颧骨关键点生成双颊柔焦腮红椭圆蒙版。"""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    rx = max(6, int(round(lm.face_width * 0.115)))
    ry = max(5, int(round(lm.face_width * 0.082)))

    # 用鼻翼到外眼角的连线确定颧骨倾斜角
    left_center = lm.points[LEFT_CHEEK_ANCHORS].mean(axis=0)
    right_center = lm.points[RIGHT_CHEEK_ANCHORS].mean(axis=0)

    cv2.ellipse(mask, (int(round(left_center[0])), int(round(left_center[1]))), (rx, ry), -16.0, 0, 360, 1.0, -1)
    cv2.ellipse(mask, (int(round(right_center[0])), int(round(right_center[1]))), (rx, ry), 16.0, 0, 360, 1.0, -1)

    sigma = max(4.0, lm.face_width * 0.055)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    max_val = float(mask.max())
    if max_val > 1e-5:
        mask = mask / max_val
    return np.clip(mask, 0.0, 1.0)


def build_undereye_mask(shape: Tuple[int, int], lm: FaceLandmarksResult) -> np.ndarray:
    """构造下眼睑泪沟/黑眼圈区域软蒙版，用于温和提亮。"""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    for lower_ids, outer_ids in (
        (LEFT_LOWER_LID, LEFT_UNDER_EYE_OUTER),
        (RIGHT_LOWER_LID, RIGHT_UNDER_EYE_OUTER),
    ):
        poly = np.vstack([lm.points[lower_ids], lm.points[outer_ids][::-1]])
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1.0)

    sigma = max(2.5, lm.face_width * 0.024)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    eye_open = build_eye_open_mask(shape, lm)
    eye_cut = cv2.GaussianBlur(eye_open, (0, 0), sigmaX=max(1.0, sigma * 0.4))
    return np.clip(mask * (1.0 - eye_cut), 0.0, 1.0)


def build_inner_mouth_mask(shape: Tuple[int, int], lm: FaceLandmarksResult) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(mask, [_poly_pts(lm.points, INNER_MOUTH_POLY)], 1.0)
    sigma = max(1.0, lm.face_width * 0.006)
    return np.clip(cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma), 0.0, 1.0)
