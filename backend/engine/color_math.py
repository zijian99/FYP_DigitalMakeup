"""Color space math, blend modes, and masked Lab / MKL optimal transport transfer."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex color: {hex_color}")
    r = int(cleaned[0:2], 16)
    g = int(cleaned[2:4], 16)
    b = int(cleaned[4:6], 16)
    return (b, g, r)


def hex_to_lab(hex_color: str) -> np.ndarray:
    """将 #RRGGBB 转成 float32 CIE Lab (L∈[0,100], a/b∈[-127,127])。"""
    b, g, r = hex_to_bgr(hex_color)
    patch = np.array([[[b / 255.0, g / 255.0, r / 255.0]]], dtype=np.float32)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2Lab)
    return lab[0, 0]


def bgr_to_lab_f32(bgr: np.ndarray) -> np.ndarray:
    bgr_f = bgr.astype(np.float32) / 255.0 if bgr.dtype == np.uint8 else np.clip(bgr, 0.0, 1.0).astype(np.float32)
    return cv2.cvtColor(bgr_f, cv2.COLOR_BGR2Lab)


def lab_f32_to_bgr_u8(lab: np.ndarray) -> np.ndarray:
    clipped = lab.copy()
    clipped[..., 0] = np.clip(clipped[..., 0], 0.0, 100.0)
    clipped[..., 1] = np.clip(clipped[..., 1], -127.0, 127.0)
    clipped[..., 2] = np.clip(clipped[..., 2], -127.0, 127.0)
    bgr_f = cv2.cvtColor(clipped.astype(np.float32), cv2.COLOR_Lab2BGR)
    return np.clip(np.round(bgr_f * 255.0), 0, 255).astype(np.uint8)


def alpha_blend_u8(base: np.ndarray, edited: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    if a.ndim == 2:
        a = a[..., None]
    out = base.astype(np.float32) * (1.0 - a) + edited.astype(np.float32) * a
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def blend_soft_light(base_f: np.ndarray, top_f: np.ndarray) -> np.ndarray:
    """Pegtop Soft Light 混合（输入输出均为 [0, 1] float32）。"""
    return np.clip((1.0 - 2.0 * top_f) * (base_f ** 2) + 2.0 * top_f * base_f, 0.0, 1.0)


def blend_multiply(base_f: np.ndarray, top_f: np.ndarray) -> np.ndarray:
    return np.clip(base_f * top_f, 0.0, 1.0)


def _weighted_mean_cov(pixels: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-6:
        return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)
    w = weights / w_sum
    mean = np.sum(pixels * w[:, None], axis=0)
    diff = pixels - mean[None, :]
    cov = (diff * w[:, None]).T @ diff
    cov += np.eye(3, dtype=np.float64) * 1e-3
    return mean, cov


def _sym_matrix_sqrt(mat: np.ndarray, inv: bool = False) -> np.ndarray:
    vals, vecs = np.linalg.eigh(mat)
    vals = np.maximum(vals, 1e-6)
    powered = vals ** (-0.5 if inv else 0.5)
    return (vecs * powered[None, :]) @ vecs.T


def masked_color_transfer_lab(
    dest_bgr: np.ndarray,
    dest_mask: np.ndarray,
    ref_bgr: np.ndarray,
    ref_mask: np.ndarray,
    method: str = "mkl",
    intensity: float = 0.85,
    luminance_weight: float = 0.45,
) -> np.ndarray:
    """仅对蒙版有效像素做 CIE Lab 统计与迁移，彻底消除旧版白底污染与 RGB 偏色。"""
    if intensity <= 1e-4:
        return dest_bgr

    dest_lab = bgr_to_lab_f32(dest_bgr)
    ref_lab = bgr_to_lab_f32(ref_bgr)

    d_valid = dest_mask > 0.25
    r_valid = ref_mask > 0.25
    if int(np.count_nonzero(d_valid)) < 20 or int(np.count_nonzero(r_valid)) < 20:
        return dest_bgr

    d_pix = dest_lab[d_valid].astype(np.float64)
    d_w = dest_mask[d_valid].astype(np.float64)
    r_pix = ref_lab[r_valid].astype(np.float64)
    r_w = ref_mask[r_valid].astype(np.float64)

    mean_d, cov_d = _weighted_mean_cov(d_pix, d_w)
    mean_r, cov_r = _weighted_mean_cov(r_pix, r_w)

    # 仅处理有效蒙版包围盒以节省整图矩阵运算
    active = dest_mask > 0.01
    ys, xs = np.where(active)
    if ys.size == 0:
        return dest_bgr
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1

    roi_lab = dest_lab[y1:y2, x1:x2].astype(np.float64)
    flat = roi_lab.reshape(-1, 3)

    if method == "mkl":
        # Monge-Kantorovich Linear 最优传输：保留三通道协方差关系，并限制极端拉伸避免高光过饱和
        cov_d_sqrt = _sym_matrix_sqrt(cov_d, inv=False)
        cov_d_inv_sqrt = _sym_matrix_sqrt(cov_d, inv=True)
        mid = cov_d_sqrt @ cov_r @ cov_d_sqrt
        mid_sqrt = _sym_matrix_sqrt(mid, inv=False)
        transform = cov_d_inv_sqrt @ mid_sqrt @ cov_d_inv_sqrt
        # 对奇异值限幅，防止参考图方差极大（如强反光红唇）时把目标高光拉成荧光色
        u, s, vt = np.linalg.svd(transform)
        s = np.clip(s, 0.35, 1.65)
        transform = (u * s[None, :]) @ vt
        transferred_flat = (flat - mean_d[None, :]) @ transform + mean_r[None, :]
    else:
        # 改进版掩码 Lab Reinhard
        std_d = np.sqrt(np.maximum(np.diag(cov_d), 1e-4))
        std_r = np.sqrt(np.maximum(np.diag(cov_r), 1e-4))
        scale = np.clip(std_r / std_d, 0.35, 1.75)
        transferred_flat = (flat - mean_d[None, :]) * scale[None, :] + mean_r[None, :]

    # 将迁移后的 a/b 色度钳制在参考区域 2%~98% 分位内，杜绝异常偏色溢出
    p_lo = np.percentile(r_pix, 2, axis=0)
    p_hi = np.percentile(r_pix, 98, axis=0)
    transferred_flat[:, 1] = np.clip(transferred_flat[:, 1], p_lo[1] - 4.0, p_hi[1] + 4.0)
    transferred_flat[:, 2] = np.clip(transferred_flat[:, 2], p_lo[2] - 4.0, p_hi[2] + 4.0)

    transferred_roi = transferred_flat.reshape(roi_lab.shape).astype(np.float32)

    # 控制亮度迁移比例，保留原图立体光影，避免五官发灰或过曝
    orig_roi_f32 = dest_lab[y1:y2, x1:x2]
    transferred_roi[..., 0] = (
        orig_roi_f32[..., 0] * (1.0 - luminance_weight)
        + transferred_roi[..., 0] * luminance_weight
    )

    out_lab = dest_lab.copy()
    roi_alpha = np.clip(dest_mask[y1:y2, x1:x2] * intensity, 0.0, 1.0)[..., None]
    out_lab[y1:y2, x1:x2] = orig_roi_f32 * (1.0 - roi_alpha) + transferred_roi * roi_alpha
    return lab_f32_to_bgr_u8(out_lab)
