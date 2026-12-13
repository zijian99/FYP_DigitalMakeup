"""Soft mask extraction, Guided Filter native-res refinement, and region helpers."""

from __future__ import annotations

from typing import Iterable, Tuple

import cv2
import numpy as np


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 1e-3) -> np.ndarray:
    """He et al. 快速导向滤波：用原图边缘贴合低分辨率软蒙版，避免发丝与唇边锯齿。"""
    if guide.ndim == 3:
        guide_f = cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    else:
        guide_f = guide.astype(np.float32)
        if guide_f.max() > 1.0:
            guide_f = guide_f / 255.0

    src_f = src.astype(np.float32)
    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_i = cv2.boxFilter(guide_f, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src_f, cv2.CV_32F, ksize)
    mean_ip = cv2.boxFilter(guide_f * src_f, cv2.CV_32F, ksize)
    cov_ip = mean_ip - mean_i * mean_p

    mean_ii = cv2.boxFilter(guide_f * guide_f, cv2.CV_32F, ksize)
    var_i = mean_ii - mean_i * mean_i

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return np.clip(mean_a * guide_f + mean_b, 0.0, 1.0)


def extract_soft_mask(
    probs: np.ndarray,
    class_ids: Iterable[int],
    target_shape: Tuple[int, int],
    guide_bgr: np.ndarray | None = None,
    guided_radius: int = 0,
    guided_eps: float = 1e-3,
    feather_sigma: float = 0.0,
) -> np.ndarray:
    """从 19 类 softmax 概率汇总指定部位的软蒙版，并上采样回原图分辨率。"""
    h, w = target_shape
    mask = np.zeros(probs.shape[1:], dtype=np.float32)
    for cid in class_ids:
        mask += probs[cid]
    mask = np.clip(mask, 0.0, 1.0)

    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

    if guide_bgr is not None and guided_radius > 0:
        # 半径按分辨率自适应缩放，保证高低分辨率下边缘羽化宽度一致
        scale = max(h, w) / 512.0
        r = max(2, int(round(guided_radius * scale)))
        mask = guided_filter(guide_bgr, mask, radius=r, eps=guided_eps)

    if feather_sigma > 0.0:
        scale = max(h, w) / 512.0
        sigma = max(0.5, feather_sigma * scale)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)

    return np.clip(mask, 0.0, 1.0)


def feather_mask(mask: np.ndarray, sigma: float, target_ref_size: int | None = None) -> np.ndarray:
    if sigma <= 0:
        return np.clip(mask, 0.0, 1.0)
    h, w = mask.shape[:2]
    scale = (max(h, w) / float(target_ref_size)) if target_ref_size else 1.0
    s = max(0.5, sigma * scale)
    return np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigmaX=s, sigmaY=s), 0.0, 1.0)


def erode_mask(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.erode(mask.astype(np.float32), k)


def dilate_mask(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.float32), k)
