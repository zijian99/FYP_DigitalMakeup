"""Natural portrait retouching: frequency-separation smoothing, teeth, under-eye, eye pop, blemish healing."""

from __future__ import annotations

from typing import Sequence, Tuple

import cv2
import numpy as np

from backend.engine.color_math import alpha_blend_u8, bgr_to_lab_f32, lab_f32_to_bgr_u8


def apply_skin_smoothing(
    bgr: np.ndarray,
    skin_mask: np.ndarray,
    intensity: float = 0.45,
    preserve_texture: float = 0.6,
) -> np.ndarray:
    """高低频分离磨皮：低频用双边滤波抚平色斑/油光，高频叠加保留毛孔质感，避免塑料脸。"""
    if intensity <= 1e-4 or float(skin_mask.max()) < 1e-3:
        return bgr

    h, w = bgr.shape[:2]
    scale = max(h, w) / 512.0

    # 在 768px 以下做双边滤波以保证实时滑杆响应，高频细节仍在原图全分辨率提取
    work_max = 768
    if max(h, w) > work_max:
        ratio = work_max / float(max(h, w))
        small = cv2.resize(bgr, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_AREA)
        sigma_color = 28.0 + 38.0 * intensity
        sigma_space = 8.0 + 10.0 * intensity
        low_small = cv2.bilateralFilter(small, d=9, sigmaColor=sigma_color, sigmaSpace=sigma_space)
        low_freq = cv2.resize(low_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        sigma_color = 28.0 + 38.0 * intensity
        sigma_space = max(5.0, (7.0 + 9.0 * intensity) * scale)
        low_freq = cv2.bilateralFilter(bgr, d=9, sigmaColor=sigma_color, sigmaSpace=sigma_space)

    # 提取原图微纹理高频层（仅保留细毛孔，过滤中等斑块）
    tex_sigma = max(1.2, 1.8 * scale)
    blur_tex = cv2.GaussianBlur(bgr.astype(np.float32), (0, 0), sigmaX=tex_sigma, sigmaY=tex_sigma)
    high_freq = bgr.astype(np.float32) - blur_tex

    # 限制高频幅值避免把痘痘边缘当纹理保留下来
    high_freq = np.clip(high_freq, -14.0, 14.0)
    keep_ratio = np.clip(preserve_texture * (1.0 - 0.35 * intensity), 0.15, 0.85)
    recombined = np.clip(low_freq.astype(np.float32) + high_freq * keep_ratio, 0.0, 255.0).astype(np.uint8)

    eff_alpha = np.clip(skin_mask * intensity * 0.88, 0.0, 0.9)
    return alpha_blend_u8(bgr, recombined, eff_alpha)


def apply_teeth_whitening(
    bgr: np.ndarray,
    teeth_mask: np.ndarray,
    intensity: float = 0.5,
) -> np.ndarray:
    """针对牙齿像素降黄提亮，自动排除口腔暗部与粉红牙龈。"""
    if intensity <= 1e-4 or float(teeth_mask.max()) < 1e-3:
        return bgr

    lab = bgr_to_lab_f32(bgr)
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]

    # 仅保留偏亮且非深红牙龈的像素（牙齿典型特征：L > 42, a < 16）
    bright_gate = np.clip((l_ch - 38.0) / 18.0, 0.0, 1.0)
    non_gum_gate = np.clip((18.0 - a_ch) / 10.0, 0.0, 1.0)
    eff = np.clip(teeth_mask * bright_gate * non_gum_gate * intensity, 0.0, 0.92)

    out = lab.copy()
    # 消除 Lab.b 正向偏黄，同时温和提升 L 通道明度
    yellow_excess = np.maximum(b_ch - 1.5, 0.0)
    out[..., 2] = b_ch - yellow_excess * (0.72 * eff)
    out[..., 1] = a_ch * (1.0 - 0.25 * eff)
    out[..., 0] = np.clip(l_ch + (8.5 * eff) * (1.0 - l_ch / 115.0), 0.0, 98.0)
    return lab_f32_to_bgr_u8(out)


def apply_undereye_brighten(
    bgr: np.ndarray,
    undereye_mask: np.ndarray,
    skin_mask: np.ndarray,
    intensity: float = 0.45,
) -> np.ndarray:
    """温和淡化眼下青紫黑眼圈并提亮泪沟阴影，保留自然卧蚕结构。"""
    if intensity <= 1e-4 or float(undereye_mask.max()) < 1e-3:
        return bgr

    eff = np.clip(undereye_mask * skin_mask * intensity * 0.72, 0.0, 0.75)
    lab = bgr_to_lab_f32(bgr)
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]

    valid = eff > 0.05
    if int(np.count_nonzero(valid)) < 20:
        return bgr

    # 参考皮肤整体亮度，只提亮比周边肤色偏暗的阴影部分
    skin_valid = skin_mask > 0.5
    ref_l = float(np.median(l_ch[skin_valid])) if int(np.count_nonzero(skin_valid)) > 50 else float(np.median(l_ch[valid]))
    darkness = np.clip((ref_l - l_ch) / 22.0, 0.0, 1.0)

    out = lab.copy()
    out[..., 0] = np.clip(l_ch + (6.0 + 8.5 * darkness) * eff, 0.0, 97.0)
    # 轻微中和眼下偏青/偏紫（负 b / 偏高 a）
    cool_cast = np.maximum(6.0 - b_ch, 0.0)
    out[..., 2] = b_ch + cool_cast * 0.25 * eff
    out[..., 1] = a_ch - np.maximum(a_ch - 14.0, 0.0) * 0.22 * eff
    return lab_f32_to_bgr_u8(out)


def apply_eye_brighten(
    bgr: np.ndarray,
    eye_open_mask: np.ndarray,
    iris_mask: np.ndarray,
    intensity: float = 0.4,
) -> np.ndarray:
    """亮眼：轻度去红血丝 + 增强虹膜微对比度与眼神光锐度。"""
    if intensity <= 1e-4 or float(eye_open_mask.max()) < 1e-3:
        return bgr

    lab = bgr_to_lab_f32(bgr)
    out = lab.copy()

    # 眼白去红血丝（眼裂内扣除虹膜区域）
    sclera = np.clip(eye_open_mask * (1.0 - iris_mask), 0.0, 1.0)
    sclera_eff = sclera * intensity * 0.55
    out[..., 0] = np.clip(out[..., 0] + 4.5 * sclera_eff, 0.0, 98.0)
    out[..., 1] = out[..., 1] - np.maximum(out[..., 1] - 3.0, 0.0) * (0.45 * sclera_eff)
    out[..., 2] = out[..., 2] - np.maximum(out[..., 2] - 2.0, 0.0) * (0.35 * sclera_eff)

    # 虹膜局部微对比增强（非锐化掩模）
    blur_l = cv2.GaussianBlur(lab[..., 0], (0, 0), sigmaX=2.0, sigmaY=2.0)
    detail_l = lab[..., 0] - blur_l
    iris_eff = np.clip(iris_mask * intensity * 0.85, 0.0, 0.9)
    out[..., 0] = np.clip(out[..., 0] + detail_l * (0.65 * iris_eff), 0.0, 99.0)

    return lab_f32_to_bgr_u8(out)


def apply_blemish_heal(
    bgr: np.ndarray,
    spots: Sequence[Tuple[float, float, float]],
) -> np.ndarray:
    """点击式祛痘/去瑕疵修复：接收归一化坐标 (nx, ny, nradius) 执行无缝修补。"""
    if not spots:
        return bgr

    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    max_r = 3
    for nx, ny, nr in spots:
        cx = int(round(np.clip(nx, 0.0, 1.0) * (w - 1)))
        cy = int(round(np.clip(ny, 0.0, 1.0) * (h - 1)))
        radius = max(3, int(round(np.clip(nr, 0.003, 0.08) * max(h, w))))
        max_r = max(max_r, radius)
        cv2.circle(mask, (cx, cy), radius, 255, -1)

    if int(np.count_nonzero(mask)) == 0:
        return bgr

    healed = cv2.inpaint(bgr, mask, inpaintRadius=max(3, int(max_r * 0.9)), flags=cv2.INPAINT_TELEA)
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigmaX=max(1.5, max_r * 0.35))
    return alpha_blend_u8(bgr, healed, soft)
