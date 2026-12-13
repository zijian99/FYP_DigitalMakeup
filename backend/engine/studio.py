"""Background studio (halo-free DSLR bokeh / B&W / backdrop) and color grading."""

from __future__ import annotations

from typing import Literal, Optional

import cv2
import numpy as np

from backend.engine.color_math import (
    alpha_blend_u8,
    bgr_to_lab_f32,
    hex_to_bgr,
    lab_f32_to_bgr_u8,
    masked_color_transfer_lab,
)

BgMode = Literal["none", "bokeh", "desaturate", "solid"]
ColorPreset = Literal["none", "warm_golden", "cool_editorial", "film_matte", "rose_glow", "bw_portrait"]


def apply_background_studio(
    bgr: np.ndarray,
    subject_mask: np.ndarray,
    mode: BgMode = "none",
    blur_strength: float = 0.0,
    solid_hex: str = "#E8E2DA",
) -> np.ndarray:
    """背景虚化/黑白抽色/换纯色棚拍底；虚化前先修补主体边缘避免发丝光晕渗透。"""
    if mode == "none" or (mode == "bokeh" and blur_strength <= 1e-4):
        return bgr

    h, w = bgr.shape[:2]
    fg = np.clip(subject_mask, 0.0, 1.0)
    bg = 1.0 - fg
    if float(bg.max()) < 0.02:
        return bgr

    if mode == "solid":
        b, g, r = hex_to_bgr(solid_hex)
        backdrop = np.empty_like(bgr)
        backdrop[..., 0] = b
        backdrop[..., 1] = g
        backdrop[..., 2] = r
        return alpha_blend_u8(backdrop, bgr, fg)

    if mode == "desaturate":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        bg_gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        strength = np.clip(blur_strength if blur_strength > 0 else 0.85, 0.0, 1.0)
        bg_mix = alpha_blend_u8(bgr, bg_gray, np.full((h, w), strength, dtype=np.float32))
        return alpha_blend_u8(bg_mix, bgr, fg)

    # DSLR 虚化：把背景像素归一化卷积模糊（只对背景加权，彻底消除主体颜色溢入背景的晕边）
    scale = max(h, w) / 512.0
    sigma = max(2.0, (4.0 + 20.0 * blur_strength) * scale)
    bg_weight = np.clip(bg, 0.0, 1.0).astype(np.float32)

    weighted_img = bgr.astype(np.float32) * bg_weight[..., None]
    blur_num = cv2.GaussianBlur(weighted_img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    blur_den = cv2.GaussianBlur(bg_weight, (0, 0), sigmaX=sigma, sigmaY=sigma)
    safe_den = np.maximum(blur_den, 1e-3)[..., None]
    blurred_bg = np.clip(blur_num / safe_den, 0.0, 255.0).astype(np.uint8)

    # 当某些纯前景区域分母太小时回退普通模糊，避免边缘黑边
    fallback_bg = cv2.GaussianBlur(bgr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    den_blend = np.clip(blur_den * 5.0, 0.0, 1.0)
    clean_bg = alpha_blend_u8(fallback_bg, blurred_bg, den_blend)
    return alpha_blend_u8(clean_bg, bgr, fg)


def apply_lighting_and_color(
    bgr: np.ndarray,
    exposure: float = 0.0,
    contrast: float = 0.0,
    warmth: float = 0.0,
    saturation: float = 0.0,
    auto_enhance: float = 0.0,
    preset: ColorPreset = "none",
    preset_intensity: float = 0.75,
) -> np.ndarray:
    """光影微调、自动均衡（Lab CLAHE + 轻度白平衡）与人像调色预设。"""
    has_work = any(
        [
            abs(exposure) > 1e-3,
            abs(contrast) > 1e-3,
            abs(warmth) > 1e-3,
            abs(saturation) > 1e-3,
            auto_enhance > 1e-3,
            preset != "none" and preset_intensity > 1e-3,
        ]
    )
    if not has_work:
        return bgr

    out = bgr.copy()

    # 1. 自动光影均衡：仅对 Lab L 通道做温和 CLAHE + 轻度灰世界白平衡
    if auto_enhance > 1e-3:
        lab_u8 = cv2.cvtColor(out, cv2.COLOR_BGR2Lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        lab_u8[..., 0] = clahe.apply(lab_u8[..., 0])
        enhanced = cv2.cvtColor(lab_u8, cv2.COLOR_Lab2BGR)

        # 温和白平衡（最多拉回 35%，避免破坏刻意暖调灯光）
        b_m, g_m, r_m = enhanced[..., 0].mean(), enhanced[..., 1].mean(), enhanced[..., 2].mean()
        avg_m = (b_m + g_m + r_m) / 3.0
        wb = enhanced.astype(np.float32)
        wb[..., 0] *= np.clip(1.0 + (avg_m / max(b_m, 1.0) - 1.0) * 0.35, 0.85, 1.15)
        wb[..., 1] *= np.clip(1.0 + (avg_m / max(g_m, 1.0) - 1.0) * 0.35, 0.85, 1.15)
        wb[..., 2] *= np.clip(1.0 + (avg_m / max(r_m, 1.0) - 1.0) * 0.35, 0.85, 1.15)
        wb_u8 = np.clip(np.round(wb), 0, 255).astype(np.uint8)
        out = alpha_blend_u8(out, wb_u8, np.full(out.shape[:2], auto_enhance * 0.65, dtype=np.float32))

    # 2. 手动曝光 / 对比度 / 色温 / 饱和度（在 Lab 空间操作更自然）
    if abs(exposure) > 1e-3 or abs(contrast) > 1e-3 or abs(warmth) > 1e-3 or abs(saturation) > 1e-3:
        lab = bgr_to_lab_f32(out)
        l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]

        if abs(exposure) > 1e-3:
            l_ch = l_ch + exposure * 18.0
        if abs(contrast) > 1e-3:
            c_factor = 1.0 + contrast * 0.45
            l_ch = (l_ch - 50.0) * c_factor + 50.0
        if abs(warmth) > 1e-3:
            b_ch = b_ch + warmth * 14.0
            a_ch = a_ch + warmth * 2.5
        if abs(saturation) > 1e-3:
            s_factor = max(0.0, 1.0 + saturation * 0.75)
            a_ch = a_ch * s_factor
            b_ch = b_ch * s_factor

        lab[..., 0], lab[..., 1], lab[..., 2] = l_ch, a_ch, b_ch
        out = lab_f32_to_bgr_u8(lab)

    # 3. 预设人像调色
    if preset != "none" and preset_intensity > 1e-3:
        graded = _apply_preset_look(out, preset)
        out = alpha_blend_u8(out, graded, np.full(out.shape[:2], preset_intensity, dtype=np.float32))

    return out


def _apply_preset_look(bgr: np.ndarray, preset: ColorPreset) -> np.ndarray:
    lab = bgr_to_lab_f32(bgr)
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]

    if preset == "warm_golden":
        lab[..., 0] = (l_ch - 48.0) * 1.06 + 50.0
        lab[..., 1] = a_ch * 1.04 + 2.0
        lab[..., 2] = b_ch * 1.12 + 7.5
    elif preset == "cool_editorial":
        lab[..., 0] = (l_ch - 50.0) * 1.12 + 49.0
        lab[..., 1] = a_ch * 0.92 - 1.5
        lab[..., 2] = b_ch * 0.88 - 6.5
    elif preset == "film_matte":
        # 提黑点 + 柔和褪色胶片感
        lab[..., 0] = 8.0 + l_ch * 0.86
        lab[..., 1] = a_ch * 0.85 + 1.5
        lab[..., 2] = b_ch * 0.88 + 4.0
    elif preset == "rose_glow":
        lab[..., 0] = l_ch * 1.03 + 2.0
        lab[..., 1] = a_ch * 1.08 + 5.5
        lab[..., 2] = b_ch * 0.96 + 1.5
    elif preset == "bw_portrait":
        lab[..., 0] = (l_ch - 48.0) * 1.18 + 48.5
        lab[..., 1] = 0.0
        lab[..., 2] = 0.0

    return lab_f32_to_bgr_u8(lab)


def apply_reference_color_grade(
    bgr: np.ndarray,
    ref_bgr: np.ndarray,
    intensity: float = 0.5,
) -> np.ndarray:
    """全图 MKL 最优传输参考调色（把参考图氛围迁移到整张照片）。"""
    if intensity <= 1e-4:
        return bgr
    full_dest = np.ones(bgr.shape[:2], dtype=np.float32)
    full_ref = np.ones(ref_bgr.shape[:2], dtype=np.float32)
    return masked_color_transfer_lab(
        dest_bgr=bgr,
        dest_mask=full_dest,
        ref_bgr=ref_bgr,
        ref_mask=full_ref,
        method="mkl",
        intensity=intensity,
        luminance_weight=0.35,
    )
