"""Cosmetic-specific makeup rendering algorithms operating at native resolution."""

from __future__ import annotations

from typing import Literal, Optional, Sequence

import cv2
import numpy as np

from backend.engine.color_math import (
    alpha_blend_u8,
    bgr_to_lab_f32,
    blend_multiply,
    blend_soft_light,
    hex_to_bgr,
    hex_to_lab,
    lab_f32_to_bgr_u8,
    masked_color_transfer_lab,
)

LipFinish = Literal["matte", "satin", "glossy"]
HairStyle = Literal["solid", "ombre"]


def apply_lipstick(
    bgr: np.ndarray,
    lip_mask: np.ndarray,
    hex_color: str,
    intensity: float = 0.65,
    finish: LipFinish = "satin",
) -> np.ndarray:
    """在 CIE Lab 空间叠加口红色相并保留唇纹与高光，支持雾面/缎光/水光质感。"""
    if intensity <= 1e-4 or float(lip_mask.max()) < 1e-3:
        return bgr

    lab = bgr_to_lab_f32(bgr)
    tar_l, tar_a, tar_b = hex_to_lab(hex_color)

    valid = lip_mask > 0.25
    if int(np.count_nonzero(valid)) < 15:
        return bgr

    # 提取唇部原生明度与局部纹理（唇纹 + 高光）
    l_ch = lab[..., 0]
    a_ch = lab[..., 1]
    b_ch = lab[..., 2]

    orig_mean_l = float(np.average(l_ch[valid], weights=lip_mask[valid]))
    # 局部高频保留唇纹；避免死平色块
    h, w = bgr.shape[:2]
    sigma_detail = max(2.0, max(h, w) * 0.006)
    l_base = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=sigma_detail, sigmaY=sigma_detail)
    l_detail = l_ch - l_base

    # 高光探测（原生嘴唇水光亮点）
    specular = np.clip((l_ch - (orig_mean_l + 9.0)) / 18.0, 0.0, 1.0)

    # 目标亮度按原唇亮度温和靠拢，让深浆果色够深、裸色够柔
    l_shift_weight = 0.48 if finish == "matte" else 0.36
    new_l = l_base + (tar_l - orig_mean_l) * l_shift_weight + l_detail * (0.85 if finish == "matte" else 1.0)

    # 质感微调：雾面压弱高光、水光增强唇峰高光
    if finish == "matte":
        new_l = new_l - specular * 5.5
        chroma_gain = 1.05
    elif finish == "glossy":
        # 对唇部中上高亮带施加轻柔水光增益
        gloss_boost = np.clip((l_ch - (orig_mean_l + 4.0)) / 14.0, 0.0, 1.0) ** 1.4
        new_l = new_l + gloss_boost * (13.0 * intensity)
        chroma_gain = 0.96
    else:
        chroma_gain = 1.0

    # 色度在保留原生高光区泛白的前提下向目标色相靠拢
    spec_damp = 1.0 - specular * (0.45 if finish == "glossy" else 0.18)
    eff_alpha = np.clip(lip_mask * intensity, 0.0, 1.0)
    chroma_alpha = np.clip(eff_alpha * chroma_gain * spec_damp, 0.0, 0.95)

    out_lab = lab.copy()
    out_lab[..., 0] = l_ch * (1.0 - eff_alpha) + np.clip(new_l, 2.0, 98.0) * eff_alpha
    out_lab[..., 1] = a_ch * (1.0 - chroma_alpha) + tar_a * chroma_alpha
    out_lab[..., 2] = b_ch * (1.0 - chroma_alpha) + tar_b * chroma_alpha
    return lab_f32_to_bgr_u8(out_lab)


def apply_hair_color(
    bgr: np.ndarray,
    hair_mask: np.ndarray,
    hex_color: str,
    intensity: float = 0.6,
    style: HairStyle = "solid",
    secondary_hex: Optional[str] = None,
) -> np.ndarray:
    """保留发丝明暗纹理的 CIE Lab 染发，支持纯色与上下渐变（Ombre）。"""
    if intensity <= 1e-4 or float(hair_mask.max()) < 1e-3:
        return bgr

    valid = hair_mask > 0.2
    if int(np.count_nonzero(valid)) < 50:
        return bgr

    lab = bgr_to_lab_f32(bgr)
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    tar1_l, tar1_a, tar1_b = hex_to_lab(hex_color)

    h, w = bgr.shape[:2]
    if style == "ombre" and secondary_hex:
        tar2_l, tar2_a, tar2_b = hex_to_lab(secondary_hex)
        ys = np.where(valid)[0]
        y_min, y_max = float(ys.min()), float(max(ys.max(), ys.min() + 1))
        y_norm = np.clip((np.arange(h, dtype=np.float32) - y_min) / (y_max - y_min), 0.0, 1.0)
        # 在发中 35%~80% 区间平滑过渡到发尾颜色
        grad = np.clip((y_norm - 0.35) / 0.45, 0.0, 1.0)[:, None]
        tar_l_map = tar1_l * (1.0 - grad) + tar2_l * grad
        tar_a_map = tar1_a * (1.0 - grad) + tar2_a * grad
        tar_b_map = tar1_b * (1.0 - grad) + tar2_b * grad
    else:
        tar_l_map = tar1_l
        tar_a_map = tar1_a
        tar_b_map = tar1_b

    # 分离发丝高频光泽与大面积底色亮度，保证染浅/染深后仍有发丝层次
    orig_mean_l = float(np.average(l_ch[valid], weights=hair_mask[valid]))
    sigma = max(4.0, max(h, w) * 0.015)
    l_smooth = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=sigma, sigmaY=sigma)
    l_detail = l_ch - l_smooth

    # 极暗阴影区自动降低色度权重，防止黑发阴影变成荧光噪点
    shadow_guard = np.clip((l_ch - 6.0) / 22.0, 0.28, 1.0)
    new_l = np.clip(l_smooth + (tar_l_map - orig_mean_l) * 0.45 + l_detail * 1.08, 2.0, 96.0)

    eff_alpha = np.clip(hair_mask * intensity, 0.0, 1.0)
    chroma_alpha = np.clip(eff_alpha * shadow_guard, 0.0, 0.92)

    out_lab = lab.copy()
    out_lab[..., 0] = l_ch * (1.0 - eff_alpha * 0.85) + new_l * (eff_alpha * 0.85)
    out_lab[..., 1] = a_ch * (1.0 - chroma_alpha) + tar_a_map * chroma_alpha
    out_lab[..., 2] = b_ch * (1.0 - chroma_alpha) + tar_b_map * chroma_alpha
    return lab_f32_to_bgr_u8(out_lab)


def apply_blush(
    bgr: np.ndarray,
    cheek_mask: np.ndarray,
    skin_mask: np.ndarray,
    hex_color: str,
    intensity: float = 0.4,
) -> np.ndarray:
    """将腮红限定在皮肤蒙版内，用 Soft Light + 轻度 Lab 暖色融合呈现自然血色。"""
    if intensity <= 1e-4 or float(cheek_mask.max()) < 1e-3:
        return bgr

    effective_mask = np.clip(cheek_mask * skin_mask * intensity * 0.65, 0.0, 0.72)
    b, g, r = hex_to_bgr(hex_color)
    base_f = bgr.astype(np.float32) / 255.0
    color_layer = np.empty_like(base_f)
    color_layer[..., 0] = b / 255.0
    color_layer[..., 1] = g / 255.0
    color_layer[..., 2] = r / 255.0

    blended = blend_soft_light(base_f, color_layer) * 0.55 + blend_multiply(base_f, color_layer) * 0.45
    blended_u8 = np.clip(np.round(blended * 255.0), 0, 255).astype(np.uint8)
    return alpha_blend_u8(bgr, blended_u8, effective_mask)


def apply_eyeshadow(
    bgr: np.ndarray,
    shadow_mask: np.ndarray,
    hex_color: str,
    intensity: float = 0.45,
) -> np.ndarray:
    """用 Multiply 与 Lab 色度混合在眼窝叠加渐隐眼影。"""
    if intensity <= 1e-4 or float(shadow_mask.max()) < 1e-3:
        return bgr

    eff_mask = np.clip(shadow_mask * intensity * 0.78, 0.0, 0.85)
    b, g, r = hex_to_bgr(hex_color)
    base_f = bgr.astype(np.float32) / 255.0
    color_layer = np.empty_like(base_f)
    color_layer[..., 0] = b / 255.0
    color_layer[..., 1] = g / 255.0
    color_layer[..., 2] = r / 255.0

    # 眼影既要显色又不能盖死双眼皮折痕
    blended_f = blend_multiply(base_f, color_layer) * 0.65 + blend_soft_light(base_f, color_layer) * 0.35
    blended_u8 = np.clip(np.round(blended_f * 255.0), 0, 255).astype(np.uint8)
    return alpha_blend_u8(bgr, blended_u8, eff_mask)


def apply_eyeliner(
    bgr: np.ndarray,
    liner_mask: np.ndarray,
    hex_color: str = "#1C1917",
    intensity: float = 0.55,
) -> np.ndarray:
    if intensity <= 1e-4 or float(liner_mask.max()) < 1e-3:
        return bgr

    eff_mask = np.clip(liner_mask * intensity * 0.85, 0.0, 0.9)
    b, g, r = hex_to_bgr(hex_color)
    base_f = bgr.astype(np.float32) / 255.0
    color_layer = np.empty_like(base_f)
    color_layer[..., 0] = b / 255.0
    color_layer[..., 1] = g / 255.0
    color_layer[..., 2] = r / 255.0

    blended_f = blend_multiply(base_f, color_layer) * 0.5 + color_layer * 0.5
    blended_u8 = np.clip(np.round(blended_f * 255.0), 0, 255).astype(np.uint8)
    return alpha_blend_u8(bgr, blended_u8, eff_mask)


def apply_brow_tint(
    bgr: np.ndarray,
    brow_mask: np.ndarray,
    hex_color: str,
    intensity: float = 0.4,
) -> np.ndarray:
    """在 Lab 空间自然加深/改色眉毛并保留毛流质感。"""
    if intensity <= 1e-4 or float(brow_mask.max()) < 1e-3:
        return bgr

    valid = brow_mask > 0.25
    if int(np.count_nonzero(valid)) < 15:
        return bgr

    lab = bgr_to_lab_f32(bgr)
    tar_l, tar_a, tar_b = hex_to_lab(hex_color)
    orig_mean_l = float(np.average(lab[..., 0][valid], weights=brow_mask[valid]))

    eff = np.clip(brow_mask * intensity * 0.72, 0.0, 0.8)
    out = lab.copy()
    out[..., 0] = lab[..., 0] + (tar_l - orig_mean_l) * 0.4 * eff
    out[..., 1] = lab[..., 1] * (1.0 - eff) + tar_a * eff
    out[..., 2] = lab[..., 2] * (1.0 - eff) + tar_b * eff
    return lab_f32_to_bgr_u8(out)


def apply_eye_color(
    bgr: np.ndarray,
    iris_ring_mask: np.ndarray,
    hex_color: str,
    intensity: float = 0.55,
) -> np.ndarray:
    """美瞳改色：仅作用于虹膜环，保留中心黑瞳与白色眼神光。"""
    if intensity <= 1e-4 or float(iris_ring_mask.max()) < 1e-3:
        return bgr

    lab = bgr_to_lab_f32(bgr)
    tar_l, tar_a, tar_b = hex_to_lab(hex_color)

    # 保护眼睛白色反光点（L > 68 的眼神光不染色）并柔和降低饱和度防止塑料美瞳感
    catchlight_guard = np.clip((72.0 - lab[..., 0]) / 18.0, 0.0, 1.0)
    eff = np.clip(iris_ring_mask * catchlight_guard * intensity * 0.68, 0.0, 0.72)

    out = lab.copy()
    # 浅色美瞳需要温和提亮暗棕色虹膜，但保留虹膜原生放射纹理与深色外缘
    l_lift = np.clip((tar_l - 34.0) * 0.28, -8.0, 16.0)
    out[..., 0] = np.clip(lab[..., 0] + l_lift * eff, 4.0, 92.0)
    out[..., 1] = lab[..., 1] * (1.0 - eff) + (tar_a * 0.82) * eff
    out[..., 2] = lab[..., 2] * (1.0 - eff) + (tar_b * 0.82) * eff
    return lab_f32_to_bgr_u8(out)


def apply_reference_makeup_transfer(
    dest_bgr: np.ndarray,
    dest_masks: dict[str, np.ndarray],
    ref_bgr: np.ndarray,
    ref_masks: dict[str, np.ndarray],
    parts: Sequence[str],
    intensity: float = 0.8,
    method: str = "mkl",
) -> np.ndarray:
    """从参考图按部位迁移妆容色彩（Masked MKL / Lab），彻底取代旧版全图 RGB Reinhard。"""
    if intensity <= 1e-4 or not parts:
        return dest_bgr

    # 不同部位的光影保留比例不同：嘴唇与发色允许更多明暗变化，皮肤/腮红偏重保真原光影
    part_lum_weights = {
        "lips": 0.50,
        "hair": 0.42,
        "skin": 0.25,
        "brows": 0.45,
        "blush": 0.20,
    }

    out = dest_bgr.copy()
    for part in parts:
        d_mask = dest_masks.get(part)
        r_mask = ref_masks.get(part)
        if d_mask is None or r_mask is None:
            continue
        out = masked_color_transfer_lab(
            dest_bgr=out,
            dest_mask=d_mask,
            ref_bgr=ref_bgr,
            ref_mask=r_mask,
            method=method,
            intensity=intensity,
            luminance_weight=part_lum_weights.get(part, 0.35),
        )
    return out
