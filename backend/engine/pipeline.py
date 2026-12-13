"""End-to-end non-destructive portrait analysis and rendering pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.engine.bisenet import (
    CLASS_BG,
    CLASS_HAIR,
    CLASS_L_BROW,
    CLASS_L_EYE,
    CLASS_LOWER_LIP,
    CLASS_MOUTH_INNER,
    CLASS_NOSE,
    CLASS_R_BROW,
    CLASS_R_EYE,
    CLASS_SKIN,
    CLASS_UPPER_LIP,
    FaceParser,
    NUM_CLASSES,
)
from backend.engine.landmarks import (
    FaceLandmarksResult,
    LandmarkDetector,
    build_blush_mask,
    build_eye_open_mask,
    build_eyeliner_mask,
    build_eyeshadow_mask,
    build_inner_mouth_mask,
    build_iris_mask,
    build_undereye_mask,
)
from backend.engine.makeup import (
    apply_blush,
    apply_brow_tint,
    apply_eye_color,
    apply_eyeliner,
    apply_eyeshadow,
    apply_hair_color,
    apply_lipstick,
    apply_reference_makeup_transfer,
)
from backend.engine.masks import extract_soft_mask
from backend.engine.retouch import (
    apply_blemish_heal,
    apply_eye_brighten,
    apply_skin_smoothing,
    apply_teeth_whitening,
    apply_undereye_brighten,
)
from backend.engine.studio import (
    apply_background_studio,
    apply_lighting_and_color,
    apply_reference_color_grade,
)


@dataclass
class FaceAnalysis:
    """缓存单张人像的 uint8 软蒙版以节省 75% 内存，按需即时解码为 [0,1] float32。"""

    image_shape: Tuple[int, int]
    landmarks: Optional[FaceLandmarksResult]
    masks_u8: Dict[str, np.ndarray] = field(default_factory=dict)
    detected_parts: List[str] = field(default_factory=list)

    def get_mask(self, key: str) -> np.ndarray:
        raw = self.masks_u8.get(key)
        if raw is None:
            return np.zeros(self.image_shape, dtype=np.float32)
        return raw.astype(np.float32) * (1.0 / 255.0)

    def get_masks_dict(self, keys: List[str]) -> Dict[str, np.ndarray]:
        return {k: self.get_mask(k) for k in keys if k in self.masks_u8}

    def scaled_to(self, target_shape: Tuple[int, int]) -> "FaceAnalysis":
        """将已精修的 uint8 软蒙版平滑缩放到导出分辨率，免去低内存容器重复推理峰值。"""
        if self.image_shape == target_shape:
            return self
        th, tw = target_shape
        scaled = {
            k: cv2.resize(v, (tw, th), interpolation=cv2.INTER_LINEAR)
            for k, v in self.masks_u8.items()
        }
        return FaceAnalysis(
            image_shape=target_shape,
            landmarks=self.landmarks,
            masks_u8=scaled,
            detected_parts=list(self.detected_parts),
        )


# 内置一键妆容/人像风格预设
LOOK_PRESETS: Dict[str, Dict[str, Any]] = {
    "natural_dewy": {
        "label": "Natural Dewy",
        "description": "Soft rose lip, light skin polish, subtle under-eye lift & warm glow",
        "config": {
            "lipstick": {"enabled": True, "color": "#C96A72", "intensity": 0.42, "finish": "glossy"},
            "blush": {"enabled": True, "color": "#E28A8A", "intensity": 0.30},
            "retouch": {"skin_smooth": 0.35, "teeth_whiten": 0.35, "undereye_brighten": 0.40, "eye_brighten": 0.30},
            "studio": {"auto_enhance": 0.25, "preset": "rose_glow", "preset_intensity": 0.30},
        },
    },
    "classic_red": {
        "label": "Classic Red Glam",
        "description": "Velvet crimson lips, defined eyeliner, crisp retouch & DSLR bokeh",
        "config": {
            "lipstick": {"enabled": True, "color": "#B31B2C", "intensity": 0.78, "finish": "matte"},
            "blush": {"enabled": True, "color": "#D46A6A", "intensity": 0.28},
            "eyeshadow": {"enabled": True, "color": "#7A5448", "intensity": 0.35},
            "eyeliner": {"enabled": True, "color": "#1A1615", "intensity": 0.58},
            "brows": {"enabled": True, "color": "#3D2B24", "intensity": 0.32},
            "retouch": {"skin_smooth": 0.45, "teeth_whiten": 0.45, "undereye_brighten": 0.45, "eye_brighten": 0.42},
            "studio": {"bg_mode": "bokeh", "bg_blur": 0.45, "contrast": 0.12},
        },
    },
    "copper_autumn": {
        "label": "Copper Autumn",
        "description": "Warm copper hair tint, terracotta lips, bronze eyeshadow & golden light",
        "config": {
            "lipstick": {"enabled": True, "color": "#A64B3C", "intensity": 0.62, "finish": "satin"},
            "hair": {"enabled": True, "color": "#9E4624", "intensity": 0.58, "style": "solid"},
            "blush": {"enabled": True, "color": "#C9755A", "intensity": 0.38},
            "eyeshadow": {"enabled": True, "color": "#8C5239", "intensity": 0.45},
            "retouch": {"skin_smooth": 0.35, "undereye_brighten": 0.35, "eye_brighten": 0.30},
            "studio": {"preset": "warm_golden", "preset_intensity": 0.45},
        },
    },
    "rose_ombre": {
        "label": "Rose Ombre Editorial",
        "description": "Dusty rose ombre hair, berry satin lips, cool editorial color grade",
        "config": {
            "lipstick": {"enabled": True, "color": "#9E3656", "intensity": 0.65, "finish": "satin"},
            "hair": {"enabled": True, "color": "#3B2834", "secondary_color": "#C46B8E", "intensity": 0.68, "style": "ombre"},
            "eyeshadow": {"enabled": True, "color": "#7B4B66", "intensity": 0.42},
            "eyeliner": {"enabled": True, "color": "#1E1820", "intensity": 0.45},
            "retouch": {"skin_smooth": 0.40, "eye_brighten": 0.40},
            "studio": {"bg_mode": "bokeh", "bg_blur": 0.55, "preset": "cool_editorial", "preset_intensity": 0.40},
        },
    },
    "clean_headshot": {
        "label": "Pro Headshot",
        "description": "Studio retouch only: natural skin, bright eyes, white teeth & DSLR bokeh",
        "config": {
            "retouch": {"skin_smooth": 0.42, "teeth_whiten": 0.55, "undereye_brighten": 0.50, "eye_brighten": 0.45},
            "studio": {"bg_mode": "bokeh", "bg_blur": 0.60, "auto_enhance": 0.35, "contrast": 0.08},
        },
    },
}


class PortraitEngine:
    """统一管理 BiSeNet + MediaPipe 模型实例，并提供缓存式分析与全分辨率渲染。"""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self.parser = FaceParser(self.model_dir)
        self.landmarker = LandmarkDetector(self.model_dir / "face_landmarker.task")

    def analyze(self, bgr: np.ndarray) -> FaceAnalysis:
        h, w = bgr.shape[:2]
        lm = self.landmarker.detect(bgr)
        bbox = lm.bbox if lm is not None else None
        probs, _ = self.parser.parse(bgr, face_bbox=bbox)

        # 立即释放 19 类全图 softmax 概率，并逐个压成 uint8 蒙版以降低高分导出峰值内存
        def _to_u8(arr: np.ndarray) -> np.ndarray:
            return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)

        lip_mask = extract_soft_mask(
            probs, [CLASS_UPPER_LIP, CLASS_LOWER_LIP], (h, w), guide_bgr=bgr, guided_radius=4, guided_eps=2e-3, feather_sigma=0.8
        )
        hair_mask = extract_soft_mask(
            probs, [CLASS_HAIR], (h, w), guide_bgr=bgr, guided_radius=5, guided_eps=1.5e-4
        )
        # 裁掉极低尾概率，避免染发在浅色纯白背景外围出现淡色光晕
        hair_u8 = _to_u8(np.clip((hair_mask - 0.08) / 0.92, 0.0, 1.0))
        del hair_mask

        skin_mask = extract_soft_mask(
            probs, [CLASS_SKIN, CLASS_NOSE], (h, w), guide_bgr=bgr, guided_radius=6, guided_eps=2e-3, feather_sigma=1.2
        )
        brow_mask = extract_soft_mask(
            probs, [CLASS_L_BROW, CLASS_R_BROW], (h, w), guide_bgr=bgr, guided_radius=4, guided_eps=2e-3, feather_sigma=0.8
        )
        bisenet_eye = extract_soft_mask(probs, [CLASS_L_EYE, CLASS_R_EYE], (h, w), feather_sigma=1.0)
        mouth_inner_seg = extract_soft_mask(probs, [CLASS_MOUTH_INNER], (h, w), feather_sigma=0.8)

        # 前景主体蒙版（所有非背景类别之和），用于背景虚化与替换
        fg_classes = [c for c in range(NUM_CLASSES) if c != CLASS_BG]
        subject_u8 = _to_u8(
            extract_soft_mask(probs, fg_classes, (h, w), guide_bgr=bgr, guided_radius=12, guided_eps=6e-4)
        )
        del probs

        # 结合 478 关键点构建 BiSeNet 无法直接分割的化妆部位蒙版
        if lm is not None:
            eye_open_mask = build_eye_open_mask((h, w), lm)
            iris_ring, _ = build_iris_mask((h, w), lm)
            eyeshadow_u8 = _to_u8(build_eyeshadow_mask((h, w), lm))
            eyeliner_u8 = _to_u8(build_eyeliner_mask((h, w), lm))
            blush_u8 = _to_u8(build_blush_mask((h, w), lm))
            undereye_u8 = _to_u8(build_undereye_mask((h, w), lm))
            inner_mouth_lm = build_inner_mouth_mask((h, w), lm)
            # 牙齿蒙版取 BiSeNet 口腔与关键点内唇的并集再扣除嘴唇边缘
            teeth_u8 = _to_u8(np.clip(np.maximum(mouth_inner_seg, inner_mouth_lm * 0.85) * (1.0 - lip_mask), 0.0, 1.0))
            iris_u8 = _to_u8(iris_ring)
            del iris_ring, inner_mouth_lm
        else:
            empty_u8 = np.zeros((h, w), dtype=np.uint8)
            eye_open_mask = bisenet_eye
            iris_u8 = empty_u8
            eyeshadow_u8 = empty_u8
            eyeliner_u8 = empty_u8
            blush_u8 = empty_u8
            undereye_u8 = empty_u8
            teeth_u8 = _to_u8(mouth_inner_seg)

        # 磨皮蒙版排除眼睛/眉毛/嘴唇，保持五官锐利
        clean_skin_u8 = _to_u8(np.clip(skin_mask * (1.0 - np.maximum.reduce([lip_mask, brow_mask, eye_open_mask])), 0.0, 1.0))

        masks_u8: Dict[str, np.ndarray] = {
            "lips": _to_u8(lip_mask),
            "hair": hair_u8,
            "skin": clean_skin_u8,
            "skin_raw": _to_u8(skin_mask),
            "brows": _to_u8(brow_mask),
            "eyes": _to_u8(eye_open_mask),
            "iris": iris_u8,
            "eyeshadow": eyeshadow_u8,
            "eyeliner": eyeliner_u8,
            "blush": blush_u8,
            "undereye": undereye_u8,
            "teeth": teeth_u8,
            "subject": subject_u8,
        }
        detected = [name for name in ("skin", "lips", "hair", "brows", "eyes", "iris", "teeth") if int(masks_u8[name].max()) > 64]
        return FaceAnalysis(image_shape=(h, w), landmarks=lm, masks_u8=masks_u8, detected_parts=detected)

    def render(
        self,
        bgr: np.ndarray,
        analysis: FaceAnalysis,
        params: Dict[str, Any],
        ref_bgr: Optional[np.ndarray] = None,
        ref_analysis: Optional[FaceAnalysis] = None,
    ) -> np.ndarray:
        """按物理层序执行非破坏性人像处理管线：瑕疵修复 → 皮肤/眼齿精修 → 彩妆/参考迁移 → 背景与调色。"""
        out = bgr.copy()
        get_m = analysis.get_mask

        # 1. 祛痘/斑点修复（最先做，避免磨皮或腮红把瑕疵放大）
        blemishes = params.get("blemishes") or []
        if blemishes:
            spots = [(float(s["x"]), float(s["y"]), float(s.get("radius", 0.015))) for s in blemishes]
            out = apply_blemish_heal(out, spots)

        # 2. 自然人像精修
        retouch = params.get("retouch") or {}
        if float(retouch.get("skin_smooth", 0.0)) > 0:
            out = apply_skin_smoothing(
                out,
                get_m("skin"),
                intensity=float(retouch["skin_smooth"]),
                preserve_texture=float(retouch.get("preserve_texture", 0.6)),
            )
        if float(retouch.get("undereye_brighten", 0.0)) > 0:
            out = apply_undereye_brighten(
                out,
                get_m("undereye"),
                get_m("skin_raw"),
                intensity=float(retouch["undereye_brighten"]),
            )
        if float(retouch.get("teeth_whiten", 0.0)) > 0:
            out = apply_teeth_whitening(out, get_m("teeth"), intensity=float(retouch["teeth_whiten"]))
        if float(retouch.get("eye_brighten", 0.0)) > 0:
            out = apply_eye_brighten(out, get_m("eyes"), get_m("iris"), intensity=float(retouch["eye_brighten"]))

        # 3. 参考图妆容迁移（若用户上传了参考图并启用）
        ref_cfg = params.get("reference_transfer") or {}
        if ref_cfg.get("enabled") and ref_bgr is not None and ref_analysis is not None:
            parts = list(ref_cfg.get("parts") or ["lips"])
            out = apply_reference_makeup_transfer(
                dest_bgr=out,
                dest_masks=analysis.get_masks_dict(parts),
                ref_bgr=ref_bgr,
                ref_masks=ref_analysis.get_masks_dict(parts),
                parts=parts,
                intensity=float(ref_cfg.get("intensity", 0.75)),
                method=str(ref_cfg.get("method", "mkl")),
            )

        # 4. 手动彩妆图层
        blush = params.get("blush") or {}
        if blush.get("enabled") and float(blush.get("intensity", 0.0)) > 0:
            out = apply_blush(out, get_m("blush"), get_m("skin"), str(blush["color"]), float(blush["intensity"]))

        eyeshadow = params.get("eyeshadow") or {}
        if eyeshadow.get("enabled") and float(eyeshadow.get("intensity", 0.0)) > 0:
            out = apply_eyeshadow(out, get_m("eyeshadow"), str(eyeshadow["color"]), float(eyeshadow["intensity"]))

        eyeliner = params.get("eyeliner") or {}
        if eyeliner.get("enabled") and float(eyeliner.get("intensity", 0.0)) > 0:
            out = apply_eyeliner(out, get_m("eyeliner"), str(eyeliner.get("color", "#1C1917")), float(eyeliner["intensity"]))

        brows = params.get("brows") or {}
        if brows.get("enabled") and float(brows.get("intensity", 0.0)) > 0:
            out = apply_brow_tint(out, get_m("brows"), str(brows["color"]), float(brows["intensity"]))

        eye_color = params.get("eye_color") or {}
        if eye_color.get("enabled") and float(eye_color.get("intensity", 0.0)) > 0:
            out = apply_eye_color(out, get_m("iris"), str(eye_color["color"]), float(eye_color["intensity"]))

        lipstick = params.get("lipstick") or {}
        if lipstick.get("enabled") and float(lipstick.get("intensity", 0.0)) > 0:
            out = apply_lipstick(
                out,
                get_m("lips"),
                str(lipstick["color"]),
                intensity=float(lipstick["intensity"]),
                finish=lipstick.get("finish", "satin"),
            )

        hair = params.get("hair") or {}
        if hair.get("enabled") and float(hair.get("intensity", 0.0)) > 0:
            out = apply_hair_color(
                out,
                get_m("hair"),
                str(hair["color"]),
                intensity=float(hair["intensity"]),
                style=hair.get("style", "solid"),
                secondary_hex=hair.get("secondary_color"),
            )

        # 5. 背景虚化/棚拍与全局调色
        studio = params.get("studio") or {}
        bg_mode = studio.get("bg_mode", "none")
        if bg_mode != "none":
            out = apply_background_studio(
                out,
                get_m("subject"),
                mode=bg_mode,
                blur_strength=float(studio.get("bg_blur", 0.0)),
                solid_hex=str(studio.get("bg_color", "#E8E2DA")),
            )

        if ref_cfg.get("grade_enabled") and ref_bgr is not None and float(ref_cfg.get("grade_intensity", 0.0)) > 0:
            out = apply_reference_color_grade(out, ref_bgr, intensity=float(ref_cfg["grade_intensity"]))

        out = apply_lighting_and_color(
            out,
            exposure=float(studio.get("exposure", 0.0)),
            contrast=float(studio.get("contrast", 0.0)),
            warmth=float(studio.get("warmth", 0.0)),
            saturation=float(studio.get("saturation", 0.0)),
            auto_enhance=float(studio.get("auto_enhance", 0.0)),
            preset=studio.get("preset", "none"),
            preset_intensity=float(studio.get("preset_intensity", 0.75)),
        )
        return out
