"""Pydantic request/response schemas for Portrait & Makeup Studio API."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

HEX_PATTERN = r"^#[0-9A-Fa-f]{6}$"


class LipstickParams(BaseModel):
    enabled: bool = False
    color: str = Field(default="#B31B2C", pattern=HEX_PATTERN)
    intensity: float = Field(default=0.65, ge=0.0, le=1.0)
    finish: Literal["matte", "satin", "glossy"] = "satin"


class HairParams(BaseModel):
    enabled: bool = False
    color: str = Field(default="#8C3B2B", pattern=HEX_PATTERN)
    secondary_color: Optional[str] = Field(default="#C46B8E", pattern=HEX_PATTERN)
    intensity: float = Field(default=0.60, ge=0.0, le=1.0)
    style: Literal["solid", "ombre"] = "solid"


class ColorLayerParams(BaseModel):
    enabled: bool = False
    color: str = Field(default="#D97A7A", pattern=HEX_PATTERN)
    intensity: float = Field(default=0.40, ge=0.0, le=1.0)


class RetouchParams(BaseModel):
    skin_smooth: float = Field(default=0.0, ge=0.0, le=1.0)
    preserve_texture: float = Field(default=0.62, ge=0.0, le=1.0)
    teeth_whiten: float = Field(default=0.0, ge=0.0, le=1.0)
    undereye_brighten: float = Field(default=0.0, ge=0.0, le=1.0)
    eye_brighten: float = Field(default=0.0, ge=0.0, le=1.0)


class BlemishSpot(BaseModel):
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    radius: float = Field(default=0.014, ge=0.004, le=0.06)


class ReferenceTransferParams(BaseModel):
    enabled: bool = False
    parts: List[Literal["lips", "hair", "skin", "brows", "blush"]] = Field(default_factory=lambda: ["lips"])
    intensity: float = Field(default=0.80, ge=0.0, le=1.0)
    method: Literal["mkl", "lab_reinhard"] = "mkl"
    grade_enabled: bool = False
    grade_intensity: float = Field(default=0.45, ge=0.0, le=1.0)


class StudioParams(BaseModel):
    bg_mode: Literal["none", "bokeh", "desaturate", "solid"] = "none"
    bg_blur: float = Field(default=0.50, ge=0.0, le=1.0)
    bg_color: str = Field(default="#E8E2DA", pattern=HEX_PATTERN)
    exposure: float = Field(default=0.0, ge=-1.0, le=1.0)
    contrast: float = Field(default=0.0, ge=-1.0, le=1.0)
    warmth: float = Field(default=0.0, ge=-1.0, le=1.0)
    saturation: float = Field(default=0.0, ge=-1.0, le=1.0)
    auto_enhance: float = Field(default=0.0, ge=0.0, le=1.0)
    preset: Literal["none", "warm_golden", "cool_editorial", "film_matte", "rose_glow", "bw_portrait"] = "none"
    preset_intensity: float = Field(default=0.65, ge=0.0, le=1.0)


class RenderParams(BaseModel):
    lipstick: LipstickParams = Field(default_factory=LipstickParams)
    hair: HairParams = Field(default_factory=HairParams)
    blush: ColorLayerParams = Field(default_factory=lambda: ColorLayerParams(color="#E28A8A", intensity=0.35))
    eyeshadow: ColorLayerParams = Field(default_factory=lambda: ColorLayerParams(color="#7A5448", intensity=0.40))
    eyeliner: ColorLayerParams = Field(default_factory=lambda: ColorLayerParams(color="#1C1917", intensity=0.55))
    brows: ColorLayerParams = Field(default_factory=lambda: ColorLayerParams(color="#3D2B24", intensity=0.35))
    eye_color: ColorLayerParams = Field(default_factory=lambda: ColorLayerParams(color="#2E8B75", intensity=0.55))
    retouch: RetouchParams = Field(default_factory=RetouchParams)
    blemishes: List[BlemishSpot] = Field(default_factory=list, max_length=60)
    reference_transfer: ReferenceTransferParams = Field(default_factory=ReferenceTransferParams)
    studio: StudioParams = Field(default_factory=StudioParams)
    export_format: Literal["jpeg", "png"] = "png"


class SessionCreateResponse(BaseModel):
    session_id: str
    width: int
    height: int
    preview_width: int
    preview_height: int
    detected_parts: List[str]
    has_landmarks: bool
    analyze_ms: float


class ReferenceUploadResponse(BaseModel):
    has_reference: bool
    detected_parts: List[str]
    analyze_ms: float
