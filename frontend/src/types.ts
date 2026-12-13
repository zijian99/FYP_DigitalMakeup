export type LipFinish = 'matte' | 'satin' | 'glossy'
export type HairStyle = 'solid' | 'ombre'
export type TransferPart = 'lips' | 'hair' | 'skin' | 'brows' | 'blush'
export type TransferMethod = 'mkl' | 'lab_reinhard'
export type BgMode = 'none' | 'bokeh' | 'desaturate' | 'solid'
export type ColorPreset =
  | 'none'
  | 'warm_golden'
  | 'cool_editorial'
  | 'film_matte'
  | 'rose_glow'
  | 'bw_portrait'

export interface BlemishSpot {
  x: number
  y: number
  radius: number
}

export interface RenderParams {
  lipstick: {
    enabled: boolean
    color: string
    intensity: number
    finish: LipFinish
  }
  hair: {
    enabled: boolean
    color: string
    secondary_color: string
    intensity: number
    style: HairStyle
  }
  blush: {
    enabled: boolean
    color: string
    intensity: number
  }
  eyeshadow: {
    enabled: boolean
    color: string
    intensity: number
  }
  eyeliner: {
    enabled: boolean
    color: string
    intensity: number
  }
  brows: {
    enabled: boolean
    color: string
    intensity: number
  }
  eye_color: {
    enabled: boolean
    color: string
    intensity: number
  }
  retouch: {
    skin_smooth: number
    preserve_texture: number
    teeth_whiten: number
    undereye_brighten: number
    eye_brighten: number
  }
  blemishes: BlemishSpot[]
  reference_transfer: {
    enabled: boolean
    parts: TransferPart[]
    intensity: number
    method: TransferMethod
    grade_enabled: boolean
    grade_intensity: number
  }
  studio: {
    bg_mode: BgMode
    bg_blur: number
    bg_color: string
    exposure: number
    contrast: number
    warmth: number
    saturation: number
    auto_enhance: number
    preset: ColorPreset
    preset_intensity: number
  }
  export_format?: 'png' | 'jpeg'
}

export interface SessionInfo {
  session_id: string
  width: number
  height: number
  preview_width: number
  preview_height: number
  detected_parts: string[]
  has_landmarks: boolean
  analyze_ms: number
}

export interface SampleItem {
  id: string
  label: string
  role: 'portrait' | 'reference'
}

export interface LookPresetItem {
  label: string
  description: string
  config: Record<string, unknown>
}

export interface PresetsResponse {
  presets: Record<string, LookPresetItem>
  samples: SampleItem[]
}

export function createDefaultParams(): RenderParams {
  return {
    lipstick: { enabled: false, color: '#B31B2C', intensity: 0.65, finish: 'satin' },
    hair: { enabled: false, color: '#8C3B2B', secondary_color: '#C46B8E', intensity: 0.60, style: 'solid' },
    blush: { enabled: false, color: '#E28A8A', intensity: 0.35 },
    eyeshadow: { enabled: false, color: '#7A5448', intensity: 0.40 },
    eyeliner: { enabled: false, color: '#1C1917', intensity: 0.55 },
    brows: { enabled: false, color: '#3D2B24', intensity: 0.35 },
    eye_color: { enabled: false, color: '#2E8B75', intensity: 0.55 },
    retouch: {
      skin_smooth: 0,
      preserve_texture: 0.62,
      teeth_whiten: 0,
      undereye_brighten: 0,
      eye_brighten: 0,
    },
    blemishes: [],
    reference_transfer: {
      enabled: false,
      parts: ['lips'],
      intensity: 0.80,
      method: 'mkl',
      grade_enabled: false,
      grade_intensity: 0.45,
    },
    studio: {
      bg_mode: 'none',
      bg_blur: 0.50,
      bg_color: '#E8E2DA',
      exposure: 0,
      contrast: 0,
      warmth: 0,
      saturation: 0,
      auto_enhance: 0,
      preset: 'none',
      preset_intensity: 0.65,
    },
  }
}
