<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import {
  apiUrl,
  clearReferencePhoto,
  exportFullResImage,
  fetchPresets,
  loadSamplePortrait,
  loadSampleReference,
  renderPreviewImage,
  uploadPortrait,
  uploadReferencePhoto,
} from './api'
import CompareCanvas from './components/CompareCanvas.vue'
import SliderControl from './components/SliderControl.vue'
import SwatchPicker from './components/SwatchPicker.vue'
import {
  createDefaultParams,
  type BlemishSpot,
  type ColorPreset,
  type LookPresetItem,
  type RenderParams,
  type SampleItem,
  type SessionInfo,
  type TransferPart,
} from './types'

type InspectorTab = 'presets' | 'makeup' | 'retouch' | 'transfer' | 'studio'

const LIP_SWATCHES = [
  { name: 'Velvet Crimson', hex: '#B31B2C' },
  { name: 'Rosewood', hex: '#B85B68' },
  { name: 'Dusty Pink', hex: '#C96A72' },
  { name: 'Terracotta', hex: '#A64B3C' },
  { name: 'Berry Plum', hex: '#7D2948' },
  { name: 'Soft Nude', hex: '#C58A7B' },
  { name: 'Coral Crush', hex: '#D9534F' },
]

const HAIR_SWATCHES = [
  { name: 'Warm Copper', hex: '#9E4624' },
  { name: 'Sakura Rose', hex: '#C97092' },
  { name: 'Violet Mist', hex: '#6F58A8' },
  { name: 'Honey Blonde', hex: '#C89B5B' },
  { name: 'Silver Ash', hex: '#9EA6B8' },
  { name: 'Midnight Blue', hex: '#2B3E6B' },
  { name: 'Espresso', hex: '#2B211E' },
]

const BLUSH_SWATCHES = [
  { name: 'Soft Peach', hex: '#E4937A' },
  { name: 'Rose Petal', hex: '#E28A8A' },
  { name: 'Berry Flush', hex: '#C45D76' },
  { name: 'Sunlit Coral', hex: '#DC7363' },
  { name: 'Terracotta', hex: '#C2745A' },
]

const SHADOW_SWATCHES = [
  { name: 'Warm Taupe', hex: '#7A5448' },
  { name: 'Bronze', hex: '#8C5239' },
  { name: 'Smoky Plum', hex: '#6B425E' },
  { name: 'Champagne', hex: '#B89678' },
  { name: 'Charcoal', hex: '#3A3A40' },
]

const LINER_SWATCHES = [
  { name: 'Jet Black', hex: '#1C1917' },
  { name: 'Dark Espresso', hex: '#3D2922' },
  { name: 'Slate Navy', hex: '#27344A' },
]

const BROW_SWATCHES = [
  { name: 'Soft Brown', hex: '#5A4336' },
  { name: 'Dark Espresso', hex: '#352620' },
  { name: 'Ash Taupe', hex: '#635A52' },
  { name: 'Auburn', hex: '#753E2C' },
]

const EYE_SWATCHES = [
  { name: 'Emerald', hex: '#2E8B75' },
  { name: 'Ocean Blue', hex: '#3B78A8' },
  { name: 'Warm Amber', hex: '#A6722E' },
  { name: 'Amethyst', hex: '#7B59B5' },
  { name: 'Crimson Ruby', hex: '#A83246' },
]

const BACKDROP_SWATCHES = [
  { name: 'Obsidian', hex: '#171922' },
  { name: 'Warm Sand', hex: '#E8E2DA' },
  { name: 'Studio Gray', hex: '#C9CDD4' },
  { name: 'Soft Blush', hex: '#EBD6D9' },
  { name: 'Mist Blue', hex: '#CAD8E8' },
]

const PRESET_SWATCH_CHIPS: Record<string, string[]> = {
  natural_dewy: ['#C96A72', '#E28A8A', '#F3D2D8'],
  classic_red: ['#B31B2C', '#7A5448', '#1A1615'],
  copper_autumn: ['#9E4624', '#A64B3C', '#D69A5E'],
  rose_ombre: ['#3B2834', '#C46B8E', '#9E3656'],
  clean_headshot: ['#E8E2DA', '#9EB4CC', '#F4F6FB'],
}

const COLOR_PRESETS: { id: ColorPreset; label: string; dot: string }[] = [
  { id: 'none', label: 'Original', dot: '#6e768b' },
  { id: 'warm_golden', label: 'Warm Golden', dot: '#e3a558' },
  { id: 'cool_editorial', label: 'Cool Editorial', dot: '#6ea2d8' },
  { id: 'film_matte', label: 'Film Matte', dot: '#b69c84' },
  { id: 'rose_glow', label: 'Rose Glow', dot: '#e88aa5' },
  { id: 'bw_portrait', label: 'Monochrome', dot: '#d0d4dc' },
]

const TRANSFER_PARTS: { id: TransferPart; label: string }[] = [
  { id: 'lips', label: 'Lips' },
  { id: 'hair', label: 'Hair' },
  { id: 'skin', label: 'Skin Tone' },
  { id: 'brows', label: 'Brows' },
  { id: 'blush', label: 'Cheeks' },
]

const activeTab = ref<InspectorTab>('presets')
const presetsMap = ref<Record<string, LookPresetItem>>({})
const samples = ref<SampleItem[]>([])

const session = ref<SessionInfo | null>(null)
const activeSampleId = ref<string | null>(null)
const params = reactive<RenderParams>(createDefaultParams())
const exportFormat = ref<'png' | 'jpeg'>('png')

const originalUrl = ref('')
const maskUrl = ref('')
const renderedUrl = ref('')
const referencePreviewUrl = ref('')
const referenceParts = ref<string[]>([])

const compareSplit = ref(true)
const holdOriginal = ref(false)
const showMask = ref(false)
const spotHealActive = ref(false)
const spotRadius = ref(0.016)
const galleryOpen = ref(false)

const loadingSession = ref(false)
const loadingReference = ref(false)
const rendering = ref(false)
const exporting = ref(false)
const lastRenderMs = ref<number | null>(null)
const errorBanner = ref('')
const dragOver = ref(false)
const activePresetKey = ref<string | null>(null)

const MAX_FILE_BYTES = 15 * 1024 * 1024
let renderTimer: ReturnType<typeof setTimeout> | null = null
let activeAbort: AbortController | null = null
let sessionAbort: AbortController | null = null
let refAbort: AbortController | null = null
let renderSeq = 0
let sessionSeq = 0
let refSeq = 0
let suppressWatch = false
let renderInFlight = false
let renderDirty = false
const exportRevokeTimers: ReturnType<typeof setTimeout>[] = []

const hasReference = computed(() => Boolean(referencePreviewUrl.value))

const activeLayerCount = computed(() => {
  let count = 0
  if (params.lipstick.enabled) count++
  if (params.hair.enabled) count++
  if (params.blush.enabled) count++
  if (params.eyeshadow.enabled) count++
  if (params.eyeliner.enabled) count++
  if (params.brows.enabled) count++
  if (params.eye_color.enabled) count++
  if (params.retouch.skin_smooth > 0) count++
  if (params.retouch.teeth_whiten > 0) count++
  if (params.retouch.undereye_brighten > 0) count++
  if (params.retouch.eye_brighten > 0) count++
  if (params.blemishes.length > 0) count++
  if (params.reference_transfer.enabled && hasReference.value) count++
  if (params.reference_transfer.grade_enabled && hasReference.value) count++
  if (params.studio.bg_mode !== 'none') count++
  if (
    params.studio.preset !== 'none' ||
    params.studio.auto_enhance > 0 ||
    params.studio.exposure !== 0 ||
    params.studio.contrast !== 0 ||
    params.studio.warmth !== 0 ||
    params.studio.saturation !== 0
  ) {
    count++
  }
  return count
})

function isAbortError(err: unknown): boolean {
  return (err instanceof DOMException || err instanceof Error) && err.name === 'AbortError'
}

function validateImageFile(file: File): string | null {
  if (file.type && !file.type.startsWith('image/')) {
    return 'Please select a valid image file (JPG, PNG, or WebP).'
  }
  if (file.size <= 0 || file.size > MAX_FILE_BYTES) {
    return 'Image must be non-empty and under 15 MB.'
  }
  return null
}

function revokeUrl(url: string) {
  if (url && url.startsWith('blob:')) {
    URL.revokeObjectURL(url)
  }
}

function setError(err: unknown) {
  const msg = err instanceof Error ? err.message : 'Unexpected error occurred'
  errorBanner.value = msg
  console.error('[Studio]', err)
}

function cancelPendingRender() {
  if (renderTimer) {
    clearTimeout(renderTimer)
    renderTimer = null
  }
  if (activeAbort) {
    activeAbort.abort()
    activeAbort = null
  }
  renderSeq++
  renderInFlight = false
  renderDirty = false
  rendering.value = false
}

function closeSession() {
  cancelPendingRender()
  sessionAbort?.abort()
  refAbort?.abort()
  sessionSeq++
  refSeq++
  loadingSession.value = false
  loadingReference.value = false
  revokeUrl(renderedUrl.value)
  revokeUrl(referencePreviewUrl.value)
  session.value = null
  activeSampleId.value = null
  originalUrl.value = ''
  maskUrl.value = ''
  renderedUrl.value = ''
  referencePreviewUrl.value = ''
  referenceParts.value = []
  lastRenderMs.value = null
  holdOriginal.value = false
  showMask.value = false
  spotHealActive.value = false
  galleryOpen.value = false
  activePresetKey.value = null
  errorBanner.value = ''
}

function resetParams(triggerImmediate = false) {
  suppressWatch = true
  Object.assign(params, createDefaultParams())
  activePresetKey.value = null
  queueMicrotask(() => {
    suppressWatch = false
    if (triggerImmediate && session.value) {
      void triggerRenderNow()
    }
  })
}

function applyLookPreset(key: string) {
  const item = presetsMap.value[key]
  if (!item || !item.config || typeof item.config !== 'object') return
  const base = createDefaultParams()
  const cfg = item.config as Record<string, unknown>

  const assignSection = <K extends keyof RenderParams>(k: K) => {
    const val = cfg[k]
    if (val && typeof val === 'object' && !Array.isArray(val)) {
      Object.assign(base[k] as Record<string, unknown>, val)
    }
  }

  assignSection('lipstick')
  assignSection('hair')
  assignSection('blush')
  assignSection('eyeshadow')
  assignSection('eyeliner')
  assignSection('brows')
  assignSection('eye_color')
  assignSection('retouch')
  assignSection('studio')

  base.blemishes = [...params.blemishes]
  base.reference_transfer = {
    ...params.reference_transfer,
    parts: [...params.reference_transfer.parts],
  }

  suppressWatch = true
  Object.assign(params, base)
  activePresetKey.value = key
  queueMicrotask(() => {
    suppressWatch = false
    if (session.value) void triggerRenderNow()
  })
}

async function initSession(info: SessionInfo, sampleId: string | null = null) {
  cancelPendingRender()
  refAbort?.abort()
  refSeq++
  loadingReference.value = false

  revokeUrl(renderedUrl.value)
  revokeUrl(referencePreviewUrl.value)
  renderedUrl.value = ''
  referencePreviewUrl.value = ''
  referenceParts.value = []
  lastRenderMs.value = null
  holdOriginal.value = false
  showMask.value = false
  spotHealActive.value = false
  galleryOpen.value = false

  suppressWatch = true
  Object.assign(params, createDefaultParams())
  activePresetKey.value = null

  session.value = {
    ...info,
    detected_parts: info.detected_parts ?? [],
  }
  activeSampleId.value = sampleId

  const sid = encodeURIComponent(info.session_id)
  originalUrl.value = apiUrl(`/api/sessions/${sid}/original`)
  maskUrl.value = apiUrl(`/api/sessions/${sid}/masks`)

  queueMicrotask(() => {
    suppressWatch = false
  })
  await triggerRenderNow()
}

async function handlePortraitFile(file: File) {
  const validationErr = validateImageFile(file)
  if (validationErr) {
    errorBanner.value = validationErr
    return
  }
  const currentSeq = ++sessionSeq
  sessionAbort?.abort()
  sessionAbort = new AbortController()
  errorBanner.value = ''
  loadingSession.value = true
  try {
    const info = await uploadPortrait(file, sessionAbort.signal)
    if (currentSeq !== sessionSeq) return
    await initSession(info, null)
  } catch (err) {
    if (isAbortError(err)) return
    if (currentSeq === sessionSeq) setError(err)
  } finally {
    if (currentSeq === sessionSeq) loadingSession.value = false
  }
}

async function handleSelectSample(sampleId: string) {
  const currentSeq = ++sessionSeq
  sessionAbort?.abort()
  sessionAbort = new AbortController()
  errorBanner.value = ''
  loadingSession.value = true
  try {
    const info = await loadSamplePortrait(sampleId, sessionAbort.signal)
    if (currentSeq !== sessionSeq) return
    await initSession(info, sampleId)
  } catch (err) {
    if (isAbortError(err)) return
    if (currentSeq === sessionSeq) setError(err)
  } finally {
    if (currentSeq === sessionSeq) loadingSession.value = false
  }
}

function onPortraitInputChange(event: Event) {
  const input = event.target as HTMLInputElement | null
  const file = input?.files?.[0]
  if (file) {
    void handlePortraitFile(file)
    if (input) input.value = ''
  }
}

function onDragLeave(event: DragEvent) {
  const container = event.currentTarget as HTMLElement | null
  const nextTarget = event.relatedTarget as Node | null
  if (!container || !nextTarget || !container.contains(nextTarget)) {
    dragOver.value = false
  }
}

function onDropPortrait(event: DragEvent) {
  dragOver.value = false
  if (loadingSession.value) return
  const file = event.dataTransfer?.files?.[0]
  if (file) {
    void handlePortraitFile(file)
  }
}

async function handleReferenceFile(file: File) {
  const targetSessionId = session.value?.session_id
  if (!targetSessionId) return
  const validationErr = validateImageFile(file)
  if (validationErr) {
    errorBanner.value = validationErr
    return
  }
  const currentSeq = ++refSeq
  refAbort?.abort()
  refAbort = new AbortController()
  errorBanner.value = ''
  loadingReference.value = true
  try {
    const res = await uploadReferencePhoto(targetSessionId, file, refAbort.signal)
    if (currentSeq !== refSeq || session.value?.session_id !== targetSessionId) return
    const nextPreview = URL.createObjectURL(file)
    revokeUrl(referencePreviewUrl.value)
    referencePreviewUrl.value = nextPreview
    referenceParts.value = res.detected_parts ?? []
    params.reference_transfer.enabled = true
  } catch (err) {
    if (isAbortError(err)) return
    if (currentSeq === refSeq && session.value?.session_id === targetSessionId) setError(err)
  } finally {
    if (currentSeq === refSeq) loadingReference.value = false
  }
}

async function handleSampleReference(sampleId: string) {
  const targetSessionId = session.value?.session_id
  if (!targetSessionId) return
  const currentSeq = ++refSeq
  refAbort?.abort()
  refAbort = new AbortController()
  errorBanner.value = ''
  loadingReference.value = true
  try {
    const res = await loadSampleReference(targetSessionId, sampleId, refAbort.signal)
    if (currentSeq !== refSeq || session.value?.session_id !== targetSessionId) return
    revokeUrl(referencePreviewUrl.value)
    referencePreviewUrl.value = apiUrl(`/api/samples/${encodeURIComponent(sampleId)}/thumb`)
    referenceParts.value = res.detected_parts ?? []
    params.reference_transfer.enabled = true
  } catch (err) {
    if (isAbortError(err)) return
    if (currentSeq === refSeq && session.value?.session_id === targetSessionId) setError(err)
  } finally {
    if (currentSeq === refSeq) loadingReference.value = false
  }
}

async function handleRemoveReference() {
  const targetSessionId = session.value?.session_id
  if (!targetSessionId) return
  const currentSeq = ++refSeq
  refAbort?.abort()
  try {
    await clearReferencePhoto(targetSessionId)
    if (currentSeq !== refSeq || session.value?.session_id !== targetSessionId) return
    revokeUrl(referencePreviewUrl.value)
    referencePreviewUrl.value = ''
    referenceParts.value = []
    params.reference_transfer.enabled = false
    params.reference_transfer.grade_enabled = false
  } catch (err) {
    if (currentSeq === refSeq && session.value?.session_id === targetSessionId) setError(err)
  }
}

function onReferenceInputChange(event: Event) {
  const input = event.target as HTMLInputElement | null
  const file = input?.files?.[0]
  if (file) {
    void handleReferenceFile(file)
    if (input) input.value = ''
  }
}

function toggleTransferPart(part: TransferPart) {
  const idx = params.reference_transfer.parts.indexOf(part)
  if (idx >= 0) {
    params.reference_transfer.parts.splice(idx, 1)
  } else {
    params.reference_transfer.parts.push(part)
  }
}

function handleToggleSplit() {
  if (showMask.value || spotHealActive.value) {
    compareSplit.value = true
    showMask.value = false
    spotHealActive.value = false
  } else {
    compareSplit.value = !compareSplit.value
  }
}

function addBlemishSpot(spot: BlemishSpot) {
  params.blemishes.push(spot)
}

function undoLastSpot() {
  params.blemishes.pop()
}

function clearAllSpots() {
  params.blemishes.splice(0, params.blemishes.length)
}

async function triggerRenderNow() {
  if (!session.value) return
  if (renderTimer) {
    clearTimeout(renderTimer)
    renderTimer = null
  }
  // 已有渲染在途时不中止服务端计算，只置脏位等当前帧返回后合并补发一次，避免低配云端并发堆积 OOM
  if (renderInFlight) {
    renderDirty = true
    return
  }

  const targetSessionId = session.value.session_id
  const currentSeq = ++renderSeq
  activeAbort = new AbortController()
  renderInFlight = true
  renderDirty = false
  rendering.value = true

  try {
    const { blob, renderMs } = await renderPreviewImage(targetSessionId, params, activeAbort.signal)
    if (currentSeq !== renderSeq || session.value?.session_id !== targetSessionId) return
    const nextUrl = URL.createObjectURL(blob)
    const prevUrl = renderedUrl.value
    renderedUrl.value = nextUrl
    revokeUrl(prevUrl)
    lastRenderMs.value = renderMs
    errorBanner.value = ''
  } catch (err) {
    if (isAbortError(err)) return
    if (currentSeq === renderSeq && session.value?.session_id === targetSessionId) {
      const msg = err instanceof Error ? err.message : ''
      // 免费云端休眠重启导致会话失效时，若是示例图则自动静默重建会话
      if (msg.includes('Session not found') && activeSampleId.value) {
        const sampleToRestore = activeSampleId.value
        renderInFlight = false
        renderDirty = false
        rendering.value = false
        await handleSelectSample(sampleToRestore)
        return
      }
      setError(err)
    }
  } finally {
    if (currentSeq === renderSeq) {
      renderInFlight = false
      if (renderDirty && session.value?.session_id === targetSessionId) {
        renderDirty = false
        void triggerRenderNow()
      } else {
        rendering.value = false
      }
    }
  }
}

function scheduleRender() {
  if (!session.value) return
  if (renderInFlight) {
    renderDirty = true
    return
  }
  if (renderTimer) clearTimeout(renderTimer)
  renderTimer = setTimeout(() => {
    renderTimer = null
    void triggerRenderNow()
  }, 180)
}

async function handleExport() {
  if (!session.value || exporting.value) return
  exporting.value = true
  errorBanner.value = ''
  try {
    const fmt = exportFormat.value
    const blob = await exportFullResImage(session.value.session_id, params, fmt)
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `lumina-portrait.${fmt === 'png' ? 'png' : 'jpg'}`
    document.body.appendChild(a)
    a.click()
    a.remove()
    // 延迟回收下载 Blob URL，避免 Safari / Firefox 大图下载被中断
    const timer = setTimeout(() => URL.revokeObjectURL(url), 10_000)
    exportRevokeTimers.push(timer)
  } catch (err) {
    setError(err)
  } finally {
    exporting.value = false
  }
}

watch(
  params,
  () => {
    if (suppressWatch) return
    activePresetKey.value = null
    scheduleRender()
  },
  { deep: true },
)

onMounted(async () => {
  try {
    const data = await fetchPresets()
    presetsMap.value = data.presets ?? {}
    samples.value = data.samples ?? []
  } catch (err) {
    setError(err)
  }
})

onBeforeUnmount(() => {
  cancelPendingRender()
  sessionAbort?.abort()
  refAbort?.abort()
  for (const t of exportRevokeTimers) clearTimeout(t)
  revokeUrl(renderedUrl.value)
  revokeUrl(referencePreviewUrl.value)
})
</script>

<template>
  <div class="studio-shell">
    <!-- 顶部极简导航栏 -->
    <header class="topbar">
      <button type="button" class="brand-btn" aria-label="Back to studio gallery" @click="closeSession">
        <span class="brand-mark">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
            <path d="M12 2L14.8 9.2L22 12L14.8 14.8L12 22L9.2 14.8L2 12L9.2 9.2L12 2Z" />
          </svg>
        </span>
        <span class="brand-name">Lumina</span>
        <span class="brand-pill">Atelier</span>
      </button>

      <div v-if="session" class="session-meta">
        <span>{{ session.width }} × {{ session.height }}</span>
        <span class="meta-dot">•</span>
        <span>{{ session.detected_parts.length }} face regions</span>
        <span v-if="!session.has_landmarks" class="meta-warn">No 3D landmarks</span>
      </div>

      <div class="topbar-right">
        <button
          v-if="session && samples.length > 0"
          type="button"
          class="ghost-btn"
          :class="{ active: galleryOpen }"
          @click="galleryOpen = !galleryOpen"
        >
          Samples
        </button>

        <label class="ghost-btn upload-trigger" :class="{ disabled: loadingSession }">
          <span>{{ session ? 'Upload New' : 'Upload Portrait' }}</span>
          <input type="file" accept="image/*" :disabled="loadingSession" @change="onPortraitInputChange" />
        </label>

        <button v-if="session" type="button" class="ghost-btn" :disabled="activeLayerCount === 0" @click="resetParams(true)">
          Reset<span v-if="activeLayerCount > 0" class="count-badge">{{ activeLayerCount }}</span>
        </button>

        <div v-if="session" class="export-cluster">
          <select v-model="exportFormat" class="fmt-select" aria-label="Export format">
            <option value="png">PNG</option>
            <option value="jpeg">JPG</option>
          </select>
          <button type="button" class="export-btn" :disabled="exporting" @click="handleExport">
            {{ exporting ? 'Rendering…' : 'Export' }}
          </button>
        </div>
      </div>
    </header>

    <!-- 快捷切换示例悬浮条 -->
    <div v-if="session && galleryOpen" class="sample-drawer">
      <div class="drawer-inner">
        <button
          v-for="s in samples"
          :key="s.id"
          type="button"
          class="drawer-chip"
          :class="{ active: activeSampleId === s.id }"
          :disabled="loadingSession"
          @click="handleSelectSample(s.id)"
        >
          <img :src="apiUrl(`/api/samples/${encodeURIComponent(s.id)}/thumb`)" :alt="s.label" />
          <span>{{ s.label }}</span>
        </button>
      </div>
    </div>

    <div v-if="errorBanner" class="error-strip" role="alert">
      <span>{{ errorBanner }}</span>
      <button type="button" class="dismiss-btn" aria-label="Dismiss error" @click="errorBanner = ''">✕</button>
    </div>

    <!-- 主工作区 -->
    <main class="workspace">
      <!-- 视觉优先的欢迎画廊 -->
      <section
        v-if="!session"
        class="hero-stage"
        :class="{ 'drag-over': dragOver }"
        @dragover.prevent="dragOver = true"
        @dragleave="onDragLeave"
        @drop.prevent="onDropPortrait"
      >
        <div class="hero-aurora hero-aurora-1" />
        <div class="hero-aurora hero-aurora-2" />

        <div class="hero-grid">
          <div class="hero-copy">
            <div class="hero-eyebrow">AI Portrait &amp; Digital Makeup Studio</div>
            <h1 class="hero-title">
              Editorial makeup &amp; retouching,
              <span class="gradient-text">pixel-sharp</span> at native resolution.
            </h1>
            <p class="hero-desc">
              Built on BiSeNet face parsing, 478 MediaPipe 3D landmarks, Guided-Filter strand matting,
              frequency-separation skin polish, and Masked MKL optimal-transport makeup transfer.
              Works seamlessly on real photography and 3D CG anime portraits.
            </p>

            <label class="hero-dropzone">
              <input type="file" accept="image/*" :disabled="loadingSession" @change="onPortraitInputChange" />
              <div class="drop-icon">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="17 8 12 3 7 8" />
                  <line x1="12" y1="3" x2="12" y2="15" />
                </svg>
              </div>
              <div class="drop-text">
                <strong>{{ loadingSession ? 'Analyzing face & landmarks…' : 'Drop a portrait here or click to upload' }}</strong>
                <span>JPG · PNG · WebP · up to 15 MB · lossless full-res export</span>
              </div>
            </label>

            <div class="feature-pills">
              <span>Guided-Filter Hair</span>
              <span>Lab MKL Transfer</span>
              <span>Frequency Separation</span>
              <span>DSLR Bokeh</span>
              <span>Spot Heal</span>
            </div>
          </div>

          <!-- 右侧 2x2 3D 动漫人像精选卡片 -->
          <div class="hero-gallery">
            <div class="gallery-header">
              <span>Try an Anime CG Portrait</span>
              <span class="gallery-sub">1-click studio demo</span>
            </div>
            <div class="gallery-grid">
              <button
                v-for="s in samples"
                :key="s.id"
                type="button"
                class="portrait-tile"
                :disabled="loadingSession"
                @click="handleSelectSample(s.id)"
              >
                <img :src="apiUrl(`/api/samples/${encodeURIComponent(s.id)}/thumb`)" :alt="s.label" />
                <div class="tile-scrim">
                  <span class="tile-role">{{ s.role === 'reference' ? 'Glam Ref' : 'Portrait' }}</span>
                  <div class="tile-label">{{ s.label }}</div>
                </div>
              </button>
            </div>
          </div>
        </div>
      </section>

      <!-- 工作室主编辑界面 -->
      <template v-else>
        <section class="canvas-pane">
          <CompareCanvas
            :original-url="originalUrl"
            :rendered-url="renderedUrl"
            :mask-url="maskUrl"
            :show-mask="showMask"
            :compare-split="compareSplit"
            :hold-original="holdOriginal"
            :spot-heal-active="spotHealActive"
            :spot-radius="spotRadius"
            :blemishes="params.blemishes"
            :rendering="rendering"
            :last-render-ms="lastRenderMs"
            @add-spot="addBlemishSpot"
            @toggle-split="handleToggleSplit"
            @set-hold-original="holdOriginal = $event"
            @toggle-mask="showMask = !showMask; if (showMask) spotHealActive = false"
            @toggle-spot-heal="spotHealActive = !spotHealActive; if (spotHealActive) { showMask = false; activeTab = 'retouch' }"
            @image-error="errorBanner = 'Failed to load portrait preview. Your session may have expired — please re-upload.'"
          />
        </section>

        <!-- 右侧：参数面板 + 垂直图标轨道 -->
        <aside class="inspector-wrap">
          <div class="inspector-panel">
            <div class="panel-header">
              <h2>
                {{
                  activeTab === 'presets'
                    ? 'Curated Looks'
                    : activeTab === 'makeup'
                      ? 'Makeup Studio'
                      : activeTab === 'retouch'
                        ? 'Portrait Retouch'
                        : activeTab === 'transfer'
                          ? 'Makeup Transfer'
                          : 'Studio & Grade'
                }}
              </h2>
            </div>

            <div class="panel-scroll">
              <!-- TAB 1: LOOKS -->
              <div v-if="activeTab === 'presets'" class="tab-stack">
                <p class="section-hint">One-click editorial presets. Fine-tune any individual layer afterward.</p>
                <button
                  v-for="(preset, key) in presetsMap"
                  :key="key"
                  type="button"
                  class="look-card"
                  :class="{ active: activePresetKey === key }"
                  @click="applyLookPreset(String(key))"
                >
                  <div class="look-top">
                    <span class="look-name">{{ preset.label }}</span>
                    <span class="look-chips">
                      <span
                        v-for="hex in (PRESET_SWATCH_CHIPS[String(key)] ?? ['#f26d95', '#a875ff'])"
                        :key="hex"
                        class="look-chip"
                        :style="{ backgroundColor: hex }"
                      />
                    </span>
                  </div>
                  <div class="look-desc">{{ preset.description }}</div>
                </button>
              </div>

              <!-- TAB 2: MAKEUP -->
              <div v-if="activeTab === 'makeup'" class="tab-stack">
                <!-- Lipstick -->
                <div class="glass-card" :class="{ enabled: params.lipstick.enabled }">
                  <div class="card-head">
                    <span class="card-title">Lipstick</span>
                    <label class="switch">
                      <input v-model="params.lipstick.enabled" type="checkbox" />
                      <span class="switch-track" />
                    </label>
                  </div>
                  <div class="seg-row">
                    <button
                      v-for="f in (['matte', 'satin', 'glossy'] as const)"
                      :key="f"
                      type="button"
                      class="seg-btn"
                      :class="{ active: params.lipstick.finish === f }"
                      @click="params.lipstick.finish = f; params.lipstick.enabled = true"
                    >
                      {{ f }}
                    </button>
                  </div>
                  <SwatchPicker
                    v-model="params.lipstick.color"
                    :swatches="LIP_SWATCHES"
                    @update:model-value="params.lipstick.enabled = true"
                  />
                  <SliderControl
                    label="Intensity"
                    v-model="params.lipstick.intensity"
                    @update:model-value="(v) => { if (v > 0) params.lipstick.enabled = true }"
                  />
                </div>

                <!-- Hair Dye -->
                <div class="glass-card" :class="{ enabled: params.hair.enabled }">
                  <div class="card-head">
                    <span class="card-title">Hair Color</span>
                    <label class="switch">
                      <input v-model="params.hair.enabled" type="checkbox" />
                      <span class="switch-track" />
                    </label>
                  </div>
                  <div class="seg-row">
                    <button
                      type="button"
                      class="seg-btn"
                      :class="{ active: params.hair.style === 'solid' }"
                      @click="params.hair.style = 'solid'; params.hair.enabled = true"
                    >
                      Solid Dye
                    </button>
                    <button
                      type="button"
                      class="seg-btn"
                      :class="{ active: params.hair.style === 'ombre' }"
                      @click="params.hair.style = 'ombre'; params.hair.enabled = true"
                    >
                      Ombre Fade
                    </button>
                  </div>
                  <div class="micro-label">{{ params.hair.style === 'ombre' ? 'Root Shade' : 'Shade' }}</div>
                  <SwatchPicker
                    v-model="params.hair.color"
                    :swatches="HAIR_SWATCHES"
                    @update:model-value="params.hair.enabled = true"
                  />
                  <template v-if="params.hair.style === 'ombre'">
                    <div class="micro-label">Tip Gradient</div>
                    <SwatchPicker
                      v-model="params.hair.secondary_color"
                      :swatches="HAIR_SWATCHES"
                      @update:model-value="params.hair.enabled = true"
                    />
                  </template>
                  <SliderControl
                    label="Intensity"
                    v-model="params.hair.intensity"
                    @update:model-value="(v) => { if (v > 0) params.hair.enabled = true }"
                  />
                </div>

                <!-- Eye Color -->
                <div class="glass-card" :class="{ enabled: params.eye_color.enabled }">
                  <div class="card-head">
                    <span class="card-title">Eye Color (Contacts)</span>
                    <label class="switch">
                      <input v-model="params.eye_color.enabled" type="checkbox" />
                      <span class="switch-track" />
                    </label>
                  </div>
                  <SwatchPicker
                    v-model="params.eye_color.color"
                    :swatches="EYE_SWATCHES"
                    @update:model-value="params.eye_color.enabled = true"
                  />
                  <SliderControl
                    label="Intensity"
                    v-model="params.eye_color.intensity"
                    @update:model-value="(v) => { if (v > 0) params.eye_color.enabled = true }"
                  />
                </div>

                <!-- Cheek Blush -->
                <div class="glass-card" :class="{ enabled: params.blush.enabled }">
                  <div class="card-head">
                    <span class="card-title">Cheek Blush</span>
                    <label class="switch">
                      <input v-model="params.blush.enabled" type="checkbox" />
                      <span class="switch-track" />
                    </label>
                  </div>
                  <SwatchPicker
                    v-model="params.blush.color"
                    :swatches="BLUSH_SWATCHES"
                    @update:model-value="params.blush.enabled = true"
                  />
                  <SliderControl
                    label="Intensity"
                    v-model="params.blush.intensity"
                    @update:model-value="(v) => { if (v > 0) params.blush.enabled = true }"
                  />
                </div>

                <!-- Eyeshadow -->
                <div class="glass-card" :class="{ enabled: params.eyeshadow.enabled }">
                  <div class="card-head">
                    <span class="card-title">Eyeshadow</span>
                    <label class="switch">
                      <input v-model="params.eyeshadow.enabled" type="checkbox" />
                      <span class="switch-track" />
                    </label>
                  </div>
                  <SwatchPicker
                    v-model="params.eyeshadow.color"
                    :swatches="SHADOW_SWATCHES"
                    @update:model-value="params.eyeshadow.enabled = true"
                  />
                  <SliderControl
                    label="Intensity"
                    v-model="params.eyeshadow.intensity"
                    @update:model-value="(v) => { if (v > 0) params.eyeshadow.enabled = true }"
                  />
                </div>

                <!-- Eyeliner -->
                <div class="glass-card" :class="{ enabled: params.eyeliner.enabled }">
                  <div class="card-head">
                    <span class="card-title">Eyeliner</span>
                    <label class="switch">
                      <input v-model="params.eyeliner.enabled" type="checkbox" />
                      <span class="switch-track" />
                    </label>
                  </div>
                  <SwatchPicker
                    v-model="params.eyeliner.color"
                    :swatches="LINER_SWATCHES"
                    @update:model-value="params.eyeliner.enabled = true"
                  />
                  <SliderControl
                    label="Intensity"
                    v-model="params.eyeliner.intensity"
                    @update:model-value="(v) => { if (v > 0) params.eyeliner.enabled = true }"
                  />
                </div>

                <!-- Eyebrow Tint -->
                <div class="glass-card" :class="{ enabled: params.brows.enabled }">
                  <div class="card-head">
                    <span class="card-title">Eyebrow Tint</span>
                    <label class="switch">
                      <input v-model="params.brows.enabled" type="checkbox" />
                      <span class="switch-track" />
                    </label>
                  </div>
                  <SwatchPicker
                    v-model="params.brows.color"
                    :swatches="BROW_SWATCHES"
                    @update:model-value="params.brows.enabled = true"
                  />
                  <SliderControl
                    label="Intensity"
                    v-model="params.brows.intensity"
                    @update:model-value="(v) => { if (v > 0) params.brows.enabled = true }"
                  />
                </div>
              </div>

              <!-- TAB 3: RETOUCH -->
              <div v-if="activeTab === 'retouch'" class="tab-stack">
                <div class="glass-card">
                  <div class="card-title">Frequency-Separation Skin</div>
                  <SliderControl label="Skin Polish" v-model="params.retouch.skin_smooth" />
                  <SliderControl label="Pore Texture Keep" v-model="params.retouch.preserve_texture" />
                </div>

                <div class="glass-card">
                  <div class="card-title">Eyes &amp; Smile</div>
                  <SliderControl label="Under-Eye Brighten" v-model="params.retouch.undereye_brighten" />
                  <SliderControl label="Eye Clarity &amp; Sclera" v-model="params.retouch.eye_brighten" />
                  <SliderControl label="Teeth Whitening" v-model="params.retouch.teeth_whiten" />
                </div>

                <div class="glass-card" :class="{ enabled: spotHealActive }">
                  <div class="card-head">
                    <span class="card-title">Spot Blemish Heal</span>
                    <button
                      type="button"
                      class="pill-toggle"
                      :class="{ active: spotHealActive }"
                      @click="spotHealActive = !spotHealActive; if (spotHealActive) showMask = false"
                    >
                      {{ spotHealActive ? 'Click Photo' : 'Activate' }}
                    </button>
                  </div>
                  <p class="section-hint">Click directly on marks or blemishes on the canvas to seamlessly heal them.</p>
                  <SliderControl
                    label="Brush Size"
                    v-model="spotRadius"
                    :min="0.006"
                    :max="0.045"
                    :step="0.002"
                    :display-scale="100"
                    suffix="%"
                  />
                  <div class="row-actions">
                    <button type="button" class="soft-btn" :disabled="params.blemishes.length === 0" @click="undoLastSpot">
                      Undo Last
                    </button>
                    <button type="button" class="soft-btn" :disabled="params.blemishes.length === 0" @click="clearAllSpots">
                      Clear ({{ params.blemishes.length }})
                    </button>
                  </div>
                </div>
              </div>

              <!-- TAB 4: REFERENCE TRANSFER -->
              <div v-if="activeTab === 'transfer'" class="tab-stack">
                <div class="glass-card">
                  <div class="card-title">Reference Makeup Source</div>
                  <p class="section-hint">
                    Pick a reference portrait to transfer lip, hair, skin, or cheek palettes using Masked MKL Optimal Transport.
                  </p>

                  <div v-if="hasReference" class="ref-active-card">
                    <img :src="referencePreviewUrl" alt="Reference look" />
                    <div class="ref-info">
                      <div class="ref-title">Reference Loaded</div>
                      <div class="ref-parts">{{ referenceParts.join(' · ') }}</div>
                      <button type="button" class="remove-link" @click="handleRemoveReference">Remove</button>
                    </div>
                  </div>

                  <label class="soft-btn full-btn upload-trigger" :class="{ disabled: loadingReference }">
                    <span>{{ loadingReference ? 'Analyzing reference…' : (hasReference ? 'Upload Another Reference' : 'Upload Reference Photo') }}</span>
                    <input type="file" accept="image/*" :disabled="loadingReference" @change="onReferenceInputChange" />
                  </label>

                  <div v-if="samples.length > 0" class="micro-label">Quick Anime References</div>
                  <div v-if="samples.length > 0" class="ref-thumb-grid">
                    <button
                      v-for="s in samples"
                      :key="s.id"
                      type="button"
                      class="ref-thumb-btn"
                      :disabled="loadingReference"
                      @click="handleSampleReference(s.id)"
                    >
                      <img :src="apiUrl(`/api/samples/${encodeURIComponent(s.id)}/thumb`)" :alt="s.label" />
                      <span>{{ s.label.split('·')[0].trim() }}</span>
                    </button>
                  </div>
                </div>

                <div v-if="hasReference" class="glass-card" :class="{ enabled: params.reference_transfer.enabled }">
                  <div class="card-head">
                    <span class="card-title">Facial Region Transfer</span>
                    <label class="switch">
                      <input v-model="params.reference_transfer.enabled" type="checkbox" />
                      <span class="switch-track" />
                    </label>
                  </div>

                  <div class="chip-wrap">
                    <button
                      v-for="p in TRANSFER_PARTS"
                      :key="p.id"
                      type="button"
                      class="chip-btn"
                      :class="{ active: params.reference_transfer.parts.includes(p.id) }"
                      @click="toggleTransferPart(p.id)"
                    >
                      {{ p.label }}
                    </button>
                  </div>

                  <div class="micro-label">Transfer Math</div>
                  <div class="seg-row">
                    <button
                      type="button"
                      class="seg-btn"
                      :class="{ active: params.reference_transfer.method === 'mkl' }"
                      @click="params.reference_transfer.method = 'mkl'"
                    >
                      MKL Optimal
                    </button>
                    <button
                      type="button"
                      class="seg-btn"
                      :class="{ active: params.reference_transfer.method === 'lab_reinhard' }"
                      @click="params.reference_transfer.method = 'lab_reinhard'"
                    >
                      Lab Reinhard
                    </button>
                  </div>

                  <SliderControl label="Transfer Strength" v-model="params.reference_transfer.intensity" />
                </div>

                <div v-if="hasReference" class="glass-card" :class="{ enabled: params.reference_transfer.grade_enabled }">
                  <div class="card-head">
                    <span class="card-title">Full-Frame Mood Grade</span>
                    <label class="switch">
                      <input v-model="params.reference_transfer.grade_enabled" type="checkbox" />
                      <span class="switch-track" />
                    </label>
                  </div>
                  <SliderControl label="Color Match" v-model="params.reference_transfer.grade_intensity" />
                </div>
              </div>

              <!-- TAB 5: STUDIO & LIGHTING -->
              <div v-if="activeTab === 'studio'" class="tab-stack">
                <div class="glass-card">
                  <div class="card-title">Background Studio</div>
                  <div class="bg-mode-grid">
                    <button
                      v-for="m in ([
                        { id: 'none', label: 'Original' },
                        { id: 'bokeh', label: 'DSLR Bokeh' },
                        { id: 'desaturate', label: 'Color Pop' },
                        { id: 'solid', label: 'Backdrop' },
                      ] as const)"
                      :key="m.id"
                      type="button"
                      class="bg-mode-btn"
                      :class="{ active: params.studio.bg_mode === m.id }"
                      @click="params.studio.bg_mode = m.id"
                    >
                      {{ m.label }}
                    </button>
                  </div>

                  <SliderControl
                    v-if="params.studio.bg_mode === 'bokeh' || params.studio.bg_mode === 'desaturate'"
                    :label="params.studio.bg_mode === 'bokeh' ? 'Aperture Blur' : 'Desaturation'"
                    v-model="params.studio.bg_blur"
                  />

                  <template v-if="params.studio.bg_mode === 'solid'">
                    <div class="micro-label">Studio Backdrop</div>
                    <SwatchPicker v-model="params.studio.bg_color" :swatches="BACKDROP_SWATCHES" />
                  </template>
                </div>

                <div class="glass-card">
                  <div class="card-title">Color Grade Mood</div>
                  <div class="chip-wrap">
                    <button
                      v-for="p in COLOR_PRESETS"
                      :key="p.id"
                      type="button"
                      class="chip-btn grade-chip"
                      :class="{ active: params.studio.preset === p.id }"
                      @click="params.studio.preset = p.id"
                    >
                      <span class="grade-dot" :style="{ backgroundColor: p.dot }" />
                      <span>{{ p.label }}</span>
                    </button>
                  </div>
                  <SliderControl
                    v-if="params.studio.preset !== 'none'"
                    label="Grade Intensity"
                    v-model="params.studio.preset_intensity"
                  />
                </div>

                <div class="glass-card">
                  <div class="card-title">Lighting &amp; Tone</div>
                  <SliderControl label="Auto Tone (CLAHE)" v-model="params.studio.auto_enhance" />
                  <SliderControl label="Exposure" v-model="params.studio.exposure" :min="-1" :max="1" signed suffix="" />
                  <SliderControl label="Contrast" v-model="params.studio.contrast" :min="-1" :max="1" signed suffix="" />
                  <SliderControl label="Warmth" v-model="params.studio.warmth" :min="-1" :max="1" signed suffix="" />
                  <SliderControl label="Saturation" v-model="params.studio.saturation" :min="-1" :max="1" signed suffix="" />
                </div>
              </div>
            </div>
          </div>

          <!-- 最右侧垂直图标导航轨 -->
          <nav class="icon-rail" aria-label="Studio tools">
            <button type="button" class="rail-btn" :class="{ active: activeTab === 'presets' }" @click="activeTab = 'presets'">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9">
                <path d="M12 2l2.4 7.2L22 12l-7.6 2.8L12 22l-2.4-7.2L2 12l7.6-2.8L12 2z" />
              </svg>
              <span>Looks</span>
            </button>

            <button type="button" class="rail-btn" :class="{ active: activeTab === 'makeup' }" @click="activeTab = 'makeup'">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9">
                <circle cx="12" cy="12" r="9" />
                <path d="M8.5 14.5c1.2 1.2 5.8 1.2 7 0" />
                <circle cx="9.5" cy="10" r="1" fill="currentColor" />
                <circle cx="14.5" cy="10" r="1" fill="currentColor" />
              </svg>
              <span>Makeup</span>
            </button>

            <button type="button" class="rail-btn" :class="{ active: activeTab === 'retouch' }" @click="activeTab = 'retouch'">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9">
                <path d="M12 3a9 9 0 1 0 9 9" />
                <path d="M19 3l2 2-6 6-3 1 1-3 6-6z" />
              </svg>
              <span>Retouch</span>
            </button>

            <button type="button" class="rail-btn" :class="{ active: activeTab === 'transfer' }" @click="activeTab = 'transfer'">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9">
                <path d="M17 2l4 4-4 4" />
                <path d="M3 11v-1a4 4 0 0 1 4-4h14" />
                <path d="M7 22l-4-4 4-4" />
                <path d="M21 13v1a4 4 0 0 1-4 4H3" />
              </svg>
              <span>Transfer</span>
            </button>

            <button type="button" class="rail-btn" :class="{ active: activeTab === 'studio' }" @click="activeTab = 'studio'">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9">
                <circle cx="12" cy="12" r="4" />
                <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
              </svg>
              <span>Studio</span>
            </button>
          </nav>
        </aside>
      </template>
    </main>
  </div>
</template>

<style scoped>
.studio-shell {
  display: flex;
  flex-direction: column;
  height: 100vh;
  height: 100dvh;
  background: var(--bg-deep);
  overflow: hidden;
}

/* 顶部极简导航 */
.topbar {
  height: 56px;
  padding: 0 20px;
  background: rgba(12, 14, 21, 0.85);
  backdrop-filter: blur(18px);
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  z-index: 20;
  flex-shrink: 0;
}

.brand-btn {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  background: none;
  border: none;
  padding: 0;
  color: var(--text);
}

.brand-mark {
  width: 28px;
  height: 28px;
  border-radius: 9px;
  background: var(--accent-grad);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: #fff;
  box-shadow: 0 4px 14px rgba(242, 109, 149, 0.38);
}

.brand-name {
  font-size: 16px;
  font-weight: 800;
  letter-spacing: -0.02em;
}

.brand-pill {
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  padding: 3px 7px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.07);
  color: var(--text-soft);
}

.session-meta {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--muted);
}

.meta-dot {
  opacity: 0.45;
}

.meta-warn {
  padding: 2px 8px;
  border-radius: 999px;
  background: rgba(245, 185, 113, 0.14);
  color: #f6c478;
}

.topbar-right {
  display: flex;
  align-items: center;
  gap: 8px;
}

.ghost-btn {
  height: 34px;
  padding: 0 13px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, 0.04);
  color: var(--text-soft);
  font-size: 12px;
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  transition: all 0.15s ease;
}

.ghost-btn:hover:not(:disabled) {
  color: #fff;
  background: rgba(255, 255, 255, 0.09);
  border-color: var(--border-strong);
}

.ghost-btn.active {
  color: #fff;
  border-color: var(--accent);
  background: var(--accent-soft);
}

.ghost-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.count-badge {
  padding: 1px 6px;
  border-radius: 999px;
  background: var(--accent-soft);
  color: #ff9ab8;
  font-size: 11px;
}

.export-cluster {
  display: inline-flex;
  align-items: center;
  padding: 2px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.05);
  border: 1px solid var(--border);
}

.fmt-select {
  height: 30px;
  padding: 0 8px 0 10px;
  background: transparent;
  border: none;
  color: var(--text-soft);
  font-size: 11px;
  font-weight: 700;
  outline: none;
  cursor: pointer;
}

.fmt-select option {
  background: #141722;
  color: var(--text);
}

.export-btn {
  height: 30px;
  padding: 0 16px;
  border-radius: 999px;
  border: none;
  background: var(--accent-grad);
  color: #ffffff;
  font-size: 12px;
  font-weight: 700;
  box-shadow: 0 4px 16px rgba(242, 109, 149, 0.35);
  transition: filter 0.15s ease;
}

.export-btn:hover:not(:disabled) {
  filter: brightness(1.08);
}

.export-btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.upload-trigger {
  position: relative;
  overflow: hidden;
  cursor: pointer;
}

.upload-trigger input {
  position: absolute;
  inset: 0;
  opacity: 0;
  cursor: pointer;
}

/* 快捷样本切换抽屉 */
.sample-drawer {
  padding: 10px 20px;
  background: rgba(14, 16, 24, 0.94);
  border-bottom: 1px solid var(--border);
  z-index: 15;
}

.drawer-inner {
  display: flex;
  gap: 10px;
  overflow-x: auto;
}

.drawer-chip {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  padding: 5px 12px 5px 5px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, 0.04);
  color: var(--text-soft);
  font-size: 12px;
  font-weight: 600;
  white-space: nowrap;
  transition: all 0.15s ease;
}

.drawer-chip:hover {
  border-color: var(--border-strong);
  color: #fff;
}

.drawer-chip.active {
  border-color: var(--accent);
  background: var(--accent-soft);
  color: #fff;
}

.drawer-chip img {
  width: 28px;
  height: 28px;
  border-radius: 50%;
  object-fit: cover;
}

.error-strip {
  background: rgba(235, 76, 86, 0.16);
  border-bottom: 1px solid rgba(235, 76, 86, 0.38);
  color: #ffb8bd;
  padding: 8px 20px;
  font-size: 12px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.dismiss-btn {
  background: none;
  border: none;
  color: #ffb8bd;
}

.workspace {
  flex: 1;
  display: flex;
  min-height: 0;
  overflow: hidden;
  position: relative;
}

/* 欢迎页 */
.hero-stage {
  position: relative;
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 36px 48px;
  overflow-y: auto;
}

.hero-stage.drag-over {
  background: rgba(242, 109, 149, 0.07);
}

.hero-aurora {
  position: absolute;
  border-radius: 50%;
  filter: blur(110px);
  pointer-events: none;
  opacity: 0.45;
}

.hero-aurora-1 {
  width: 520px;
  height: 520px;
  background: rgba(242, 109, 149, 0.24);
  top: -120px;
  left: -80px;
}

.hero-aurora-2 {
  width: 540px;
  height: 540px;
  background: rgba(130, 96, 255, 0.22);
  bottom: -160px;
  right: -60px;
}

.hero-grid {
  position: relative;
  z-index: 2;
  width: 100%;
  max-width: 1120px;
  display: grid;
  grid-template-columns: 1.05fr 0.95fr;
  gap: 52px;
  align-items: center;
}

.hero-eyebrow {
  display: inline-block;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #ff98b7;
  padding: 5px 12px;
  border-radius: 999px;
  background: rgba(242, 109, 149, 0.12);
  border: 1px solid rgba(242, 109, 149, 0.28);
  margin-bottom: 18px;
}

.hero-title {
  margin: 0 0 16px;
  font-size: 42px;
  font-weight: 800;
  line-height: 1.12;
  letter-spacing: -0.03em;
}

.gradient-text {
  background: var(--accent-grad);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.hero-desc {
  margin: 0 0 28px;
  font-size: 14px;
  line-height: 1.65;
  color: var(--text-soft);
  max-width: 500px;
}

.hero-dropzone {
  position: relative;
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 20px 22px;
  border-radius: var(--radius-xl);
  border: 1.5px dashed rgba(255, 255, 255, 0.18);
  background: rgba(255, 255, 255, 0.035);
  backdrop-filter: blur(16px);
  cursor: pointer;
  transition: all 0.2s ease;
}

.hero-dropzone:hover {
  border-color: var(--accent);
  background: rgba(242, 109, 149, 0.08);
  transform: translateY(-1px);
}

.hero-dropzone input {
  position: absolute;
  inset: 0;
  opacity: 0;
  cursor: pointer;
}

.drop-icon {
  width: 46px;
  height: 46px;
  border-radius: 14px;
  background: var(--accent-grad);
  color: #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  box-shadow: 0 8px 22px rgba(242, 109, 149, 0.32);
}

.drop-text {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.drop-text strong {
  font-size: 14px;
  color: #fff;
}

.drop-text span {
  font-size: 12px;
  color: var(--muted);
}

.feature-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 22px;
}

.feature-pills span {
  font-size: 11px;
  font-weight: 600;
  color: var(--muted);
  padding: 5px 11px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid var(--border);
}

/* 右侧 2x2 动漫人像画廊 */
.hero-gallery {
  background: rgba(18, 21, 31, 0.72);
  backdrop-filter: blur(20px);
  border: 1px solid var(--border);
  border-radius: 24px;
  padding: 18px;
  box-shadow: var(--shadow-lg);
}

.gallery-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 2px 4px 14px;
  font-size: 13px;
  font-weight: 700;
}

.gallery-sub {
  font-size: 11px;
  font-weight: 600;
  color: var(--muted);
}

.gallery-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}

.portrait-tile {
  position: relative;
  padding: 0;
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 16px;
  overflow: hidden;
  aspect-ratio: 1;
  background: #0b0d14;
  transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}

.portrait-tile:hover {
  transform: translateY(-3px);
  border-color: rgba(242, 109, 149, 0.65);
  box-shadow: 0 14px 32px rgba(0, 0, 0, 0.55);
}

.portrait-tile img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
  transition: transform 0.35s ease;
}

.portrait-tile:hover img {
  transform: scale(1.05);
}

.tile-scrim {
  position: absolute;
  inset: auto 0 0 0;
  padding: 28px 12px 11px;
  background: linear-gradient(180deg, transparent 0%, rgba(7, 8, 12, 0.88) 100%);
  text-align: left;
}

.tile-role {
  display: inline-block;
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #ffa0bc;
  margin-bottom: 2px;
}

.tile-label {
  font-size: 13px;
  font-weight: 700;
  color: #ffffff;
}

/* 编辑器画布区 */
.canvas-pane {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
  background: radial-gradient(circle at 50% 45%, #141724 0%, #07080c 72%);
}

/* 右侧检视面板 + 垂直轨道 */
.inspector-wrap {
  display: flex;
  flex-shrink: 0;
  border-left: 1px solid var(--border);
  background: rgba(13, 15, 22, 0.92);
  backdrop-filter: blur(20px);
}

.inspector-panel {
  width: 332px;
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.panel-header {
  padding: 16px 18px 12px;
  border-bottom: 1px solid var(--border);
}

.panel-header h2 {
  margin: 0;
  font-size: 14px;
  font-weight: 700;
  letter-spacing: -0.01em;
}

.panel-scroll {
  flex: 1;
  overflow-y: auto;
  padding: 14px 16px 24px;
}

.tab-stack {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.section-hint {
  margin: 0;
  font-size: 12px;
  color: var(--muted);
  line-height: 1.5;
}

/* 玻璃卡片 */
.glass-card {
  padding: 14px;
  border-radius: var(--radius-lg);
  background: var(--glass-elev);
  border: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  gap: 11px;
  transition: border-color 0.16s ease;
}

.glass-card.enabled {
  border-color: rgba(242, 109, 149, 0.36);
}

.card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.card-title {
  font-size: 13px;
  font-weight: 700;
  color: var(--text);
}

.micro-label {
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
  margin-top: 2px;
}

/* iOS 风格平滑开关 */
.switch {
  position: relative;
  display: inline-flex;
  width: 34px;
  height: 20px;
  cursor: pointer;
}

.switch input {
  opacity: 0;
  width: 0;
  height: 0;
}

.switch-track {
  position: absolute;
  inset: 0;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.14);
  transition: background 0.18s ease;
}

.switch-track::after {
  content: '';
  position: absolute;
  top: 2px;
  left: 2px;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: #ffffff;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.4);
  transition: transform 0.18s ease;
}

.switch input:focus-visible + .switch-track {
  box-shadow: 0 0 0 2px rgba(242, 109, 149, 0.7);
}

.switch input:checked + .switch-track {
  background: var(--accent-grad);
}

.switch input:checked + .switch-track::after {
  transform: translateX(14px);
}

/* 分段胶囊按钮 */
.seg-row {
  display: grid;
  grid-auto-flow: column;
  grid-auto-columns: 1fr;
  gap: 4px;
  padding: 3px;
  border-radius: var(--radius-md);
  background: rgba(0, 0, 0, 0.28);
  border: 1px solid rgba(255, 255, 255, 0.05);
}

.seg-btn {
  padding: 5px 8px;
  border-radius: 7px;
  border: none;
  background: transparent;
  color: var(--muted);
  font-size: 11px;
  font-weight: 600;
  text-transform: capitalize;
  transition: all 0.15s ease;
}

.seg-btn.active {
  background: rgba(255, 255, 255, 0.12);
  color: #ffffff;
}

/* 预设卡片 */
.look-card {
  width: 100%;
  text-align: left;
  padding: 14px;
  border-radius: var(--radius-lg);
  border: 1px solid var(--border);
  background: var(--glass-elev);
  color: var(--text);
  display: flex;
  flex-direction: column;
  gap: 6px;
  transition: all 0.16s ease;
}

.look-card:hover {
  border-color: var(--border-strong);
  background: var(--glass-hover);
}

.look-card.active {
  border-color: var(--accent);
  background: rgba(242, 109, 149, 0.12);
  box-shadow: 0 0 0 1px rgba(242, 109, 149, 0.25);
}

.look-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.look-name {
  font-size: 13px;
  font-weight: 700;
}

.look-chips {
  display: inline-flex;
  gap: 4px;
}

.look-chip {
  width: 11px;
  height: 11px;
  border-radius: 50%;
  border: 1px solid rgba(255, 255, 255, 0.25);
}

.look-desc {
  font-size: 11.5px;
  color: var(--muted);
  line-height: 1.45;
}

/* 辅助按钮与标签 */
.pill-toggle {
  padding: 4px 11px;
  border-radius: 999px;
  border: 1px solid var(--border-strong);
  background: rgba(255, 255, 255, 0.05);
  color: var(--text-soft);
  font-size: 11px;
  font-weight: 700;
}

.pill-toggle.active {
  border-color: transparent;
  background: var(--accent-grad);
  color: #fff;
}

.soft-btn {
  height: 34px;
  padding: 0 12px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, 0.05);
  color: var(--text);
  font-size: 12px;
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.soft-btn:hover:not(:disabled) {
  background: rgba(255, 255, 255, 0.1);
}

.soft-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.full-btn {
  width: 100%;
}

.row-actions {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}

.chip-wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.chip-btn {
  padding: 6px 11px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, 0.04);
  color: var(--text-soft);
  font-size: 11.5px;
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.chip-btn.active {
  color: #fff;
  border-color: var(--accent);
  background: var(--accent-soft);
}

.grade-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
}

.bg-mode-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 7px;
}

.bg-mode-btn {
  padding: 9px 10px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, 0.04);
  color: var(--text-soft);
  font-size: 12px;
  font-weight: 600;
}

.bg-mode-btn.active {
  color: #fff;
  border-color: var(--accent);
  background: var(--accent-soft);
}

/* 参考图区 */
.ref-active-card {
  display: flex;
  gap: 12px;
  align-items: center;
  padding: 8px;
  border-radius: var(--radius-md);
  background: rgba(0, 0, 0, 0.25);
  border: 1px solid var(--border);
}

.ref-active-card img {
  width: 56px;
  height: 56px;
  border-radius: 10px;
  object-fit: cover;
}

.ref-info {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.ref-title {
  font-size: 12px;
  font-weight: 700;
}

.ref-parts {
  font-size: 11px;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.remove-link {
  align-self: flex-start;
  background: none;
  border: none;
  padding: 0;
  font-size: 11px;
  font-weight: 600;
  color: #ff8ea8;
}

.ref-thumb-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 7px;
}

.ref-thumb-btn {
  padding: 0;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: rgba(0, 0, 0, 0.3);
  overflow: hidden;
  display: flex;
  flex-direction: column;
  color: var(--text-soft);
  font-size: 10px;
  font-weight: 600;
  transition: border-color 0.14s ease, transform 0.14s ease;
}

.ref-thumb-btn:hover {
  border-color: var(--accent);
  transform: translateY(-1px);
}

.ref-thumb-btn img {
  width: 100%;
  aspect-ratio: 1;
  object-fit: cover;
  display: block;
}

.ref-thumb-btn span {
  padding: 4px 2px;
  text-align: center;
}

/* 垂直图标导航轨 */
.icon-rail {
  width: 64px;
  border-left: 1px solid var(--border);
  background: rgba(9, 10, 15, 0.96);
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 12px 6px;
  gap: 6px;
}

.rail-btn {
  width: 52px;
  padding: 10px 4px;
  border-radius: 12px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--muted);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 5px;
  font-size: 10px;
  font-weight: 600;
  transition: all 0.15s ease;
}

.rail-btn:hover {
  color: var(--text);
  background: rgba(255, 255, 255, 0.05);
}

.rail-btn.active {
  color: #ffffff;
  background: var(--accent-soft);
  border-color: rgba(242, 109, 149, 0.4);
}

@media (max-width: 980px) {
  .hero-grid {
    grid-template-columns: 1fr;
    gap: 28px;
  }
  .hero-title {
    font-size: 32px;
  }
  .workspace {
    flex-direction: column;
  }
  .inspector-wrap {
    width: 100%;
    height: 45vh;
    border-left: none;
    border-top: 1px solid var(--border);
  }
  .inspector-panel {
    flex: 1;
    width: auto;
  }
  .session-meta {
    display: none;
  }
}
</style>
