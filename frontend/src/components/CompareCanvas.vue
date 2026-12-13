<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'
import type { BlemishSpot } from '../types'

const props = defineProps<{
  originalUrl: string
  renderedUrl: string
  maskUrl: string
  showMask: boolean
  compareSplit: boolean
  holdOriginal: boolean
  spotHealActive: boolean
  spotRadius: number
  blemishes: BlemishSpot[]
  rendering: boolean
  lastRenderMs: number | null
}>()

const emit = defineEmits<{
  addSpot: [spot: BlemishSpot]
  toggleSplit: []
  setHoldOriginal: [value: boolean]
  toggleMask: []
  toggleSpotHeal: []
  imageError: []
}>()

const splitPct = ref(50)
const draggingSplit = ref(false)
const stageRef = ref<HTMLDivElement | null>(null)
const imgRef = ref<HTMLImageElement | null>(null)
const cursorPos = ref<{ x: number; y: number } | null>(null)
const imgMaxDim = ref(600)
let resizeObserver: ResizeObserver | null = null

function syncImgDim() {
  const el = imgRef.value
  if (!el) return
  const rect = el.getBoundingClientRect()
  const maxSide = Math.max(rect.width, rect.height)
  if (maxSide > 0) imgMaxDim.value = maxSide
}

function spotDiameterPx(radius: number): number {
  return Math.max(10, Math.round(radius * 2 * imgMaxDim.value))
}

onMounted(() => {
  if (typeof ResizeObserver !== 'undefined' && imgRef.value) {
    resizeObserver = new ResizeObserver(syncImgDim)
    resizeObserver.observe(imgRef.value)
  }
})

onBeforeUnmount(() => {
  resizeObserver?.disconnect()
})

function updateSplitFromClientX(clientX: number) {
  const el = imgRef.value ?? stageRef.value
  if (!el) return
  const rect = el.getBoundingClientRect()
  if (rect.width <= 0) return
  const pct = ((clientX - rect.left) / rect.width) * 100
  splitPct.value = Math.max(0, Math.min(100, pct))
}

function onPointerDown(event: PointerEvent) {
  if (props.holdOriginal) return
  if (props.spotHealActive) {
    const el = imgRef.value
    if (!el) return
    const rect = el.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return
    const nx = (event.clientX - rect.left) / rect.width
    const ny = (event.clientY - rect.top) / rect.height
    if (nx >= 0 && nx <= 1 && ny >= 0 && ny <= 1) {
      emit('addSpot', { x: nx, y: ny, radius: props.spotRadius })
    }
    return
  }

  if (!props.compareSplit || props.showMask) return
  draggingSplit.value = true
  ;(event.currentTarget as HTMLElement | null)?.setPointerCapture(event.pointerId)
  updateSplitFromClientX(event.clientX)
}

function onPointerMove(event: PointerEvent) {
  if (props.spotHealActive && imgRef.value) {
    const rect = imgRef.value.getBoundingClientRect()
    cursorPos.value = {
      x: event.clientX - rect.left,
      y: event.clientY - rect.top,
    }
  } else {
    cursorPos.value = null
  }

  if (draggingSplit.value) {
    updateSplitFromClientX(event.clientX)
  }
}

function onPointerUp() {
  draggingSplit.value = false
}

function onPointerLeave() {
  draggingSplit.value = false
  cursorPos.value = null
}
</script>

<template>
  <div class="canvas-outer">
    <div class="ambient-glow" />

    <div
      ref="stageRef"
      class="image-stage"
      :class="{
        'spot-mode': props.spotHealActive,
        'split-mode': props.compareSplit && !props.spotHealActive && !props.showMask,
      }"
      @pointerdown="onPointerDown"
      @pointermove="onPointerMove"
      @pointerup="onPointerUp"
      @pointercancel="onPointerUp"
      @pointerleave="onPointerLeave"
    >
      <img
        ref="imgRef"
        :src="props.holdOriginal ? props.originalUrl : (props.showMask ? props.maskUrl : (props.renderedUrl || props.originalUrl))"
        class="stage-img"
        alt="Edited portrait"
        draggable="false"
        @load="syncImgDim"
        @error="emit('imageError')"
      />

      <div
        v-if="props.compareSplit && !props.showMask && !props.holdOriginal && !props.spotHealActive"
        class="before-layer"
        :style="{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }"
      >
        <img :src="props.originalUrl" class="stage-img" alt="Original portrait" draggable="false" />
      </div>

      <div
        v-if="props.compareSplit && !props.showMask && !props.holdOriginal && !props.spotHealActive"
        class="split-handle"
        :style="{ left: `${splitPct}%` }"
      >
        <div class="split-knob">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
            <path d="M9 18l-6-6 6-6M15 6l6 6-6 6" />
          </svg>
        </div>
        <span class="badge-before">Before</span>
        <span class="badge-after">After</span>
      </div>

      <template v-if="props.spotHealActive">
        <div
          v-for="(spot, idx) in props.blemishes"
          :key="idx"
          class="spot-pin"
          :style="{
            left: `${spot.x * 100}%`,
            top: `${spot.y * 100}%`,
            width: `${spotDiameterPx(spot.radius)}px`,
            height: `${spotDiameterPx(spot.radius)}px`,
          }"
        />
        <div
          v-if="cursorPos"
          class="spot-cursor"
          :style="{
            left: `${cursorPos.x}px`,
            top: `${cursorPos.y}px`,
            width: `${spotDiameterPx(props.spotRadius)}px`,
            height: `${spotDiameterPx(props.spotRadius)}px`,
          }"
        />
      </template>

      <div v-if="props.rendering" class="render-pill">
        <span class="spinner-dot" />
        Rendering
      </div>
    </div>

    <!-- 底部悬浮磨砂工具条 -->
    <div class="floating-dock">
      <button
        type="button"
        class="dock-btn"
        :class="{ active: props.compareSplit && !props.showMask && !props.spotHealActive }"
        @click="emit('toggleSplit')"
      >
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <rect x="3" y="3" width="18" height="18" rx="3" />
          <line x1="12" y1="3" x2="12" y2="21" />
        </svg>
        <span>Split</span>
      </button>

      <button
        type="button"
        class="dock-btn"
        :class="{ active: props.holdOriginal }"
        @pointerdown="emit('setHoldOriginal', true)"
        @pointerup="emit('setHoldOriginal', false)"
        @pointercancel="emit('setHoldOriginal', false)"
        @pointerleave="emit('setHoldOriginal', false)"
        @blur="emit('setHoldOriginal', false)"
        @keydown.space.prevent="emit('setHoldOriginal', true)"
        @keydown.enter.prevent="emit('setHoldOriginal', true)"
        @keyup.space="emit('setHoldOriginal', false)"
        @keyup.enter="emit('setHoldOriginal', false)"
      >
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7z" />
          <circle cx="12" cy="12" r="3" />
        </svg>
        <span>Original</span>
      </button>

      <button
        type="button"
        class="dock-btn"
        :class="{ active: props.showMask }"
        @click="emit('toggleMask')"
      >
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M12 2L2 7l10 5 10-5-10-5z" />
          <path d="M2 17l10 5 10-5" />
          <path d="M2 12l10 5 10-5" />
        </svg>
        <span>AI Masks</span>
      </button>

      <button
        type="button"
        class="dock-btn"
        :class="{ active: props.spotHealActive }"
        @click="emit('toggleSpotHeal')"
      >
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <circle cx="12" cy="12" r="9" />
          <path d="M12 8v8M8 12h8" />
        </svg>
        <span>Heal{{ props.blemishes.length ? ` (${props.blemishes.length})` : '' }}</span>
      </button>

      <div v-if="props.lastRenderMs !== null" class="dock-sep" />
      <span v-if="props.lastRenderMs !== null" class="dock-latency">{{ Math.round(props.lastRenderMs) }} ms</span>
    </div>
  </div>
</template>

<style scoped>
.canvas-outer {
  position: relative;
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 24px 28px 80px;
  overflow: hidden;
  user-select: none;
}

.ambient-glow {
  position: absolute;
  width: 560px;
  height: 560px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(242, 109, 149, 0.12) 0%, rgba(168, 117, 255, 0.08) 42%, transparent 72%);
  filter: blur(36px);
  pointer-events: none;
}

.image-stage {
  position: relative;
  display: inline-flex;
  max-width: 100%;
  max-height: 100%;
  border-radius: var(--radius-xl);
  overflow: hidden;
  box-shadow: var(--shadow-lg), 0 0 0 1px rgba(255, 255, 255, 0.1);
  background: #0a0b10;
  z-index: 1;
}

.image-stage.split-mode {
  cursor: ew-resize;
  touch-action: none;
}

.image-stage.spot-mode {
  cursor: crosshair;
  touch-action: none;
}

.stage-img {
  display: block;
  max-width: min(64vw, 800px);
  max-height: calc(100vh - 175px);
  width: auto;
  height: auto;
  object-fit: contain;
}

@media (max-width: 980px) {
  .stage-img {
    max-width: 92vw;
    max-height: calc(55vh - 145px);
  }
}

.before-layer {
  position: absolute;
  inset: 0;
  pointer-events: none;
}

.before-layer .stage-img {
  width: 100%;
  height: 100%;
}

.split-handle {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 2px;
  background: rgba(255, 255, 255, 0.92);
  transform: translateX(-50%);
  pointer-events: none;
  box-shadow: 0 0 16px rgba(0, 0, 0, 0.7);
}

.split-knob {
  position: absolute;
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  width: 36px;
  height: 36px;
  border-radius: 50%;
  background: rgba(12, 14, 22, 0.85);
  backdrop-filter: blur(8px);
  border: 1.5px solid rgba(255, 255, 255, 0.9);
  color: #ffffff;
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.55);
}

.badge-before,
.badge-after {
  position: absolute;
  top: 14px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  background: rgba(10, 12, 18, 0.68);
  backdrop-filter: blur(10px);
  border: 1px solid rgba(255, 255, 255, 0.14);
  color: #ffffff;
  white-space: nowrap;
}

.badge-before {
  right: 12px;
}

.badge-after {
  left: 12px;
}

.spot-pin {
  position: absolute;
  transform: translate(-50%, -50%);
  border-radius: 50%;
  border: 1.5px dashed var(--accent);
  background: rgba(242, 109, 149, 0.16);
  pointer-events: none;
}

.spot-cursor {
  position: absolute;
  transform: translate(-50%, -50%);
  border-radius: 50%;
  border: 1.5px solid #ffffff;
  box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.65);
  pointer-events: none;
}

.render-pill {
  position: absolute;
  top: 14px;
  right: 14px;
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 12px;
  border-radius: 999px;
  background: rgba(10, 12, 18, 0.78);
  backdrop-filter: blur(12px);
  border: 1px solid rgba(255, 255, 255, 0.12);
  font-size: 11px;
  font-weight: 600;
  color: var(--text);
  pointer-events: none;
}

.spinner-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--accent);
  animation: pulse 0.9s infinite ease-in-out;
}

@keyframes pulse {
  0%, 100% {
    opacity: 0.35;
    transform: scale(0.85);
  }
  50% {
    opacity: 1;
    transform: scale(1.2);
  }
}

.floating-dock {
  position: absolute;
  bottom: 18px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 5;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 6px;
  border-radius: 999px;
  background: rgba(16, 19, 28, 0.84);
  backdrop-filter: blur(18px);
  border: 1px solid rgba(255, 255, 255, 0.11);
  box-shadow: 0 12px 34px rgba(0, 0, 0, 0.55);
}

.dock-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 7px 13px;
  border-radius: 999px;
  border: none;
  background: transparent;
  color: var(--text-soft);
  font-size: 12px;
  font-weight: 600;
  transition: all 0.15s ease;
}

.dock-btn:hover {
  color: #ffffff;
  background: rgba(255, 255, 255, 0.07);
}

.dock-btn.active {
  color: #ffffff;
  background: var(--accent-grad);
  box-shadow: 0 4px 14px rgba(242, 109, 149, 0.35);
}

.dock-sep {
  width: 1px;
  height: 18px;
  background: rgba(255, 255, 255, 0.12);
  margin: 0 4px;
}

.dock-latency {
  padding: 0 10px 0 4px;
  font-size: 11px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  color: var(--muted);
}
</style>
