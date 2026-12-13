<script setup lang="ts">
import { computed } from 'vue'

const props = withDefaults(
  defineProps<{
    label: string
    modelValue: number
    min?: number
    max?: number
    step?: number
    suffix?: string
    displayScale?: number
    signed?: boolean
  }>(),
  {
    min: 0,
    max: 1,
    step: 0.02,
    suffix: '%',
    displayScale: 100,
    signed: false,
  },
)

const emit = defineEmits<{
  'update:modelValue': [value: number]
}>()

const pct = computed(() => {
  const span = props.max - props.min
  if (span <= 0) return 0
  return Math.max(0, Math.min(100, ((props.modelValue - props.min) / span) * 100))
})

const zeroPct = computed(() => {
  const span = props.max - props.min
  if (span <= 0) return 0
  return Math.max(0, Math.min(100, ((0 - props.min) / span) * 100))
})

const formattedValue = computed(() => {
  const v = Math.round(props.modelValue * props.displayScale)
  if (props.signed && v > 0) return `+${v}${props.suffix}`
  return `${v}${props.suffix}`
})

function onInput(event: Event) {
  const target = event.target as HTMLInputElement | null
  if (!target) return
  const num = Number.parseFloat(target.value)
  if (Number.isFinite(num)) {
    emit('update:modelValue', num)
  }
}

function resetZero() {
  emit('update:modelValue', props.signed ? 0 : props.min)
}
</script>

<template>
  <div class="slider-field">
    <div class="slider-meta">
      <span class="slider-label">{{ props.label }}</span>
      <button type="button" class="slider-val" title="Double-click to reset" @dblclick="resetZero">
        {{ formattedValue }}
      </button>
    </div>
    <div class="slider-track-wrap">
      <div class="slider-track-bg">
        <div
          v-if="!props.signed"
          class="slider-track-fill"
          :style="{ width: `${pct}%` }"
        />
        <div
          v-else
          class="slider-track-fill"
          :style="{
            left: `${Math.min(zeroPct, pct)}%`,
            width: `${Math.abs(pct - zeroPct)}%`,
          }"
        />
      </div>
      <input
        class="slider-native"
        type="range"
        :aria-label="props.label"
        :min="props.min"
        :max="props.max"
        :step="props.step"
        :value="props.modelValue"
        @input="onInput"
      />
    </div>
  </div>
</template>

<style scoped>
.slider-field {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.slider-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.slider-label {
  font-size: 12px;
  color: var(--text-soft);
  font-weight: 500;
}

.slider-val {
  background: none;
  border: none;
  padding: 0;
  font-size: 11px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  color: var(--muted);
}

.slider-val:hover {
  color: var(--text);
}

.slider-track-wrap {
  position: relative;
  height: 18px;
  display: flex;
  align-items: center;
}

.slider-track-bg {
  position: relative;
  width: 100%;
  height: 4px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.1);
  overflow: hidden;
  pointer-events: none;
}

.slider-track-fill {
  position: absolute;
  top: 0;
  bottom: 0;
  left: 0;
  border-radius: 999px;
  background: var(--accent-grad);
}

.slider-native {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  margin: 0;
  -webkit-appearance: none;
  appearance: none;
  background: transparent;
  outline: none;
  cursor: pointer;
}

.slider-native::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: #ffffff;
  border: 2px solid var(--accent);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.55);
  transition: transform 0.12s ease;
}

.slider-native::-webkit-slider-thumb:hover {
  transform: scale(1.18);
}

.slider-native:focus-visible::-webkit-slider-thumb {
  box-shadow: 0 0 0 3px rgba(242, 109, 149, 0.55), 0 2px 8px rgba(0, 0, 0, 0.55);
}

.slider-native::-moz-range-thumb {
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: #ffffff;
  border: 2px solid var(--accent);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.55);
}
</style>
