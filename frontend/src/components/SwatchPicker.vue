<script setup lang="ts">
const props = defineProps<{
  modelValue: string
  swatches: { name: string; hex: string }[]
}>()

const emit = defineEmits<{
  'update:modelValue': [value: string]
}>()

function onColorInput(event: Event) {
  const target = event.target as HTMLInputElement | null
  if (target && target.value) {
    emit('update:modelValue', target.value.toUpperCase())
  }
}
</script>

<template>
  <div class="swatch-row">
    <button
      v-for="s in props.swatches"
      :key="s.hex"
      type="button"
      class="swatch-dot"
      :class="{ active: props.modelValue.toUpperCase() === s.hex.toUpperCase() }"
      :style="{ backgroundColor: s.hex }"
      :title="s.name"
      :aria-label="s.name"
      :aria-pressed="props.modelValue.toUpperCase() === s.hex.toUpperCase()"
      @click="emit('update:modelValue', s.hex)"
    />
    <label class="color-custom" :title="`Custom (${props.modelValue})`">
      <input type="color" aria-label="Custom color" :value="props.modelValue" @input="onColorInput" />
      <span class="custom-ring" :style="{ background: 'conic-gradient(#f26d95, #f5b971, #6ee7b7, #60a5fa, #a875ff, #f26d95)' }" />
    </label>
  </div>
</template>

<style scoped>
.swatch-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}

.swatch-dot {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  border: 2px solid rgba(255, 255, 255, 0.16);
  padding: 0;
  transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
  box-shadow: inset 0 1px 2px rgba(255, 255, 255, 0.25), 0 2px 6px rgba(0, 0, 0, 0.35);
}

.swatch-dot:hover {
  transform: scale(1.14);
}

.swatch-dot.active {
  border-color: #ffffff;
  transform: scale(1.1);
  box-shadow: 0 0 0 2px rgba(242, 109, 149, 0.7), 0 4px 10px rgba(0, 0, 0, 0.45);
}

.color-custom {
  position: relative;
  width: 24px;
  height: 24px;
  border-radius: 50%;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  padding: 2px;
  border: 1.5px solid rgba(255, 255, 255, 0.22);
  overflow: hidden;
  transition: transform 0.15s ease;
}

.color-custom:hover,
.color-custom:focus-within {
  transform: scale(1.14);
  border-color: #ffffff;
  box-shadow: 0 0 0 2px rgba(242, 109, 149, 0.7);
}

.custom-ring {
  width: 100%;
  height: 100%;
  border-radius: 50%;
}

.color-custom input {
  position: absolute;
  inset: 0;
  opacity: 0;
  cursor: pointer;
}
</style>
