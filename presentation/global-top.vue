<script setup lang="ts">
import { computed } from 'vue'
import { useNav } from '@slidev/client'

const { currentSlideNo, total, isPrintMode } = useNav()

const acts = [
  { label: '1 · AO Problem', start: 2, end: 6 },
  { label: '2 · Architecture & DL', start: 7, end: 27 },
  { label: '3 · Training', start: 28, end: 38 },
  { label: '4 · Ablations', start: 39, end: 45 },
  { label: 'Backup', start: 46, end: 99 },
]

const currentAct = computed(() => {
  const n = currentSlideNo.value
  return acts.find(a => n >= a.start && n <= a.end)?.label ?? ''
})

const progressPct = computed(() => {
  if (total.value <= 1) return 0
  return Math.min(100, Math.max(0, ((currentSlideNo.value - 1) / (total.value - 1)) * 100))
})
</script>

<template>
  <div v-if="currentSlideNo > 1 && !isPrintMode" class="pointer-events-none fixed top-0 left-0 right-0 z-30">
    <!-- Smooth animated progress bar (exact position preserved) -->
    <div class="h-[3px] w-full bg-[#eff1f2]">
      <div
        class="h-full bg-[#48b0da] transition-all duration-500 ease-out"
        :style="{ width: `${progressPct}%` }"
      />
    </div>
    <!-- Subtle Act Breadcrumb Pills + Page Number (exact position preserved) -->
    <div class="flex items-center justify-end gap-1.5 px-8 pt-1.5">
      <span
        v-for="act in acts"
        :key="act.label"
        class="rounded-full px-2 py-0.5 text-[10px] font-semibold tracking-wide transition-all duration-300"
        :class="currentAct === act.label
          ? 'bg-[#193d51] text-white shadow-sm scale-105'
          : 'bg-[#eff1f2]/85 text-[#697276]'"
      >
        {{ act.label }}
      </span>
      <span class="ml-1.5 font-mono text-[10px] font-semibold text-[#697276]">
        {{ currentSlideNo }}/{{ total }}
      </span>
    </div>
  </div>
</template>
