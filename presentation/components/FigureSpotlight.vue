<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { useNav, useSlideContext } from '@slidev/client'
import { renderInlineMath } from '../utils/math'

interface StepRegion {
  /** Normalized top-down percentages [0..100] over the source image */
  x: number
  y: number
  w: number
  h: number
  label: string
  detail?: string
  bullets?: string[]
  color?: string
}

const props = withDefaults(defineProps<{
  src: string
  alt?: string
  steps: StepRegion[]
  maxHeight?: string
}>(), {
  alt: '',
  maxHeight: '334px',
})

const { isPrintMode } = useNav()
const { $clicks } = useSlideContext()

const imgAspect = ref(4320 / 2040)
function onImgLoad(e: Event) {
  const el = e.target as HTMLImageElement | null
  if (el && el.naturalWidth > 0 && el.naturalHeight > 0) {
    imgAspect.value = el.naturalWidth / el.naturalHeight
  }
}

// Allow manual pill selection in addition to Slidev Space/Arrow clicks
const manualStep = ref<number | null>(null)
watch(() => $clicks.value, () => {
  manualStep.value = null
})

const activeIdx = computed<number>(() => {
  if (manualStep.value !== null) return manualStep.value
  const c = $clicks.value
  if (c >= 1 && c <= props.steps.length)
    return c
  return 0
})

const activeStep = computed<StepRegion | null>(() => {
  if (activeIdx.value >= 1 && activeIdx.value <= props.steps.length)
    return props.steps[activeIdx.value - 1]
  return null
})

const cutoutMetrics = computed(() => {
  const st = activeStep.value
  if (!st) return null
  const cutAspect = (st.w / Math.max(st.h, 1)) * imgAspect.value
  const isWide = cutAspect > 1.55
  const maxW = isWide ? 820 : 520
  const maxH = isWide ? 286 : 404
  const cutW = Math.min(maxW, maxH * cutAspect)
  const cutH = cutW / Math.max(cutAspect, 0.1)
  return {
    isWide,
    boxStyle: {
      width: `${cutW.toFixed(1)}px`,
      height: `${cutH.toFixed(1)}px`,
      borderColor: st.color || '#193d51',
    },
    imgStyle: {
      width: `${(10000 / Math.max(st.w, 1)).toFixed(3)}%`,
      height: `${(10000 / Math.max(st.h, 1)).toFixed(3)}%`,
      maxWidth: 'none',
      maxHeight: 'none',
      transformOrigin: '0 0',
      transform: `translate(-${st.x.toFixed(3)}%, -${st.y.toFixed(3)}%)`,
    },
  }
})
</script>

<template>
  <div class="flex flex-col items-center">
    <!-- Fixed-height single-row stage bar (never wraps or resizes the base figure!) -->
    <div
      v-if="!isPrintMode && steps.length > 0"
      class="mb-1.5 flex h-[28px] w-full items-center justify-between gap-2 overflow-hidden rounded-md border border-[#c1c9ce] bg-[#eff1f2] px-2.5"
      @click.stop
      @pointerdown.stop
    >
      <div class="flex items-center gap-1 overflow-x-auto whitespace-nowrap">
        <button
          class="rounded px-2 py-0.5 text-[10.5px] font-bold transition"
          :class="activeIdx === 0
            ? 'bg-[#193d51] text-white shadow-xs'
            : 'bg-white text-[#697276] hover:text-[#19272e]'"
          @click="manualStep = 0"
        >
          Overview
        </button>
        <button
          v-for="(st, i) in steps"
          :key="`pill-${i}`"
          class="rounded px-2 py-0.5 text-[10.5px] font-bold transition"
          :style="activeIdx === i + 1 ? { backgroundColor: st.color || '#193d51', color: '#ffffff' } : {}"
          :class="activeIdx === i + 1 ? 'shadow-xs' : 'bg-white text-[#19272e] hover:bg-[#cdeaf5]'"
          @click="manualStep = i + 1"
          v-html="renderInlineMath(st.label)"
        />
      </div>
      <span class="shrink-0 text-[10.5px] text-[#697276]">
        Press <code>Space</code> or click to pop out section
      </span>
    </div>

    <!-- Base figure (100% static geometry — never changes size) -->
    <div class="inline-block overflow-hidden rounded-lg border border-[#e2e7ea] bg-white">
      <img
        :src="src"
        :alt="alt"
        class="block w-auto object-contain"
        :style="{ maxHeight }"
        @load="onImgLoad"
      />
    </div>

    <!-- Permanent bottom takeaway slot (never replaced or shifted) -->
    <div class="mt-2 w-full rounded-md border-l-4 border-[#193d51] bg-[#eff1f2] px-3.5 py-1.5 text-[13px] text-[#19272e]">
      <slot />
    </div>

    <!-- Unbounded Floating Cutout + Opaque Backdrop Overlay over the slide body -->
    <Transition
      enter-active-class="transition duration-250 ease-out"
      enter-from-class="opacity-0 scale-97"
      leave-active-class="transition duration-180 ease-in"
      leave-to-class="opacity-0 scale-98"
    >
      <div
        v-if="activeStep && cutoutMetrics"
        class="absolute inset-x-6 top-[4.85rem] bottom-3.5 z-20 flex rounded-xl border border-[#c1c9ce] bg-[#f6f8fa] shadow-lg"
        :class="cutoutMetrics.isWide
          ? 'flex-col items-center justify-center gap-3.5 px-6 py-3.5'
          : 'flex-row items-center justify-center gap-6 px-6 py-4'"
      >
        <!-- Magnified Cutout Card (unbounded by base PNG box) -->
        <div
          class="shrink-0 overflow-hidden rounded-xl border-2 bg-white shadow-md"
          :style="cutoutMetrics.boxStyle"
        >
          <img
            :src="src"
            :alt="activeStep.label"
            class="block select-none"
            :style="cutoutMetrics.imgStyle"
          />
        </div>

        <!-- Relevant Information Written Cleanly on Top of the Opaque Background -->
        <div
          class="flex flex-col justify-center"
          :class="cutoutMetrics.isWide ? 'w-full max-w-[820px]' : 'flex-1 max-w-[350px]'"
        >
          <div class="mb-1.5 flex items-center gap-2">
            <span
              class="inline-block rounded-full px-2.5 py-0.5 text-[11px] font-bold text-white"
              :style="{ backgroundColor: activeStep.color || '#193d51' }"
            >
              Section {{ activeIdx }} of {{ steps.length }}
            </span>
            <button
              class="rounded border border-[#c1c9ce] bg-white px-2 py-0.5 text-[10.5px] font-semibold text-[#697276] transition hover:border-[#193d51] hover:text-[#193d51]"
              @click.stop="manualStep = 0"
              @pointerdown.stop
            >
              Back to full figure
            </button>
          </div>

          <div
            class="text-[1.08rem] font-bold leading-snug text-[#193d51]"
            v-html="renderInlineMath(activeStep.label)"
          />

          <p
            v-if="activeStep.detail"
            class="mt-1.5 text-[0.9rem] leading-relaxed text-[#19272e]"
            v-html="renderInlineMath(activeStep.detail)"
          />

          <ul v-if="activeStep.bullets?.length" class="mt-1.5 space-y-1 pl-4 text-[0.84rem] text-[#19272e]">
            <li
              v-for="(b, bi) in activeStep.bullets"
              :key="`b-${bi}`"
              v-html="renderInlineMath(b)"
            />
          </ul>

          <!-- Step switcher pills on overlay -->
          <div
            class="mt-3 flex flex-wrap items-center gap-1.5"
            @click.stop
            @pointerdown.stop
          >
            <button
              v-for="(st, i) in steps"
              :key="`ov-pill-${i}`"
              class="rounded-md border px-2 py-0.5 text-[10.5px] font-bold transition"
              :style="activeIdx === i + 1
                ? { backgroundColor: st.color || '#193d51', borderColor: st.color || '#193d51', color: '#ffffff' }
                : { backgroundColor: '#ffffff', borderColor: '#c1c9ce', color: '#19272e' }"
              @click="manualStep = i + 1"
            >
              {{ i + 1 }}
            </button>
            <span class="ml-1 text-[10.5px] text-[#697276]">
              Press <code>Space</code> for next
            </span>
          </div>
        </div>
      </div>
    </Transition>
  </div>
</template>
