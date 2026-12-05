<script setup lang="ts">
import { computed, onUnmounted, ref } from 'vue'
import manifest from '../data/interactive_manifest.json'
import M from './M.vue'

const frames = manifest.frames
const timeline = manifest.timeline

const idx = ref(4)
const playing = ref(false)
let timer: ReturnType<typeof setInterval> | null = null

function togglePlay() {
  playing.value = !playing.value
  if (playing.value) {
    timer = setInterval(() => {
      idx.value = (idx.value + 1) % frames.length
    }, 150)
  }
  else if (timer) {
    clearInterval(timer)
    timer = null
  }
}

onUnmounted(() => {
  if (timer) clearInterval(timer)
})

const current = computed(() => frames[idx.value] ?? frames[0])
const totalSteps = timeline.time_ms.length // 100 steps (0..198 ms)

// Full 100-step (0..198 ms) overview SVG
const fullW = 340
const fullH = 62
const padX = 10
const padY = 8

const allVals = [...timeline.controller_mode0, ...timeline.applied_dm_mode0]
const minV = Math.min(...allVals)
const maxV = Math.max(...allVals)

function toFullX(stepIdx: number) {
  return padX + (stepIdx / (totalSteps - 1)) * (fullW - 2 * padX)
}
function toFullY(val: number) {
  const norm = (val - minV) / Math.max(maxV - minV, 1e-6)
  return fullH - padY - norm * (fullH - 2 * padY)
}

function buildStepPath(arr: number[], xFn: (i: number) => number, yFn: (v: number) => number) {
  const pts: string[] = []
  arr.forEach((v, i) => {
    const x = xFn(i)
    const y = yFn(v)
    if (i === 0) {
      pts.push(`M ${x.toFixed(1)} ${y.toFixed(1)}`)
    }
    else {
      const prevY = yFn(arr[i - 1])
      pts.push(`L ${x.toFixed(1)} ${prevY.toFixed(1)} L ${x.toFixed(1)} ${y.toFixed(1)}`)
    }
  })
  return pts.join(' ')
}

const fullCtrlPath = buildStepPath(timeline.controller_mode0, toFullX, toFullY)
const fullDmPath = buildStepPath(timeline.applied_dm_mode0, toFullX, toFullY)

const cursorStep = computed(() => Math.min(current.value.frame, totalSteps - 1))
const cursorFullX = computed(() => toFullX(cursorStep.value))
const curCtrl = computed(() => timeline.controller_mode0[cursorStep.value] ?? 0)
const curDm = computed(() => timeline.applied_dm_mode0[cursorStep.value] ?? 0)
const curDmRms = computed(() => timeline.applied_dm_rms_nm?.[cursorStep.value] ?? current.value.dm_rms_nm ?? 0)

// Synchronized 16-step (30 ms) sliding zoom window showing the exact 1-step (2 ms) delay clearly across all 100 steps
const zoomHalf = 8
const zoomWindow = computed(() => {
  const c = cursorStep.value
  let start = Math.max(0, c - zoomHalf)
  const end = Math.min(totalSteps - 1, start + 2 * zoomHalf)
  start = Math.max(0, end - 2 * zoomHalf)
  const ctrlSlice = timeline.controller_mode0.slice(start, end + 1)
  const dmSlice = timeline.applied_dm_mode0.slice(start, end + 1)
  const locVals = [...ctrlSlice, ...dmSlice]
  const lMin = Math.min(...locVals) - 2
  const lMax = Math.max(...locVals) + 2
  const n = ctrlSlice.length
  const xFn = (i: number) => padX + (i / Math.max(n - 1, 1)) * (fullW - 2 * padX)
  const yFn = (v: number) => fullH - padY - ((v - lMin) / Math.max(lMax - lMin, 1e-6)) * (fullH - 2 * padY)
  const localIdx = c - start
  return {
    startMs: timeline.time_ms[start],
    endMs: timeline.time_ms[end],
    ctrlPath: buildStepPath(ctrlSlice, xFn, yFn),
    dmPath: buildStepPath(dmSlice, xFn, yFn),
    cx: xFn(localIdx),
    cyCtrl: yFn(curCtrl.value),
    cyDm: yFn(curDm.value),
  }
})
</script>

<template>
  <div
    class="rounded-xl border border-[#c1c9ce] bg-[#eff1f2] p-3.5 shadow-sm"
    @click.stop
    @pointerdown.stop
  >
    <!-- Top interactive control bar -->
    <div class="mb-2.5 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#c1c9ce] bg-white px-3 py-1.5">
      <button
        class="flex items-center gap-1.5 rounded-md bg-[#193d51] px-3 py-1 text-xs font-bold text-white transition hover:bg-[#48b0da] hover:text-[#19272e]"
        @click="togglePlay"
      >
        <span>{{ playing ? '⏸ Pause' : '▶ Play 0.2 s exposure' }}</span>
      </button>

      <div class="flex flex-1 items-center gap-2.5">
        <span class="text-xs font-semibold text-[#697276]">Scrub (0–196 ms):</span>
        <input
          v-model.number="idx"
          type="range"
          min="0"
          :max="frames.length - 1"
          class="h-1.5 flex-1 cursor-pointer accent-[#48b0da]"
        />
      </div>

      <div class="flex items-center gap-1.5 font-mono text-[11px]">
        <span class="rounded bg-[#cdeaf5] px-2 py-0.5 font-bold text-[#193d51]">
          <M t="t" /> = {{ current.frame }} ({{ current.time_ms.toFixed(0) }} ms)
        </span>
        <span class="rounded bg-[#fdf5cd] px-2 py-0.5 font-bold text-[#6b5410]">
          Res = {{ current.phase_rms_rad.toFixed(2) }} rad
        </span>
        <span class="rounded bg-[#f0cfc9] px-2 py-0.5 font-bold text-[#6e2d27]">
          DM = {{ curDmRms.toFixed(0) }} nm RMS
        </span>
      </div>
    </div>

    <!-- 3 synchronized live panels -->
    <div class="grid grid-cols-3 gap-3">
      <!-- Panel 1: Live SHWFS Frame -->
      <div class="flex flex-col items-center rounded-lg border border-[#c1c9ce] bg-white p-2.5">
        <div class="mb-1 text-xs font-bold text-[#193d51]">
          1. SHWFS Detector (224 × 224)
        </div>
        <img
          :src="current.shwfs_url"
          class="h-[158px] w-[158px] rounded border border-[#19272e] object-contain"
          alt="Live SPECULA SHWFS frame"
        />
        <div class="mt-1.5 text-center text-[11px] text-[#697276]">
          <M t="\operatorname{asinh}(\text{e}^-)" /> · 788 illuminated spots
        </div>
      </div>

      <!-- Panel 2: Live Residual Phase Map -->
      <div class="flex flex-col items-center rounded-lg border border-[#c1c9ce] bg-white p-2.5">
        <div class="mb-1 text-xs font-bold text-[#193d51]">
          2. Residual J-Band Phase (256 × 256)
        </div>
        <img
          :src="current.phase_url"
          class="h-[158px] w-[158px] rounded border border-[#19272e] object-contain"
          alt="Live SPECULA residual phase"
        />
        <div class="mt-1.5 text-center text-[11px] text-[#697276]">
          Unwrapped rad at 1250 nm · zero outside pupil
        </div>
      </div>

      <!-- Panel 3: Synchronized Full 100-Step Trace + Sliding 2 ms Delay Zoom -->
      <div class="flex flex-col justify-between rounded-lg border border-[#c1c9ce] bg-white p-2.5">
        <div class="text-center text-xs font-bold text-[#193d51]">
          3. Tip Mode <M t="c_0" /> (nm RMS Wavefront OPD)
        </div>

        <div>
          <div class="mb-0.5 flex justify-between text-[9.5px] text-[#697276]">
            <span>Full 100-frame exposure (0 → 198 ms)</span>
            <span class="font-mono"><M t="t" /> = {{ current.time_ms.toFixed(0) }} ms</span>
          </div>
          <svg :viewBox="`0 0 ${fullW} ${fullH}`" class="w-full rounded border border-[#f0cfc9] bg-[#fcf7f5]">
            <path :d="fullCtrlPath" fill="none" stroke="#193d51" stroke-width="1.3" stroke-dasharray="3 2" />
            <path :d="fullDmPath" fill="none" stroke="#cf7970" stroke-width="1.8" />
            <line :x1="cursorFullX" y1="3" :x2="cursorFullX" :y2="fullH - 3" stroke="#48b0da" stroke-width="2" />
          </svg>
        </div>

        <div>
          <div class="mb-0.5 flex justify-between text-[9.5px] text-[#697276]">
            <span>Sliding 2 ms lag zoom ({{ zoomWindow.startMs.toFixed(0) }}–{{ zoomWindow.endMs.toFixed(0) }} ms)</span>
            <span class="font-semibold text-[#8f4841]">1-step (2 ms) shift</span>
          </div>
          <svg :viewBox="`0 0 ${fullW} ${fullH}`" class="w-full rounded border border-[#c1c9ce] bg-[#eff1f2]/55">
            <path :d="zoomWindow.ctrlPath" fill="none" stroke="#193d51" stroke-width="1.5" stroke-dasharray="4 3" />
            <path :d="zoomWindow.dmPath" fill="none" stroke="#cf7970" stroke-width="2.1" />
            <line :x1="zoomWindow.cx" y1="3" :x2="zoomWindow.cx" :y2="fullH - 3" stroke="#48b0da" stroke-width="2" />
            <circle :cx="zoomWindow.cx" :cy="zoomWindow.cyDm" r="3.8" fill="#cf7970" stroke="#19272e" stroke-width="1" />
            <circle :cx="zoomWindow.cx" :cy="zoomWindow.cyCtrl" r="3.2" fill="#193d51" />
          </svg>
        </div>

        <div class="space-y-0.5 text-[10.5px]">
          <div class="flex justify-between">
            <span class="font-semibold text-[#8f4841]">● Applied mirror <M t="c_0(t)" />:</span>
            <span class="font-mono font-bold text-[#8f4841]">{{ curDm.toFixed(1) }} nm RMS</span>
          </div>
          <div class="flex justify-between">
            <span class="font-semibold text-[#193d51]">--- Emitted <M t="u_0(t)" /> (+2 ms):</span>
            <span class="font-mono font-bold text-[#193d51]">{{ curCtrl.toFixed(1) }} nm RMS</span>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
