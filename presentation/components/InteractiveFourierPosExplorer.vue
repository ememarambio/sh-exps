<script setup lang="ts">
import { computed, ref } from 'vue'
import manifest from '../data/interactive_manifest.json'
import { renderInlineMath } from '../utils/math'
import M from './M.vue'

const mask32: number[][] = manifest.illuminated_mask_32
const grid = 32
const allBands = [0.5, 1, 2, 4, 8]

// -1 = Raw linear (x, y) only (rank-2 planar ramp failure!), 0..4 = dyadic cutoff f <= 0.5, 1, 2, 4, 8
const cutoffMode = ref<number>(4)
const selRow = ref(20)
const selCol = ref(20)
const consumerStage = ref<0 | 1 | 2>(0)

function cellCenter(idx: number) {
  return -1 + (idx + 0.5) * (2 / grid)
}

function fourier1D(coord: number, maxIdx: number): number[] {
  const out: number[] = []
  for (let i = 0; i <= maxIdx; i++) {
    const f = allBands[i]
    const ang = 2 * Math.PI * f * coord
    out.push(Math.sin(ang))
    if (f < 8) out.push(Math.cos(ang))
  }
  return out
}

const selX = computed(() => cellCenter(selCol.value))
const selY = computed(() => cellCenter(selRow.value))

// Map [0..1] response to crisp light-palette heatmap (cool mist -> cyan -> gold -> coral peak)
function heatColor(val: number) {
  const t = Math.max(0, Math.min(1, val))
  if (t < 0.45) {
    const u = t / 0.45
    const r = Math.round(236 - u * 130)
    const g = Math.round(242 - u * 35)
    const b = Math.round(246 - u * 16)
    return `rgb(${r}, ${g}, ${b})`
  }
  if (t < 0.8) {
    const u = (t - 0.45) / 0.35
    const r = Math.round(106 + u * 138)
    const g = Math.round(207 + u * 9)
    const b = Math.round(230 - u * 151)
    return `rgb(${r}, ${g}, ${b})`
  }
  const u = (t - 0.8) / 0.2
  const r = Math.round(244 - u * 37)
  const g = Math.round(216 - u * 95)
  const b = Math.round(79 + u * 33)
  return `rgb(${r}, ${g}, ${b})`
}

// Compute 2D pupil localization map: contrasts Raw Linear (x, y) planar ramp vs Multi-Band Fourier localization
const pupilCells = computed(() => {
  const mode = cutoffMode.value
  const xStar = selX.value
  const yStar = selY.value
  const refFx = mode >= 0 ? fourier1D(xStar, mode) : []
  const refFy = mode >= 0 ? fourier1D(yStar, mode) : []

  const cells: { r: number, c: number, illum: boolean, fill: string }[] = []
  for (let r = 0; r < grid; r++) {
    const y = cellCenter(r)
    const fy = mode >= 0 ? fourier1D(y, mode) : []
    for (let c = 0; c < grid; c++) {
      const illum = mask32[r]?.[c] === 1
      if (!illum) {
        cells.push({ r, c, illum: false, fill: '#dee2e5' })
        continue
      }
      const x = cellCenter(c)
      let resp = 0
      if (mode === -1) {
        // Best single linear unit w^T [x, y] aligned with (x*, y*): monotonic ramp, peaks at pupil boundary!
        const nrm = Math.max(Math.hypot(xStar, yStar), 0.2)
        const lin = (x * xStar + y * yStar) / nrm
        resp = 1 / (1 + Math.exp(-2.6 * lin))
      }
      else {
        const fx = fourier1D(x, mode)
        let distSq = 0
        for (let k = 0; k < fx.length; k++) {
          const dx = fx[k] - refFx[k]
          const dy = fy[k] - refFy[k]
          distSq += dx * dx + dy * dy
        }
        // Normalized 2D feature-space Gaussian readout (what W_pos + MLP/QK can resolve)
        const scale = Math.max(fx.length * 0.17, 0.25)
        resp = Math.exp(-distSq / scale)
      }
      cells.push({ r, c, illum: true, fill: heatColor(resp) })
    }
  }
  return cells
})

// Build 1D sinusoidal wave SVG paths across x in [-1, 1] for all 5 dyadic bands
const waveW = 260
const waveH = 26
const waveRows = computed(() => {
  return allBands.map((f, bIdx) => {
    const active = cutoffMode.value >= bIdx
    const ptsSin: string[] = []
    const ptsCos: string[] = []
    const nPts = 96
    for (let s = 0; s <= nPts; s++) {
      const u = s / nPts
      const x = -1 + 2 * u
      const px = 8 + u * (waveW - 16)
      const sy = waveH / 2 - Math.sin(2 * Math.PI * f * x) * (waveH * 0.38)
      ptsSin.push(`${s === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${sy.toFixed(1)}`)
      if (f < 8) {
        const cy = waveH / 2 - Math.cos(2 * Math.PI * f * x) * (waveH * 0.38)
        ptsCos.push(`${s === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${cy.toFixed(1)}`)
      }
    }
    const curX = 8 + ((selX.value + 1) / 2) * (waveW - 16)
    const valSin = Math.sin(2 * Math.PI * f * selX.value)
    const curY = waveH / 2 - valSin * (waveH * 0.38)
    return {
      f,
      bIdx,
      active,
      sinPath: ptsSin.join(' '),
      cosPath: ptsCos.join(' '),
      curX,
      curY,
      valSin,
    }
  })
})

const consumers = [
  {
    tag: '1 · Here in Stage 1 (Spot Tokens)',
    where: 'Spot vector: $x_i = W_{\\text{patch}}\\,\\operatorname{asinh}(I_i) + W_{\\text{pos}}\\Phi(x_i, y_i)$',
    why: '236 dark tiles are dropped before attention, so list index $\\ne$ pupil location. Adding $W_{\\text{pos}}\\Phi(x_i, y_i)$ stamps exact 2D subaperture coordinates onto each spot vector.',
  },
  {
    tag: '2 · Kept Across Time (Stage 2)',
    where: 'Unit gain ($g_0 = 1.0$) into 1D time blocks',
    why: 'In Stage 2, cross-frame attention rotates only time $t$. Because $\\Phi(x_i, y_i)$ is embedded inside the token content, every token retains its 2D pupil identity across frames.',
  },
  {
    tag: '3 · Reused at Readout (Stage 3)',
    where: 'Same 18-term $\\Phi(x, y)$ module in Decoders',
    why: 'In Stage 3, we reuse this exact coordinate basis to distinguish uniform $8 \\times 8$ pupil-tile queries and to tag pupil locations on memory keys $K$.',
  },
]
</script>

<template>
  <div
    class="rounded-xl border border-[#c1c9ce] bg-[#eff1f2] p-3 shadow-sm"
    @click.stop
    @pointerdown.stop
  >
    <!-- Top Frequency Basis Selector -->
    <div class="mb-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#c1c9ce] bg-white px-3 py-1.5">
      <div class="flex flex-wrap items-center gap-1">
        <span class="mr-1 text-xs font-bold text-[#193d51]">Spatial basis:</span>
        <button
          class="rounded px-2 py-0.5 text-[10.5px] font-bold transition"
          :class="cutoffMode === -1
            ? 'bg-[#cf7970] text-white shadow-xs'
            : 'bg-[#fcf7f5] text-[#8f4841] border border-[#f0cfc9] hover:bg-[#f0cfc9]'"
          @click="cutoffMode = -1"
        >
          Raw linear <M t="(x, y)" /> only
        </button>
        <button
          v-for="(b, bIdx) in allBands"
          :key="b"
          class="rounded px-2 py-0.5 text-[10.5px] font-bold transition"
          :class="cutoffMode === bIdx
            ? 'bg-[#193d51] text-white shadow-xs'
            : 'bg-[#eff1f2] text-[#19272e] hover:bg-[#cdeaf5]'"
          @click="cutoffMode = bIdx"
        >
          <M :t="b === 8 ? 'f \\le 8\\text{ (Nyquist)}' : `f \\le ${b}`" />
        </button>
      </div>
      <div class="text-[10.5px] text-[#193d51]">
        Target subap: <strong>({{ selCol }}, {{ selRow }})</strong> · <M :t="`(x^*, y^*) = (${selX.toFixed(2)}, ${selY.toFixed(2)})`" />
      </div>
    </div>

    <div class="grid grid-cols-3 gap-3">
      <!-- Panel 1: 1D Coarse-to-Fine Vernier Harmonics -->
      <div class="flex flex-col justify-between rounded-lg border border-[#c1c9ce] bg-white p-2.5">
        <div class="text-center text-xs font-bold text-[#193d51]">
          1. Coarse-to-Fine 1D Waves on <M t="x \in [-1, 1]" />
        </div>
        <div class="my-1 space-y-1">
          <div
            v-for="w in waveRows"
            :key="w.f"
            class="flex items-center gap-1.5"
            :class="w.active ? 'opacity-100' : 'opacity-35'"
          >
            <span class="w-10 text-right text-[9.5px] font-bold text-[#193d51]">
              <M :t="`f=${w.f}`" />
            </span>
            <svg :viewBox="`0 0 ${waveW} ${waveH}`" class="h-[25px] flex-1 rounded bg-[#eff1f2]/70">
              <line x1="8" :y1="waveH / 2" :x2="waveW - 8" :y2="waveH / 2" stroke="#c1c9ce" stroke-width="0.7" />
              <path v-if="w.cosPath" :d="w.cosPath" fill="none" stroke="#9e8ac7" stroke-width="1.1" stroke-dasharray="2 2" />
              <path :d="w.sinPath" fill="none" :stroke="w.active ? '#193d51' : '#777d82'" stroke-width="1.6" />
              <line :x1="w.curX" y1="2" :x2="w.curX" :y2="waveH - 2" stroke="#cf7970" stroke-width="1.4" />
              <circle v-if="w.active" :cx="w.curX" :cy="w.curY" r="2.8" fill="#cf7970" />
            </svg>
          </div>
        </div>
        <div class="text-center text-[10px] text-[#697276]">
          Solid: <M t="\sin(2\pi f x)" /> · Dashed: <M t="\cos(2\pi f x)" /> (<M t="f=0.5" /> global → <M t="f=8" /> pitch)
        </div>
      </div>

      <!-- Panel 2: 2D Spatial Localization on 32x32 Subaru Pupil -->
      <div class="flex flex-col items-center justify-between rounded-lg border border-[#c1c9ce] bg-white p-2.5">
        <div class="text-center text-xs font-bold text-[#193d51]">
          2. Click Pupil: 2D Spatial Resolution
        </div>
        <svg viewBox="0 0 32 32" class="my-1 h-[152px] w-[152px] rounded border border-[#19272e]">
          <rect
            v-for="cell in pupilCells"
            :key="`p-${cell.r}-${cell.c}`"
            :x="cell.c"
            :y="31 - cell.r"
            width="1"
            height="1"
            :fill="cell.fill"
            :class="cell.illum ? 'cursor-pointer' : ''"
            @click="cell.illum && (selRow = cell.r, selCol = cell.c)"
          />
          <rect
            :x="selCol - 0.12"
            :y="31 - selRow - 0.12"
            width="1.24"
            height="1.24"
            fill="none"
            stroke="#19272e"
            stroke-width="0.35"
          />
        </svg>
        <div class="text-center text-[10px] leading-tight" :class="cutoffMode === -1 ? 'font-bold text-[#8f4841]' : 'text-[#697276]'">
          <span v-if="cutoffMode === -1">Raw linear <M t="w^\top [x, y]" /> is a flat tilt — it CANNOT isolate an interior subaperture!</span>
          <span v-else>Dyadic bands resolve a circular {{ [16, 8, 4, 2, 1][cutoffMode] }}-subaperture neighborhood around <strong>({{ selCol }}, {{ selRow }})</strong>.</span>
        </div>
      </div>

      <!-- Panel 3: Where & How FourierPosEmbed Is Used -->
      <div class="flex flex-col justify-between rounded-lg border border-[#c1c9ce] bg-white p-2.5">
        <div class="text-xs font-bold text-[#193d51]">
          3. How <M t="\Phi(x, y)" /> Flows Through the Model
        </div>
        <div class="my-1 flex flex-col gap-1">
          <button
            v-for="(c, ci) in consumers"
            :key="c.tag"
            class="rounded border px-2 py-1 text-left text-[10.5px] font-bold transition"
            :class="consumerStage === ci
              ? 'border-[#193d51] bg-[#cdeaf5] text-[#193d51]'
              : 'border-[#dee2e5] bg-[#eff1f2] text-[#697276] hover:text-[#19272e]'"
            @click="consumerStage = ci as 0 | 1 | 2"
            v-html="renderInlineMath(c.tag)"
          />
        </div>
        <div class="rounded bg-[#eff1f2] p-2 text-[10.5px] leading-snug text-[#19272e]">
          <div
            class="mb-1 text-[10px] font-bold text-[#193d51]"
            v-html="renderInlineMath(consumers[consumerStage].where)"
          />
          <div v-html="renderInlineMath(consumers[consumerStage].why)" />
        </div>
      </div>
    </div>
  </div>
</template>
