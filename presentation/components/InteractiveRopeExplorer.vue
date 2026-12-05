<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import manifest from '../data/interactive_manifest.json'
import M from './M.vue'

const mask32: number[][] = manifest.illuminated_mask_32
const grid = 32

const domain = ref<'spatial' | 'temporal'>('spatial')
const singleFreqOnly = ref(false)
const lockDelta = ref(false)
const pairIdx = ref(3) // 0..5 -> m = 1..6 (default m = 4 so rotation speed is easy to see)

watch(singleFreqOnly, (one) => {
  if (one) pairIdx.value = 5
})

// 2D Spatial state: Query i at (qCol, qRow), Key j at (kCol, kRow), Head target offset (targetDx, 0)
const qCol = ref(18)
const qRow = ref(19)
const kCol = ref(15) // initial Delta x = -3 vs targetDx = -5 -> clear ~34 deg wedge on load!
const kRow = ref(19)
const targetDx = ref(-5)
const targetDy = 0

// 1D Temporal state: Query frame t_i, Key frame t_j, Head target lag dt* in [0..43]
const qFrame = ref(24)
const kFrame = ref(20) // initial Delta t = -4 vs targetDt = -6 -> clear wedge on load!
const targetDt = ref(-6)

function clamp(v: number, lo: number, hi: number) {
  return Math.max(lo, Math.min(hi, v))
}

function onQuerySpatialInput(ev: Event) {
  const nextQ = Number((ev.target as HTMLInputElement).value)
  if (lockDelta.value) {
    const dx = kCol.value - qCol.value
    const nextK = clamp(nextQ + dx, 2, 29)
    qCol.value = nextK - dx
    kCol.value = nextK
    kRow.value = qRow.value
  }
  else {
    qCol.value = nextQ
  }
}

function onKeySpatialInput(ev: Event) {
  kCol.value = Number((ev.target as HTMLInputElement).value)
  kRow.value = qRow.value
}

function onQueryTemporalInput(ev: Event) {
  const nextQ = Number((ev.target as HTMLInputElement).value)
  if (lockDelta.value) {
    const dt = kFrame.value - qFrame.value
    const nextK = clamp(nextQ + dt, 0, 43)
    qFrame.value = nextK - dt
    kFrame.value = nextK
  }
  else {
    qFrame.value = nextQ
  }
}

function onKeyTemporalInput(ev: Event) {
  kFrame.value = Number((ev.target as HTMLInputElement).value)
}

function onPupilCellClick(c: number, r: number) {
  if (lockDelta.value) {
    const dx = kCol.value - qCol.value
    const dy = kRow.value - qRow.value
    qCol.value = clamp(c - dx, 4, 27)
    qRow.value = clamp(r - dy, 4, 27)
    kCol.value = clamp(qCol.value + dx, 1, 30)
    kRow.value = clamp(qRow.value + dy, 1, 30)
  }
  else {
    kCol.value = c
    kRow.value = r
  }
}

function onTimelineBarClick(t: number) {
  if (lockDelta.value) {
    const dt = kFrame.value - qFrame.value
    const nextK = clamp(t, 0, 43)
    const nextQ = clamp(nextK - dt, 4, 39)
    qFrame.value = nextQ
    kFrame.value = clamp(nextQ + dt, 0, 43)
  }
  else {
    kFrame.value = t
  }
}

// 6 geometric RoPE frequencies across normalized domain (matching head_dim/4 = 6 pairs per axis)
const omegas = [0.16, 0.29, 0.52, 0.93, 1.68, 3.02]
const stepScale = 0.32

function ropeKernel1D(delta: number, targetDelta: number, oneFreq: boolean) {
  if (oneFreq) {
    const w = omegas[5]
    return Math.cos(w * (delta - targetDelta) * stepScale)
  }
  let sum = 0
  for (let m = 0; m < omegas.length; m++) {
    sum += Math.cos(omegas[m] * (delta - targetDelta) * stepScale)
  }
  return sum / omegas.length
}

function heatColor(score: number) {
  const t = Math.max(0, Math.min(1, score))
  if (t < 0.5) {
    const u = t / 0.5
    return `rgb(${Math.round(238 - u * 140)}, ${Math.round(243 - u * 35)}, ${Math.round(246 - u * 18)})`
  }
  const u = (t - 0.5) / 0.5
  return `rgb(${Math.round(98 + u * 146)}, ${Math.round(208 + u * 8)}, ${Math.round(228 - u * 155)})`
}

const currentPos = computed(() => {
  if (domain.value === 'spatial') {
    return {
      posI: qCol.value,
      posJ: kCol.value,
      delta: kCol.value - qCol.value,
      tgt: targetDx.value,
    }
  }
  return {
    posI: qFrame.value,
    posJ: kFrame.value,
    delta: kFrame.value - qFrame.value,
    tgt: targetDt.value,
  }
})

// Panel 1: 2D channel-pair rotation for selected pair m in {1..6}
const pairCircle = computed(() => {
  const m = singleFreqOnly.value ? 5 : pairIdx.value
  const w = omegas[m] * stepScale
  const { posI, posJ, tgt } = currentPos.value

  // Base angles from W_Q, W_K: unrotated k has phase offset -tgt * w relative to unrotated q
  const phi0 = 0.38
  const thQ = phi0 + posI * w
  const thK = (phi0 - tgt * w) + posJ * w

  // Signed shortest angle difference in [-pi, pi]
  let dTheta = thK - thQ
  dTheta = Math.atan2(Math.sin(dTheta), Math.cos(dTheta))
  const deg = Math.round((Math.abs(dTheta) * 180) / Math.PI)
  const cosVal = Math.cos(thK - thQ)

  const cx = 74
  const cy = 80
  const rVec = 49
  const rArc = 26

  const qx = cx + rVec * Math.cos(thQ)
  const qy = cy - rVec * Math.sin(thQ)
  const kx = cx + rVec * Math.cos(thK)
  const ky = cy - rVec * Math.sin(thK)

  // Wedge path from thQ to thQ + dTheta
  const arcSteps = 24
  const wedgePts: string[] = [`M ${cx} ${cy}`]
  const arcOnlyPts: string[] = []
  for (let s = 0; s <= arcSteps; s++) {
    const a = thQ + (dTheta * s) / arcSteps
    const ax = (cx + rArc * Math.cos(a)).toFixed(1)
    const ay = (cy - rArc * Math.sin(a)).toFixed(1)
    wedgePts.push(`L ${ax} ${ay}`)
    arcOnlyPts.push(`${s === 0 ? 'M' : 'L'} ${ax} ${ay}`)
  }
  wedgePts.push('Z')

  const midA = thQ + 0.5 * dTheta
  const labelR = 37
  const lx = cx + labelR * Math.cos(midA)
  const ly = cy - labelR * Math.sin(midA)

  return {
    mNum: m + 1,
    cx,
    cy,
    rVec,
    qx,
    qy,
    kx,
    ky,
    wedgePath: Math.abs(dTheta) > 0.02 ? wedgePts.join(' ') : '',
    arcPath: Math.abs(dTheta) > 0.02 ? arcOnlyPts.join(' ') : '',
    lx,
    ly,
    deg,
    cosVal,
  }
})

// Panel 2: Multi-frequency constructive interference curve vs relative offset Delta in [-16..+16]
const kerW = 264
const kerH = 128
const kernelCurves = computed(() => {
  const { delta, tgt } = currentPos.value
  const activeM = singleFreqOnly.value ? 5 : pairIdx.value
  const minD = -16
  const maxD = 16
  const steps = 128

  const xPx = (d: number) => 16 + ((d - minD) / (maxD - minD)) * (kerW - 32)
  const yPx = (val: number) => kerH - 20 - ((val + 1) / 2) * (kerH - 32)

  const indivPaths = omegas.map((w, m) => {
    if (singleFreqOnly.value && m !== 5) return { m, d: '', active: false }
    const pts: string[] = []
    for (let s = 0; s <= steps; s++) {
      const d = minD + ((maxD - minD) * s) / steps
      const v = Math.cos(w * (d - tgt) * stepScale)
      pts.push(`${s === 0 ? 'M' : 'L'} ${xPx(d).toFixed(1)} ${yPx(v).toFixed(1)}`)
    }
    return { m, d: pts.join(' '), active: m === activeM }
  }).filter(item => Boolean(item.d))

  const sumPts: string[] = []
  for (let s = 0; s <= steps; s++) {
    const d = minD + ((maxD - minD) * s) / steps
    const v = ropeKernel1D(d, tgt, singleFreqOnly.value)
    sumPts.push(`${s === 0 ? 'M' : 'L'} ${xPx(d).toFixed(1)} ${yPx(v).toFixed(1)}`)
  }

  const clampedDelta = clamp(delta, minD, maxD)
  const curSumVal = ropeKernel1D(clampedDelta, tgt, singleFreqOnly.value)
  const curPairVal = Math.cos(omegas[activeM] * (clampedDelta - tgt) * stepScale)

  return {
    indivPaths,
    sumPath: sumPts.join(' '),
    zeroX: xPx(0),
    minX: xPx(minD),
    maxX: xPx(maxD),
    peakX: xPx(clamp(tgt, minD, maxD)),
    curX: xPx(clampedDelta),
    curSumY: yPx(curSumVal),
    curPairY: yPx(curPairVal),
    zeroY: yPx(0),
    tgt,
    delta,
    curSumVal,
  }
})

// Panel 3A: 2D Subaru pupil attention map for Query i at (qCol, qRow)
const spatialCells = computed(() => {
  const out: { r: number, c: number, illum: boolean, fill: string }[] = []
  const rawScores: number[] = []
  for (let r = 0; r < grid; r++) {
    for (let c = 0; c < grid; c++) {
      if (mask32[r]?.[c] !== 1) {
        rawScores.push(-999)
      }
      else {
        const dx = c - qCol.value
        const dy = r - qRow.value
        const sx = ropeKernel1D(dx, targetDx.value, singleFreqOnly.value)
        const sy = ropeKernel1D(dy, targetDy, singleFreqOnly.value)
        rawScores.push(0.5 * (sx + sy))
      }
    }
  }
  const maxS = Math.max(...rawScores)
  let idx = 0
  for (let r = 0; r < grid; r++) {
    for (let c = 0; c < grid; c++) {
      const s = rawScores[idx++]
      if (s < -100) {
        out.push({ r, c, illum: false, fill: '#dee2e5' })
      }
      else {
        const weight = Math.exp(4.2 * (s - maxS))
        out.push({ r, c, illum: true, fill: heatColor(weight) })
      }
    }
  }
  return out
})

// Panel 3B: 1D timeline attention strip
const temporalBars = computed(() => {
  const n = 44
  const scores: number[] = []
  for (let t = 0; t < n; t++) {
    scores.push(ropeKernel1D(t - qFrame.value, targetDt.value, singleFreqOnly.value))
  }
  const maxS = Math.max(...scores)
  return scores.map((s, t) => ({
    t,
    w: Math.exp(4.5 * (s - maxS)),
  }))
})
</script>

<template>
  <div
    class="rounded-xl border border-[#c1c9ce] bg-[#eff1f2] p-2.5 shadow-sm"
    @click.stop
    @pointerdown.stop
  >
    <!-- Top Mode & Multi-Frequency Bar -->
    <div class="mb-2 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#c1c9ce] bg-white px-3 py-1">
      <div class="flex items-center gap-1.5">
        <button
          class="rounded px-2.5 py-0.5 text-[10.5px] font-bold transition"
          :class="domain === 'spatial' ? 'bg-[#193d51] text-white' : 'bg-[#eff1f2] text-[#19272e]'"
          @click="domain = 'spatial'"
        >
          2D Pupil RoPE · B4 Frame
        </button>
        <button
          class="rounded px-2.5 py-0.5 text-[10.5px] font-bold transition"
          :class="domain === 'temporal' ? 'bg-[#2f5d55] text-white' : 'bg-[#eff1f2] text-[#19272e]'"
          @click="domain = 'temporal'"
        >
          1D Time RoPE · B7 Cross-frame
        </button>
      </div>

      <div class="flex items-center gap-1.5">
        <span class="text-[10px] font-semibold text-[#697276]">Frequencies:</span>
        <button
          class="rounded px-2 py-0.5 text-[10px] font-bold transition"
          :class="!singleFreqOnly ? 'bg-[#48b0da] text-[#19272e]' : 'bg-[#eff1f2] text-[#697276]'"
          @click="singleFreqOnly = false"
        >
          All 6 pairs <M t="\omega_1\dots\omega_6" /> (localized)
        </button>
        <button
          class="rounded px-2 py-0.5 text-[10px] font-bold transition"
          :class="singleFreqOnly ? 'bg-[#cf7970] text-white' : 'bg-[#eff1f2] text-[#697276]'"
          @click="singleFreqOnly = true"
        >
          Fast <M t="\omega_6" /> only (aliases!)
        </button>
      </div>
    </div>

    <!-- 3-Slider Control Bar: Query i, Key j, Target Offset Delta* -->
    <div class="mb-2 grid grid-cols-3 gap-2.5 rounded-lg border border-[#c1c9ce] bg-white px-3 py-1.5">
      <!-- Slider 1: Query i + Lock Delta toggle -->
      <div v-if="domain === 'spatial'">
        <div class="flex items-center justify-between text-[10.5px] font-bold text-[#193d51]">
          <span>1. Query <M t="i" /> (<M :t="`x_i = ${qCol}`" />)</span>
          <button
            class="rounded border px-1.5 py-0 text-[9.5px] font-bold transition"
            :class="lockDelta ? 'border-[#193d51] bg-[#193d51] text-white' : 'border-[#c1c9ce] bg-[#eff1f2] text-[#193d51]'"
            @click="lockDelta = !lockDelta"
          >
            {{ lockDelta ? 'Locked Δx ✓' : 'Lock Δx' }}
          </button>
        </div>
        <input :value="qCol" type="range" min="6" max="26" step="1" class="mt-1 h-1.5 w-full cursor-pointer accent-[#2176ae]" @input="onQuerySpatialInput" />
      </div>
      <div v-else>
        <div class="flex items-center justify-between text-[10.5px] font-bold text-[#193d51]">
          <span>1. Query <M t="i" /> (<M :t="`t_i = ${qFrame}`" />)</span>
          <button
            class="rounded border px-1.5 py-0 text-[9.5px] font-bold transition"
            :class="lockDelta ? 'border-[#2f5d55] bg-[#2f5d55] text-white' : 'border-[#c1c9ce] bg-[#eff1f2] text-[#2f5d55]'"
            @click="lockDelta = !lockDelta"
          >
            {{ lockDelta ? 'Locked Δt ✓' : 'Lock Δt' }}
          </button>
        </div>
        <input :value="qFrame" type="range" min="8" max="36" step="1" class="mt-1 h-1.5 w-full cursor-pointer accent-[#2176ae]" @input="onQueryTemporalInput" />
      </div>

      <!-- Slider 2: Key j -->
      <div v-if="domain === 'spatial'">
        <div class="flex items-center justify-between text-[10.5px] font-bold text-[#193d51]">
          <span>2. Key <M t="j" /> (<M :t="`x_j = ${kCol}`" />)</span>
          <span class="text-[#b84a39]"><M :t="`\\Delta x = ${kCol - qCol >= 0 ? '+' : ''}${kCol - qCol}`" /></span>
        </div>
        <input :value="kCol" type="range" min="2" max="29" step="1" class="mt-1 h-1.5 w-full cursor-pointer accent-[#cf7970]" @input="onKeySpatialInput" />
      </div>
      <div v-else>
        <div class="flex items-center justify-between text-[10.5px] font-bold text-[#193d51]">
          <span>2. Key <M t="j" /> (<M :t="`t_j = ${kFrame}`" />)</span>
          <span class="text-[#b84a39]"><M :t="`\\Delta t = ${kFrame - qFrame >= 0 ? '+' : ''}${kFrame - qFrame}`" /> ({{ (kFrame - qFrame) * 2 }} ms)</span>
        </div>
        <input :value="kFrame" type="range" min="0" max="43" step="1" class="mt-1 h-1.5 w-full cursor-pointer accent-[#cf7970]" @input="onKeyTemporalInput" />
      </div>

      <!-- Slider 3: Head's Target Offset Delta* -->
      <div v-if="domain === 'spatial'">
        <div class="flex items-center justify-between text-[10.5px] font-bold text-[#193d51]">
          <span>3. Head target <M t="\Delta x^*" /></span>
          <span class="text-[#2f5d55]"><M :t="`\\Delta x^* = ${targetDx >= 0 ? '+' : ''}${targetDx}`" /></span>
        </div>
        <input v-model.number="targetDx" type="range" min="-10" max="10" step="1" class="mt-1 h-1.5 w-full cursor-pointer accent-[#2f5d55]" />
      </div>
      <div v-else>
        <div class="flex items-center justify-between text-[10.5px] font-bold text-[#193d51]">
          <span>3. Head target <M t="\Delta t^*" /></span>
          <span class="text-[#2f5d55]"><M :t="`\\Delta t^* = ${targetDt >= 0 ? '+' : ''}${targetDt}`" /> ({{ targetDt * 2 }} ms)</span>
        </div>
        <input v-model.number="targetDt" type="range" min="-14" max="14" step="1" class="mt-1 h-1.5 w-full cursor-pointer accent-[#2f5d55]" />
      </div>
    </div>

    <!-- 3 Synchronized Panels -->
    <div class="grid grid-cols-3 gap-2.5">
      <!-- Panel 1: Single 2-Channel Pair Rotation Circle -->
      <div class="flex flex-col justify-between rounded-lg border border-[#c1c9ce] bg-white p-2">
        <div>
          <div class="text-center text-[11px] font-bold text-[#193d51]">
            1. Channel Pair <M :t="`m = ${pairCircle.mNum}`" /> of <M t="\tilde{q}_i" /> &amp; <M t="\tilde{k}_j" />
          </div>
          <div class="mt-1 flex items-center justify-center gap-1">
            <span class="text-[9.5px] font-semibold text-[#697276]">Pair <M t="m" />:</span>
            <button
              v-for="m in 6"
              :key="`pm-${m}`"
              :disabled="singleFreqOnly && m !== 6"
              class="rounded px-1.5 py-0 text-[9.5px] font-bold transition"
              :class="(singleFreqOnly ? m === 6 : pairIdx === m - 1)
                ? 'bg-[#48b0da] text-[#19272e]'
                : 'bg-[#eff1f2] text-[#697276] disabled:opacity-35'"
              @click="pairIdx = m - 1"
            >
              {{ m }}
            </button>
          </div>
        </div>

        <div class="my-0.5 flex items-center justify-center gap-2">
          <svg viewBox="0 0 164 156" class="h-[132px] w-[136px] shrink-0">
            <defs>
              <marker id="rope-arrow-q" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#2176ae" />
              </marker>
              <marker id="rope-arrow-k" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#cf7970" />
              </marker>
            </defs>

            <!-- Unit circle & 2-channel axes -->
            <circle :cx="pairCircle.cx" :cy="pairCircle.cy" :r="pairCircle.rVec" fill="#f6f8fa" stroke="#c1c9ce" stroke-width="1.2" />
            <line x1="16" :y1="pairCircle.cy" x2="132" :y2="pairCircle.cy" stroke="#d5dcdf" stroke-width="1" />
            <line :x1="pairCircle.cx" y1="20" :x2="pairCircle.cx" y2="140" stroke="#d5dcdf" stroke-width="1" />
            <text x="135" :y="pairCircle.cy + 3" fill="#697276" style="font-size: 8.5px; font-weight: 700;">ch 1</text>
            <text :x="pairCircle.cx" y="14" text-anchor="middle" fill="#697276" style="font-size: 8.5px; font-weight: 700;">ch 2</text>

            <!-- Shaded angle wedge Delta theta between q_tilde_i and k_tilde_j -->
            <path v-if="pairCircle.wedgePath" :d="pairCircle.wedgePath" fill="#f3c969" fill-opacity="0.38" />
            <path v-if="pairCircle.arcPath" :d="pairCircle.arcPath" fill="none" stroke="#b5841b" stroke-width="1.6" />
            <text
              v-if="pairCircle.deg >= 8"
              :x="pairCircle.lx"
              :y="pairCircle.ly + 3"
              text-anchor="middle"
              fill="#7c580c"
              style="font-size: 8.5px; font-weight: 700;"
            >
              {{ pairCircle.deg }}°
            </text>

            <!-- Rotated Query vector q_tilde_i (blue) & Key vector k_tilde_j (coral) -->
            <line
              :x1="pairCircle.cx"
              :y1="pairCircle.cy"
              :x2="pairCircle.qx"
              :y2="pairCircle.qy"
              stroke="#2176ae"
              stroke-width="3"
              stroke-linecap="round"
              marker-end="url(#rope-arrow-q)"
            />
            <line
              :x1="pairCircle.cx"
              :y1="pairCircle.cy"
              :x2="pairCircle.kx"
              :y2="pairCircle.ky"
              stroke="#cf7970"
              stroke-width="2.8"
              stroke-linecap="round"
              marker-end="url(#rope-arrow-k)"
            />
            <circle :cx="pairCircle.cx" :cy="pairCircle.cy" r="2.4" fill="#193d51" />
          </svg>

          <div class="space-y-1 text-[9.8px] leading-snug text-[#19272e]">
            <div class="flex items-center gap-1 font-bold text-[#2176ae]">
              <span class="inline-block h-2 w-2 rounded-full bg-[#2176ae]" />
              <M :t="domain === 'spatial' ? '\\tilde{q}_i = R(\\omega_m x_i)q_i' : '\\tilde{q}_i = R(\\omega_m t_i)q_i'" />
            </div>
            <div class="flex items-center gap-1 font-bold text-[#b84a39]">
              <span class="inline-block h-2 w-2 rounded-full bg-[#cf7970]" />
              <M :t="domain === 'spatial' ? '\\tilde{k}_j = R(\\omega_m x_j)k_j' : '\\tilde{k}_j = R(\\omega_m t_j)k_j'" />
            </div>
            <div class="rounded border border-[#e3c567] bg-[#fdf5cd] px-1.5 py-0.5 text-[9.5px] font-semibold text-[#6b5410]">
              <div>Angle gap: <strong>{{ pairCircle.deg }}°</strong></div>
              <div><M t="\cos\Delta\theta =" /> <strong>{{ pairCircle.cosVal >= 0 ? '+' : '' }}{{ pairCircle.cosVal.toFixed(2) }}</strong></div>
            </div>
          </div>
        </div>

        <div class="rounded bg-[#eff1f2] px-2 py-1 text-center text-[9.5px] text-[#4c565c]">
          <strong>Try <code>Lock Δ</code> + Slider 1:</strong> both arrows spin, yet <M t="\Delta\theta" /> &amp; <M t="\cos\Delta\theta" /> stay constant! (<M t="v_j" /> is unrotated.)
        </div>
      </div>

      <!-- Panel 2: Constructive Interference Sum vs Offset Delta -->
      <div class="flex flex-col justify-between rounded-lg border border-[#c1c9ce] bg-white p-2">
        <div class="text-center text-[11px] font-bold text-[#193d51]">
          2. Sum Over 6 Pairs vs. <M :t="domain === 'spatial' ? '\\Delta x = x_j - x_i' : '\\Delta t = t_j - t_i'" />
        </div>

        <svg :viewBox="`0 0 ${kerW} ${kerH}`" class="my-0.5 w-full rounded border border-[#dce2e6] bg-[#f6f8fa]">
          <!-- Zero horizontal line & Delta = 0 vertical axis -->
          <line :x1="kernelCurves.minX" :y1="kernelCurves.zeroY" :x2="kernelCurves.maxX" :y2="kernelCurves.zeroY" stroke="#c1c9ce" stroke-width="0.9" />
          <line :x1="kernelCurves.zeroX" y1="10" :x2="kernelCurves.zeroX" :y2="kerH - 18" stroke="#9aa3a8" stroke-dasharray="2 2" stroke-width="0.9" />

          <!-- Target Delta* vertical marker -->
          <line :x1="kernelCurves.peakX" y1="10" :x2="kernelCurves.peakX" :y2="kerH - 18" stroke="#2f5d55" stroke-dasharray="3 2" stroke-width="1.3" />
          <text :x="kernelCurves.peakX" y="9" text-anchor="middle" fill="#2f5d55" style="font-size: 8px; font-weight: 700;">Δ*</text>

          <!-- Individual cosine waves (active pair m highlighted in cyan) -->
          <path
            v-for="item in kernelCurves.indivPaths"
            :key="`ip-${item.m}`"
            :d="item.d"
            fill="none"
            :stroke="item.active ? '#48b0da' : '#8cbcd0'"
            :stroke-opacity="item.active ? 0.95 : 0.32"
            :stroke-width="item.active ? 1.6 : 1.0"
          />

          <!-- 6-pair constructive interference sum -->
          <path :d="kernelCurves.sumPath" fill="none" stroke="#193d51" stroke-width="2.3" />

          <!-- Current Key j offset marker -->
          <line :x1="kernelCurves.curX" y1="12" :x2="kernelCurves.curX" :y2="kerH - 18" stroke="#cf7970" stroke-width="1.2" />
          <circle :cx="kernelCurves.curX" :cy="kernelCurves.curPairY" r="3" fill="#48b0da" stroke="#193d51" stroke-width="0.8" />
          <circle :cx="kernelCurves.curX" :cy="kernelCurves.curSumY" r="4.2" fill="#cf7970" stroke="#ffffff" stroke-width="1.1" />

          <!-- X-axis labels -->
          <text :x="kernelCurves.minX + 4" :y="kerH - 6" fill="#697276" style="font-size: 8px; font-weight: 600;">−16</text>
          <text :x="kernelCurves.zeroX" :y="kerH - 6" text-anchor="middle" fill="#697276" style="font-size: 8px; font-weight: 600;">0</text>
          <text :x="kernelCurves.maxX - 4" :y="kerH - 6" text-anchor="end" fill="#697276" style="font-size: 8px; font-weight: 600;">+16</text>
        </svg>

        <div class="rounded bg-[#eff1f2] px-2 py-1 text-center text-[9.5px] text-[#4c565c]">
          Coral dot = Key <M t="j" /> at <M :t="`\\Delta = ${kernelCurves.delta >= 0 ? '+' : ''}${kernelCurves.delta}`" /> (6-pair mean = <strong>{{ kernelCurves.curSumVal >= 0 ? '+' : '' }}{{ kernelCurves.curSumVal.toFixed(2) }}</strong>; peaks at <M :t="`\\Delta^* = ${kernelCurves.tgt}`" />).
        </div>
      </div>

      <!-- Panel 3: Resulting Shift-Equivariant Softmax Attention Map -->
      <div class="flex flex-col items-center justify-between rounded-lg border border-[#c1c9ce] bg-white p-2">
        <div class="text-center text-[11px] font-bold text-[#193d51]">
          3. Attention Weights <M t="\alpha_{ij}" /> (Click to Move <M t="j" />)
        </div>

        <template v-if="domain === 'spatial'">
          <svg viewBox="0 0 32 32" class="my-0.5 h-[132px] w-[132px] rounded border border-[#19272e]">
            <rect
              v-for="cell in spatialCells"
              :key="`sc-${cell.r}-${cell.c}`"
              :x="cell.c"
              :y="31 - cell.r"
              width="1"
              height="1"
              :fill="cell.fill"
              :class="cell.illum ? 'cursor-pointer' : ''"
              @click="cell.illum && onPupilCellClick(cell.c, cell.r)"
            />
            <!-- Subtle scanline along Query row y_i -->
            <line x1="0" :y1="31 - qRow + 0.5" x2="32" :y2="31 - qRow + 0.5" stroke="#193d51" stroke-opacity="0.28" stroke-dasharray="0.6 0.6" stroke-width="0.2" pointer-events="none" />
            <!-- Query i blue square -->
            <rect :x="qCol - 0.15" :y="31 - qRow - 0.15" width="1.3" height="1.3" fill="none" stroke="#2176ae" stroke-width="0.5" pointer-events="none" />
            <!-- Key j coral circle -->
            <circle :cx="kCol + 0.5" :cy="31 - kRow + 0.5" r="0.72" fill="none" stroke="#cf7970" stroke-width="0.5" pointer-events="none" />
          </svg>
          <div class="w-full rounded bg-[#eff1f2] px-2 py-1 text-center text-[9.5px] text-[#4c565c]">
            <span class="font-bold text-[#2176ae]">Blue box = Query <M t="i" /></span> · <span class="font-bold text-[#b84a39]">Coral ring = Key <M t="j" /></span> (DM tokens use <M t="(0,0)" />).
          </div>
        </template>

        <template v-else>
          <div class="my-1.5 w-full px-1">
            <div class="mb-1 flex justify-between text-[9px] font-semibold text-[#697276]">
              <span>0 ms</span>
              <span class="text-[#2176ae]">Query <M :t="`t_i = ${qFrame * 2}`" /> ms</span>
              <span class="text-[#b84a39]">Key <M :t="`t_j = ${kFrame * 2}`" /> ms</span>
            </div>
            <div class="flex h-[96px] items-end gap-[2px] rounded border border-[#c1c9ce] bg-[#f6f8fa] p-1.5">
              <div
                v-for="b in temporalBars"
                :key="b.t"
                class="flex-1 cursor-pointer rounded-t-xs transition-all duration-150"
                :style="{
                  height: `${Math.max(6, b.w * 78)}px`,
                  backgroundColor: b.t === qFrame
                    ? '#2176ae'
                    : (b.t === kFrame ? '#cf7970' : (b.w > 0.55 ? '#2f5d55' : '#9ebec9')),
                  outline: b.t === kFrame ? '1.5px solid #8f4841' : 'none',
                }"
                @click="onTimelineBarClick(b.t)"
              />
            </div>
          </div>
          <div class="w-full rounded bg-[#eff1f2] px-2 py-1 text-center text-[9.5px] text-[#4c565c]">
            <span class="font-bold text-[#2176ae]">Blue = Query <M t="t_i" /></span> · <span class="font-bold text-[#b84a39]">Coral = Key <M t="t_j" /></span> · Peak tracks <M t="t_i + \Delta t^*" />!
          </div>
        </template>
      </div>
    </div>
  </div>
</template>
