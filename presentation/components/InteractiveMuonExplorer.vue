<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import M from './M.vue'

// Interactive parameters
const skewKappa = ref(35) // Condition ratio sigma_1 / sigma_4 of the gradient/curvature
const nsSteps = ref(5) // Quintic Newton-Schulz iterations (0 = raw momentum, 5 = converged UV^T)
const animStep = ref(26)
const maxSteps = 26
const playing = ref(false)
let timer: ReturnType<typeof setInterval> | null = null

function playTrajectory() {
  if (playing.value) {
    playing.value = false
    if (timer) clearInterval(timer)
    timer = null
    return
  }
  animStep.value = 0
  playing.value = true
  timer = setInterval(() => {
    if (animStep.value < maxSteps) {
      animStep.value++
    }
    else {
      playing.value = false
      if (timer) clearInterval(timer)
      timer = null
    }
  }, 110)
}

watch([skewKappa, nsSteps], () => {
  if (!playing.value) animStep.value = maxSteps
})

onUnmounted(() => {
  if (timer) clearInterval(timer)
})

// Two dense 4x4 orthogonal matrices U, V so every singular mode u_i v_i^T spans all 16 entries W_ab!
const U: number[][] = [
  [0.5, 0.5, 0.5, 0.5],
  [0.5, -0.5, 0.5, -0.5],
  [0.5, 0.5, -0.5, -0.5],
  [0.5, -0.5, -0.5, 0.5],
]
// Orthogonal Householder reflection I - 2 h h^T with h = [0.6, 0.5, 0.4, -0.46904]^T (||h|| = 1)
const hVec = [0.6, 0.5, 0.4, -Math.sqrt(1 - 0.36 - 0.25 - 0.16)]
const V: number[][] = Array.from({ length: 4 }, (_, i) =>
  Array.from({ length: 4 }, (__, j) => (i === j ? 1 : 0) - 2 * hVec[i] * hVec[j]),
)

function matMul4(A: number[][], B: number[][]): number[][] {
  const C = Array.from({ length: 4 }, () => [0, 0, 0, 0])
  for (let i = 0; i < 4; i++) {
    for (let k = 0; k < 4; k++) {
      const aik = A[i][k]
      for (let j = 0; j < 4; j++) C[i][j] += aik * B[k][j]
    }
  }
  return C
}

function matT4(A: number[][]): number[][] {
  return Array.from({ length: 4 }, (_, i) => Array.from({ length: 4 }, (__, j) => A[j][i]))
}

function frobNorm4(A: number[][]): number {
  let s = 0
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < 4; j++) s += A[i][j] * A[i][j]
  return Math.sqrt(s)
}

// Monotonic quintic Newton-Schulz polynomial X_{k+1} = 1.875 X_k - 1.25 X_k(X_k^T X_k) + 0.375 X_k(X_k^T X_k)^2 -> exact UV^T (all sigma_i -> 1.0)
function newtonSchulz(G: number[][], steps: number): number[][] {
  const nrm = Math.max(frobNorm4(G), 1e-8)
  let X = G.map(r => r.map(v => v / nrm))
  if (steps === 0) return X
  const a = 1.875
  const b = -1.25
  const c = 0.375
  for (let st = 0; st < steps; st++) {
    const XtX = matMul4(matT4(X), X)
    const XtX2 = matMul4(XtX, XtX)
    const comb = Array.from({ length: 4 }, (_, i) =>
      Array.from({ length: 4 }, (__, j) => (i === j ? a : 0) + b * XtX[i][j] + c * XtX2[i][j]),
    )
    X = matMul4(X, comb)
  }
  return X
}

function singularProjections(M: number[][]): number[] {
  const UtMV = matMul4(matMul4(matT4(U), M), V)
  const vals = [0, 1, 2, 3].map(i => Math.abs(UtMV[i][i]))
  const mx = Math.max(...vals, 1e-8)
  return vals.map(v => v / mx)
}

// Panel 1: Compare singular step spectrum of Raw Momentum, Elementwise AdamW, and Muon (k NS steps)
const spectrumComparison = computed(() => {
  const k = skewKappa.value
  const sigmas = [1.0, Math.pow(1 / k, 0.33), Math.pow(1 / k, 0.67), 1 / k]
  const D = Array.from({ length: 4 }, (_, i) => Array.from({ length: 4 }, (__, j) => (i === j ? sigmas[i] : 0)))
  const M = matMul4(matMul4(U, D), matT4(V))

  // Elementwise AdamW step M_ab / sqrt(v_ab): because sigma_1 dominates every entry W_ab, sigma_2..sigma_4 stay suppressed!
  const adamStep = M.map(row => row.map(v => v / Math.sqrt(v * v + 1e-4)))
  const muonStep = newtonSchulz(M, nsSteps.value * 2)

  return {
    raw: singularProjections(M),
    adamw: singularProjections(adamStep),
    muon: singularProjections(muonStep),
  }
})

// Panel 2: Run REAL 4x4 matrix optimization L(W) = 1/2 sum_i kappa_i (u_i^T W v_i)^2 from initial W0
const optimizationSim = computed(() => {
  const k = skewKappa.value
  const curvatures = [k, Math.pow(k, 0.66), Math.pow(k, 0.33), 1.0]

  function gradW(W: number[][]): { G: number[][], s1: number, s4: number, loss: number } {
    const S = matMul4(matMul4(matT4(U), W), V)
    let loss = 0
    const Gdiag = Array.from({ length: 4 }, () => [0, 0, 0, 0])
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        const c = i === j ? curvatures[i] : 4.0
        loss += 0.5 * c * S[i][j] * S[i][j]
        Gdiag[i][j] = c * S[i][j]
      }
    }
    return {
      G: matMul4(matMul4(U, Gdiag), matT4(V)),
      s1: S[0][0],
      s4: S[3][3],
      loss,
    }
  }

  // Start at steep mode s1 = 0.78 and flat mode s4 = 0.88
  const S0 = [
    [0.78, 0, 0, 0],
    [0, 0.5, 0, 0],
    [0, 0, -0.4, 0],
    [0, 0, 0, 0.88],
  ]
  let wAdam = matMul4(matMul4(U, S0), matT4(V))
  let mAdam = Array.from({ length: 4 }, () => [0, 0, 0, 0])
  let vAdam = Array.from({ length: 4 }, () => [0, 0, 0, 0])

  let wMuon = wAdam.map(r => [...r])
  let mMuon = Array.from({ length: 4 }, () => [0, 0, 0, 0])

  const adamPts: { s1: number, s4: number, loss: number }[] = []
  const muonPts: { s1: number, s4: number, loss: number }[] = []

  const lrAdam = 0.13
  const lrMuon = 0.068

  for (let t = 0; t <= maxSteps; t++) {
    const ga = gradW(wAdam)
    const gm = gradW(wMuon)
    adamPts.push({ s1: ga.s1, s4: ga.s4, loss: ga.loss })
    muonPts.push({ s1: gm.s1, s4: gm.s4, loss: gm.loss })

    // Elementwise AdamW update: v_ab gets inflated by steep mode s1^2*kappa^2 across all 16 entries -> zig-zags on s1 & stalls on s4!
    const b1 = 0.85
    const b2 = 0.95
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        mAdam[i][j] = b1 * mAdam[i][j] + (1 - b1) * ga.G[i][j]
        vAdam[i][j] = b2 * vAdam[i][j] + (1 - b2) * ga.G[i][j] * ga.G[i][j]
        const mh = mAdam[i][j] / (1 - Math.pow(b1, t + 1))
        const vh = vAdam[i][j] / (1 - Math.pow(b2, t + 1))
        wAdam[i][j] -= lrAdam * (mh / (Math.sqrt(vh) + 1e-6))
      }
    }

    // Muon update (damped momentum + Newton-Schulz semi-orthogonalization + cosine decay)
    const mu = 0.45
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        mMuon[i][j] = mu * mMuon[i][j] + gm.G[i][j]
      }
    }
    const ortho = newtonSchulz(mMuon, nsSteps.value * 2)
    const stepScale = lrMuon * (1 - 0.65 * (t / maxSteps))
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        wMuon[i][j] -= stepScale * ortho[i][j]
      }
    }
  }

  return { adamPts, muonPts }
})

const landW = 268
const landH = 148
function toLandX(s4: number) {
  return 34 + ((s4 - (-0.12)) / 1.1) * (landW - 48)
}
function toLandY(s1: number) {
  return landH / 2 - (s1 / 0.95) * (landH / 2 - 12)
}

function buildTrajPath(pts: { s1: number, s4: number }[], count: number) {
  return pts
    .slice(0, count + 1)
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toLandX(p.s4).toFixed(1)} ${toLandY(p.s1).toFixed(1)}`)
    .join(' ')
}

const contourEllipses = computed(() => {
  const kRatio = Math.sqrt(Math.min(skewKappa.value, 60))
  return [0.2, 0.45, 0.72, 1.0].map(level => ({
    rx: (level / 1.1) * (landW - 48),
    ry: Math.max(5, ((level / kRatio) / 0.95) * (landH / 2 - 12)),
  }))
})

const curAdam = computed(() => optimizationSim.value.adamPts[animStep.value] ?? optimizationSim.value.adamPts[0])
const curMuon = computed(() => optimizationSim.value.muonPts[animStep.value] ?? optimizationSim.value.muonPts[0])
</script>

<template>
  <div
    class="rounded-xl border border-[#c1c9ce] bg-[#eff1f2] p-3 shadow-sm"
    @click.stop
    @pointerdown.stop
  >
    <!-- Top Controls -->
    <div class="mb-2.5 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#c1c9ce] bg-white px-3 py-1.5">
      <button
        class="rounded-md bg-[#193d51] px-3 py-1 text-xs font-bold text-white transition hover:bg-[#48b0da] hover:text-[#19272e]"
        @click="playTrajectory"
      >
        {{ playing ? '⏸ Pause' : '▶ Replay optimizer steps' }}
      </button>

      <div class="flex flex-1 items-center gap-2">
        <span class="text-[11px] font-bold text-[#193d51]">Spectral skew <M t="\sigma_1 / \sigma_{\min}" />:</span>
        <input v-model.number="skewKappa" type="range" min="5" max="60" step="5" class="h-1.5 flex-1 cursor-pointer accent-[#cf7970]" />
        <span class="w-10 font-mono text-xs font-bold text-[#8f4841]">{{ skewKappa }}×</span>
      </div>

      <div class="flex items-center gap-1">
        <span class="text-[11px] font-bold text-[#193d51]">Newton–Schulz steps:</span>
        <button
          v-for="st in [0, 1, 2, 3, 5]"
          :key="st"
          class="rounded px-2 py-0.5 text-[10.5px] font-bold transition"
          :class="nsSteps === st ? 'bg-[#48b0da] text-[#19272e]' : 'bg-[#eff1f2] text-[#697276]'"
          @click="nsSteps = st"
        >
          <M :t="`k=${st}`" />
        </button>
      </div>
    </div>

    <!-- 3 Live Synchronized Panels -->
    <div class="grid grid-cols-3 gap-3">
      <!-- Panel 1: Singular Value Spectrum of Update Matrix -->
      <div class="flex flex-col justify-between rounded-lg border border-[#c1c9ce] bg-white p-2.5">
        <div class="text-center text-xs font-bold text-[#193d51]">
          1. Update Singular Values (<M t="\sigma_1 \dots \sigma_4" />)
        </div>

        <div class="my-1 flex h-[126px] items-end justify-around gap-2 rounded border border-[#eff1f2] bg-[#eff1f2]/50 px-3 pt-4 pb-2">
          <div
            v-for="idx in [0, 1, 2, 3]"
            :key="`sv-${idx}`"
            class="flex flex-1 flex-col items-center gap-1"
          >
            <div class="flex h-[94px] w-full items-end justify-center gap-1">
              <div
                class="w-2.5 rounded-t-xs bg-[#777d82] transition-all duration-200"
                :style="{ height: `${Math.max(4, spectrumComparison.raw[idx] * 90)}px` }"
                title="Raw momentum M_t"
              />
              <div
                class="w-2.5 rounded-t-xs bg-[#cf7970] transition-all duration-200"
                :style="{ height: `${Math.max(4, spectrumComparison.adamw[idx] * 90)}px` }"
                title="Elementwise AdamW"
              />
              <div
                class="w-2.5 rounded-t-xs bg-[#48b0da] transition-all duration-200"
                :style="{ height: `${Math.max(4, spectrumComparison.muon[idx] * 90)}px` }"
                title="Muon Newton-Schulz"
              />
            </div>
            <span class="text-[10px] font-bold text-[#193d51]"><M :t="`\\sigma_${idx + 1}`" /></span>
          </div>
        </div>

        <div class="flex justify-center gap-2.5 text-[10px] font-semibold">
          <span class="text-[#4a5156]">■ Raw <M t="M_t" /></span>
          <span class="text-[#8f4841]">■ AdamW</span>
          <span class="text-[#193d51]">■ Muon (<M :t="`k=${nsSteps}`" />)</span>
        </div>
      </div>

      <!-- Panel 2: Live 2D Loss Canyon Trajectory (Steep Mode s1 vs Flat Mode s4) -->
      <div class="flex flex-col justify-between rounded-lg border border-[#c1c9ce] bg-white p-2.5">
        <div class="text-center text-xs font-bold text-[#193d51]">
          2. Coupled Matrix Canyon (<M t="s_1" /> steep vs. <M t="s_4" /> flat)
        </div>

        <svg :viewBox="`0 0 ${landW} ${landH}`" class="my-0.5 w-full rounded border border-[#c1c9ce] bg-[#f8fafb]">
          <defs>
            <clipPath id="land-clip">
              <rect x="0" y="0" :width="landW" :height="landH" />
            </clipPath>
          </defs>
          <g clip-path="url(#land-clip)">
            <ellipse
              v-for="(el, ei) in contourEllipses"
              :key="`el-${ei}`"
              :cx="toLandX(0)"
              :cy="toLandY(0)"
              :rx="el.rx"
              :ry="el.ry"
              fill="none"
              stroke="#c7d6de"
              stroke-width="1"
            />
            <line x1="0" :y1="toLandY(0)" :x2="landW" :y2="toLandY(0)" stroke="#dee2e5" stroke-dasharray="3 2" />
            <line :x1="toLandX(0)" y1="0" :x2="toLandX(0)" :y2="landH" stroke="#dee2e5" stroke-dasharray="3 2" />

            <!-- Optimum star -->
            <circle :cx="toLandX(0)" :cy="toLandY(0)" r="4.5" fill="#f4d84f" stroke="#19272e" stroke-width="1.2" />

            <!-- AdamW zig-zag & stalled trajectory -->
            <path :d="buildTrajPath(optimizationSim.adamPts, animStep)" fill="none" stroke="#cf7970" stroke-width="1.9" />
            <circle :cx="toLandX(curAdam.s4)" :cy="toLandY(curAdam.s1)" r="3.5" fill="#cf7970" stroke="#19272e" stroke-width="0.8" />

            <!-- Muon orthogonalized trajectory -->
            <path :d="buildTrajPath(optimizationSim.muonPts, animStep)" fill="none" stroke="#193d51" stroke-width="2.3" />
            <circle :cx="toLandX(curMuon.s4)" :cy="toLandY(curMuon.s1)" r="3.8" fill="#48b0da" stroke="#19272e" stroke-width="1" />
          </g>
        </svg>

        <div class="flex justify-between font-mono text-[10px]">
          <span class="font-bold text-[#8f4841]">● AdamW loss: {{ curAdam.loss.toFixed(3) }}</span>
          <span class="font-bold text-[#193d51]">● Muon loss: {{ curMuon.loss.toFixed(3) }}</span>
        </div>
      </div>

      <!-- Panel 3: Why Elementwise Scaling Fails & How Muon Fixes It -->
      <div class="flex flex-col justify-between rounded-lg border border-[#c1c9ce] bg-white p-2.5 text-[10.6px] leading-snug text-[#19272e]">
        <div class="text-xs font-bold text-[#193d51]">
          3. Why Elementwise Scaling Stalls
        </div>
        <ul class="space-y-1.5 pl-3.5">
          <li><strong>Token mixing couples coordinates:</strong> when singular vectors <M t="u_i, v_i" /> span all entries <M t="W_{ab}" />, the dominant mode <M t="\sigma_1" /> inflates <M t="v_{ab}" /> everywhere — so <code>AdamW</code> zig-zags vertically on <M t="s_1" /> while starving subtle mode <M t="s_4" />!</li>
          <li><strong>Click <M t="k = 0 \to 5" /> above:</strong> Newton–Schulz matmuls lift <M t="\sigma_2 \dots \sigma_4 \to 1" /> (<M t="U V^\top" />) so both steep and flat wavefront subspaces converge together.</li>
        </ul>
        <div class="rounded bg-[#cdeaf5]/70 px-2 py-1 font-mono text-[9.8px] text-[#193d51]">
          Muon: 2D block weights · AdamW: 1D norms, IDs &amp; heads
        </div>
      </div>
    </div>
  </div>
</template>
