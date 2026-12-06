<script setup>
import { ref, computed, watch, onMounted, onBeforeUnmount } from "vue";
import { drawArrayPlusYUp, ylgnbuRgb } from "../utils/colormaps.js";

const props = defineProps({
  data: { type: Object, required: true },
  media: { type: Object, default: null },
  baseUrl: { type: String, default: "./bundle/" },
});

const slotIdx = ref(props.data.frames.length - 1);
const stackIdx = ref(Math.max(0, props.data.stack_milestones.length - 1));
const playingMicro = ref(false);
const playingStack = ref(false);
const showPhaseQ2S = ref(true);
const q2sTileIdx = ref(0);
const q2sCanvasRef = ref(null);
let microTimer = null;
let stackTimer = null;

function stopMicro() {
  if (microTimer) {
    clearInterval(microTimer);
    microTimer = null;
  }
  playingMicro.value = false;
}

function stopStack() {
  if (stackTimer) {
    clearInterval(stackTimer);
    stackTimer = null;
  }
  playingStack.value = false;
}

function togglePlayMicro() {
  if (playingMicro.value) {
    stopMicro();
  } else {
    playingMicro.value = true;
    microTimer = setInterval(() => {
      slotIdx.value = (slotIdx.value + 1) % props.data.frames.length;
    }, 110);
  }
}

function togglePlayStack() {
  if (props.data.stack_milestones.length <= 1) return;
  if (playingStack.value) {
    stopStack();
  } else {
    playingStack.value = true;
    stackTimer = setInterval(() => {
      stackIdx.value = (stackIdx.value + 1) % props.data.stack_milestones.length;
    }, 240);
  }
}

onBeforeUnmount(() => {
  stopMicro();
  stopStack();
});

const curFrame = computed(() => props.data.frames[slotIdx.value]);
const curStack = computed(
  () => props.data.stack_milestones[Math.min(stackIdx.value, props.data.stack_milestones.length - 1)]
);
const maxIntegrationS = computed(() => {
  const ms = props.data.stack_milestones;
  return ms.length > 0 ? ms[ms.length - 1].integration_s : 0.2;
});
const curRms = computed(() => {
  const fIdx = Math.min(curFrame.value.frame_index, props.data.phase_rms_trace_rad.length - 1);
  return props.data.phase_rms_trace_rad[fIdx];
});

const hasPhaseQ2S = computed(
  () => Boolean(props.data.phase_q2s && Array.isArray(props.data.phase_q2s.tiles) && props.data.phase_q2s.tiles.length > 0)
);
const curQ2STile = computed(() => {
  if (!hasPhaseQ2S.value) return null;
  const tiles = props.data.phase_q2s.tiles;
  return tiles[Math.min(q2sTileIdx.value, tiles.length - 1)];
});
const q2sBoxStyle = computed(() => {
  const tile = curQ2STile.value;
  if (!tile) return {};
  const g = Math.max(1, props.data.phase_q2s.patch_grid);
  const cellPct = 100 / g;
  return {
    tileLeft: `${tile.col * cellPct}%`,
    tileTop: `${(g - 1 - tile.row) * cellPct}%`,
    tileSize: `${cellPct}%`,
    nbhdLeft: `${Math.max(0, tile.col - 2) * cellPct}%`,
    nbhdTop: `${Math.max(0, g - 1 - Math.min(g - 1, tile.row + 2)) * cellPct}%`,
    nbhdWidth: `${(Math.min(g - 1, tile.col + 2) - Math.max(0, tile.col - 2) + 1) * cellPct}%`,
    nbhdHeight: `${(Math.min(g - 1, tile.row + 2) - Math.max(0, tile.row - 2) + 1) * cellPct}%`,
  };
});

function redrawQ2SCanvas() {
  const tile = curQ2STile.value;
  if (!tile || !showPhaseQ2S.value || !q2sCanvasRef.value) return;
  const vmax = Math.max(1e-6, tile.peak_weight);
  drawArrayPlusYUp(q2sCanvasRef.value, tile.attn_grid, 0.0, vmax, ylgnbuRgb, [217, 224, 228]);
}

function onQ2SCanvasClick(evt) {
  if (!hasPhaseQ2S.value || !q2sCanvasRef.value) return;
  const rect = q2sCanvasRef.value.getBoundingClientRect();
  const nx = Math.max(0, Math.min(0.9999, (evt.clientX - rect.left) / Math.max(1, rect.width)));
  const ny = Math.max(0, Math.min(0.9999, (evt.clientY - rect.top) / Math.max(1, rect.height)));
  const g = Math.max(1, props.data.phase_q2s.patch_grid);
  const clickCol = nx * g - 0.5;
  const clickRow = (1 - ny) * g - 0.5;
  let bestIdx = 0;
  let bestDist = Infinity;
  props.data.phase_q2s.tiles.forEach((t, idx) => {
    const d2 = (t.col - clickCol) ** 2 + (t.row - clickRow) ** 2;
    if (d2 < bestDist) {
      bestDist = d2;
      bestIdx = idx;
    }
  });
  q2sTileIdx.value = bestIdx;
}

watch([curQ2STile, showPhaseQ2S], redrawQ2SCanvas, { flush: "post" });
onMounted(redrawQ2SCanvas);

// SVG DM Lag Chart (0..200 ms, nm RMS wavefront OPD)
const dmChart = computed(() => {
  const tArr = props.data.full_time_ms;
  const app = props.data.dm_mode0_applied_opd_nm;
  const ctrl = props.data.dm_mode0_controller_opd_nm;
  const allVals = [...app, ...ctrl];
  const vMin = Math.min(...allVals) - 2;
  const vMax = Math.max(...allVals) + 2;
  const tMin = tArr[0];
  const tMax = Math.max(tMin + 1, tArr[tArr.length - 1]);
  const w = 440;
  const h = 168;
  const padL = 44;
  const padR = 14;
  const padT = 12;
  const padB = 26;
  const sx = (t) => padL + ((t - tMin) / (tMax - tMin)) * (w - padL - padR);
  const sy = (v) => padT + ((vMax - v) / Math.max(1e-6, vMax - vMin)) * (h - padT - padB);
  const mkPath = (ys) =>
    ys.map((v, i) => `${i === 0 ? "M" : "L"}${sx(tArr[i]).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
  return {
    w,
    h,
    padL,
    padR,
    tMin,
    tMax,
    appPath: mkPath(app),
    ctrlPath: mkPath(ctrl),
    cursorX: sx(curFrame.value.time_ms),
    yZero: sy(0),
    vMin: vMin.toFixed(0),
    vMax: vMax.toFixed(0),
  };
});

// SVG 3-Zone Radial Intensity Curve (r in lambda/D): 0.2 s 1-Window vs Stacked T_k
const radChart = computed(() => {
  const rArr = props.data.radial_centers_lam_d;
  const yWin0 = props.data.radial_window0_log10;
  const yTrue = curStack.value.radial_true_log10;
  const yPred = curStack.value.radial_pred_log10;
  const rMax = Math.min(32, rArr[rArr.length - 1]);
  const yMin = -5.6;
  const yMax = -1.0;
  const w = 440;
  const h = 168;
  const padL = 44;
  const padR = 14;
  const padT = 12;
  const padB = 26;
  const sx = (r) => padL + (Math.min(r, rMax) / rMax) * (w - padL - padR);
  const sy = (v) => padT + ((yMax - Math.max(yMin, Math.min(yMax, v))) / (yMax - yMin)) * (h - padT - padB);
  const mkPath = (ys) =>
    rArr
      .map((r, i) => (r <= rMax ? `${i === 0 ? "M" : "L"}${sx(r).toFixed(1)},${sy(ys[i]).toFixed(1)}` : ""))
      .filter(Boolean)
      .join(" ");
  return {
    w,
    h,
    win0Path: mkPath(yWin0),
    truePath: mkPath(yTrue),
    predPath: mkPath(yPred),
    xCore: sx(2.44),
    xNyq: sx(16.0),
    yNeg1: sy(-1.5),
    yNeg3: sy(-3.5),
    yNeg5: sy(-5.2),
    padL,
    padT,
    plotH: h - padT - padB,
    xRight: w - padR,
  };
});

// SVG Bias-Floor Convergence Chart (log10 Off-Axis Hellinger d_H vs Integration Time T)
const convChart = computed(() => {
  const ms = props.data.stack_milestones;
  const w = 440;
  const h = 182;
  const padL = 46;
  const padR = 14;
  const padT = 14;
  const padB = 28;
  const tMin = ms[0].integration_s;
  const tMax = Math.max(tMin + 0.2, ms[ms.length - 1].integration_s);
  const logLo = -2.6; // ~0.0025
  const logHi = -0.5; // ~0.316
  const sx = (t) => padL + ((t - tMin) / (tMax - tMin)) * (w - padL - padR);
  const syLog = (val) => {
    const lv = Math.max(logLo, Math.min(logHi, Math.log10(Math.max(1e-4, val))));
    return padT + ((logHi - lv) / (logHi - logLo)) * (h - padT - padB);
  };
  const mkPath = (key) =>
    ms.map((m, i) => `${i === 0 ? "M" : "L"}${sx(m.integration_s).toFixed(1)},${syLog(m[key]).toFixed(1)}`).join(" ");
  const dots = ms.map((m, idx) => ({
    idx,
    x: sx(m.integration_s),
    y: syLog(m.hellinger_transformer),
  }));
  return {
    w,
    h,
    padL,
    padR,
    padT,
    padB,
    tMin,
    tMax,
    isMulti: ms.length > 1,
    meanPath: mkPath("hellinger_mean_psf"),
    onAxisPath: mkPath("hellinger_on_axis"),
    zdmPath: mkPath("hellinger_zero_dm"),
    trPath: mkPath("hellinger_transformer"),
    dots,
    cursorX: sx(curStack.value.integration_s),
    y1e1: syLog(0.1),
    y3e2: syLog(0.03),
    y1e2: syLog(0.01),
    y4e3: syLog(0.004),
  };
});

function onConvChartClick(evt) {
  const ms = props.data.stack_milestones;
  if (ms.length <= 1) return;
  const svg = evt.currentTarget;
  const rect = svg.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (evt.clientX - rect.left) / Math.max(1, rect.width)));
  const svgX = nx * convChart.value.w;
  const plotW = convChart.value.w - convChart.value.padL - convChart.value.padR;
  const tClick =
    convChart.value.tMin +
    Math.max(0, Math.min(1, (svgX - convChart.value.padL) / Math.max(1, plotW))) *
      (convChart.value.tMax - convChart.value.tMin);
  let best = 0;
  let bestDist = Infinity;
  ms.forEach((m, i) => {
    const d = Math.abs(m.integration_s - tClick);
    if (d < bestDist) {
      bestDist = d;
      best = i;
    }
  });
  stackIdx.value = best;
}
</script>

<template>
  <section id="fig01" class="fig-section">
    <div class="fig-header">
      <div>
        <div class="fig-kicker">Figure 1 · Two-Timescale Closed-Loop Telemetry &amp; Stacking</div>
        <h2 class="fig-title">
          0.2 s Micro-Window Cinema → {{ maxIntegrationS.toFixed(1) }} s Macro-Observation Stack
        </h2>
        <p class="fig-desc">
          Scrub a 100-frame (500 Hz, 2.0 ms) <strong>SPECULA</strong> closed-loop window alongside sequential
          <code>O(1)</code> science stacking across <code>{{ data.stack_num_windows }}</code> windows
          (<code>{{ data.stack_total_frames.toLocaleString() }}</code> frames): unbiased
          <strong>PSF-Reconstruction Transformer</strong> predictions average down speckle variance while
          anisoplanatic, mean-PSF, and 0-DM baselines hit hard systematic bias floors.
        </p>
      </div>
      <div v-if="media" class="media-links">
        <a class="pill-link" :href="baseUrl + media.pdf" target="_blank" rel="noopener">300 DPI PDF</a>
        <a class="pill-link" :href="baseUrl + media.png" target="_blank" rel="noopener">PNG Twin</a>
        <a class="pill-link" :href="baseUrl + media.video" target="_blank" rel="noopener">20 fps MP4</a>
      </div>
    </div>

    <div class="toolbar">
      <div class="toolbar-row">
        <button class="ctrl-btn" type="button" :class="{ active: playingMicro }" @click="togglePlayMicro">
          {{ playingMicro ? "Pause 0.2 s" : "Play 0.2 s Window" }}
        </button>
        <div class="ctrl-group" style="flex: 1; min-width: 260px">
          <label for="f01-scrub">Micro Window:</label>
          <input
            id="f01-scrub"
            v-model.number="slotIdx"
            class="ctrl-range"
            type="range"
            min="0"
            :max="data.frames.length - 1"
            style="flex: 1"
          />
          <span>{{ curFrame.time_ms.toFixed(1) }} ms (f{{ curFrame.frame_index + 1 }})</span>
        </div>
        <div v-if="hasPhaseQ2S" class="ctrl-group">
          <button class="ctrl-btn" type="button" :class="{ active: showPhaseQ2S }" @click="showPhaseQ2S = !showPhaseQ2S">
            Phase Q→S (2D-RoPE)
          </button>
        </div>
      </div>

      <div class="toolbar-row">
        <button
          v-if="data.stack_milestones.length > 1"
          class="ctrl-btn"
          type="button"
          :class="{ active: playingStack }"
          @click="togglePlayStack"
        >
          {{ playingStack ? "Pause Stack" : `Play ${maxIntegrationS.toFixed(0)} s Stack` }}
        </button>
        <div class="ctrl-group" style="flex: 1; min-width: 260px">
          <label for="f01-stack-scrub">Science Stack:</label>
          <input
            id="f01-stack-scrub"
            v-model.number="stackIdx"
            class="ctrl-range"
            type="range"
            min="0"
            :max="data.stack_milestones.length - 1"
            :disabled="data.stack_milestones.length <= 1"
            style="flex: 1"
          />
          <span>
            T = {{ curStack.integration_s.toFixed(1) }} s ({{ curStack.window_count }}/{{ data.stack_num_windows }} win)
          </span>
        </div>
      </div>
    </div>

    <!-- Row 1: 0.2 s Micro-Window Telemetry & Wavefront Reconstruction -->
    <div class="grid-4" style="margin-bottom: 0.9rem">
      <div class="panel-box">
        <div class="panel-label">
          <span>SHWFS (700 nm)</span>
          <span class="unit-tag">asinh(e⁻)</span>
        </div>
        <img class="square-img" :src="baseUrl + curFrame.shwfs_img" alt="SHWFS detector frame (+y up)" />
      </div>
      <div class="panel-box">
        <div class="panel-label">
          <span>SPECULA φ<sub>J</sub></span>
          <span class="unit-tag">±{{ data.phase_lim_rad }} rad</span>
        </div>
        <img class="square-img" :src="baseUrl + curFrame.phase_true_img" alt="Target J-band phase (+y up)" />
      </div>
      <div class="panel-box">
        <div class="panel-label">
          <span>Transformer φ<sub>J</sub></span>
          <span class="unit-tag">1250 nm rad</span>
        </div>
        <img class="square-img" :src="baseUrl + curFrame.phase_pred_img" alt="Predicted J-band phase (+y up)" />
      </div>
      <div class="panel-box">
        <div class="panel-label">
          <span>Residual Δφ<sub>J</sub></span>
          <span class="unit-tag">±{{ data.diff_lim_rad }} · RMS {{ curRms.toFixed(3) }} rad</span>
        </div>
        <img class="square-img" :src="baseUrl + curFrame.phase_diff_img" alt="Residual phase error (+y up)" />
      </div>
    </div>

    <!-- Row 2: Macro-Observation Stacking (0.2 -> 10.0 s) & Bias-Floor Convergence -->
    <div class="grid-2" style="margin-bottom: 0.9rem">
      <div class="panel-box">
        <div class="panel-label">
          <span>Stacked J-Band PSF @ T = {{ curStack.integration_s.toFixed(1) }} s ({{ curStack.window_count }} win)</span>
          <span class="unit-tag">log₁₀(I / I<sub>max</sub>)</span>
        </div>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.55rem">
          <div>
            <img class="square-img" :src="baseUrl + curStack.psf_true_img" alt="Stacked SPECULA J-band PSF" />
            <div class="unit-tag" style="text-align: center; margin-top: 0.22rem">
              SPECULA Truth ({{ curStack.integration_s.toFixed(1) }} s)
            </div>
          </div>
          <div>
            <img
              class="square-img"
              :src="baseUrl + curStack.psf_pred_img"
              alt="Stacked PSF-Reconstruction Transformer J-band PSF"
            />
            <div class="unit-tag" style="text-align: center; margin-top: 0.22rem">
              Transformer Stack ({{ curStack.integration_s.toFixed(1) }} s)
            </div>
          </div>
        </div>
      </div>

      <div class="panel-box" data-testid="bias-floor-panel">
        <div class="panel-label">
          <span>Bias-Floor Convergence (Off-Axis Hellinger d<sub>H</sub>)</span>
          <span class="unit-tag">
            PSFR {{ curStack.hellinger_transformer.toFixed(4) }} vs 0-DM {{ curStack.hellinger_zero_dm.toFixed(4) }}
          </span>
        </div>
        <svg
          v-if="convChart.isMulti"
          :viewBox="`0 0 ${convChart.w} ${convChart.h}`"
          class="svg-chart"
          style="cursor: pointer"
          role="img"
          aria-label="Bias-floor convergence across stacked windows"
          @click="onConvChartClick"
        >
          <line :x1="convChart.padL" :x2="convChart.w - convChart.padR" :y1="convChart.y1e1" :y2="convChart.y1e1" stroke="var(--divider)" stroke-dasharray="2,3" />
          <line :x1="convChart.padL" :x2="convChart.w - convChart.padR" :y1="convChart.y3e2" :y2="convChart.y3e2" stroke="var(--divider)" stroke-dasharray="2,3" />
          <line :x1="convChart.padL" :x2="convChart.w - convChart.padR" :y1="convChart.y1e2" :y2="convChart.y1e2" stroke="var(--divider)" stroke-dasharray="2,3" />
          <line :x1="convChart.padL" :x2="convChart.w - convChart.padR" :y1="convChart.y4e3" :y2="convChart.y4e3" stroke="var(--divider)" stroke-dasharray="2,3" />
          <path :d="convChart.meanPath" fill="none" stroke="var(--muted)" stroke-width="1.6" stroke-dasharray="5,3" />
          <path :d="convChart.onAxisPath" fill="none" stroke="var(--omega)" stroke-width="1.7" stroke-dasharray="6,3,2,3" />
          <path :d="convChart.zdmPath" fill="none" stroke="var(--dm)" stroke-width="1.9" />
          <path :d="convChart.trPath" fill="none" stroke="var(--spot)" stroke-width="2.3" />
          <circle
            v-for="pt in convChart.dots"
            :key="pt.idx"
            :cx="pt.x"
            :cy="pt.y"
            :r="pt.idx === stackIdx ? 4.2 : 2.4"
            :fill="pt.idx === stackIdx ? 'var(--navy)' : 'var(--spot)'"
          />
          <line
            :x1="convChart.cursorX"
            :x2="convChart.cursorX"
            :y1="convChart.padT"
            :y2="convChart.h - convChart.padB"
            stroke="var(--navy)"
            stroke-width="1.4"
            stroke-dasharray="3,2"
          />
          <text x="5" :y="convChart.y1e1 + 3" font-size="10" fill="var(--muted)">0.10</text>
          <text x="5" :y="convChart.y3e2 + 3" font-size="10" fill="var(--muted)">0.03</text>
          <text x="5" :y="convChart.y1e2 + 3" font-size="10" fill="var(--muted)">0.01</text>
          <text x="5" :y="convChart.y4e3 + 3" font-size="10" fill="var(--muted)">0.004</text>
          <text :x="convChart.padL" :y="convChart.h - 8" font-size="10" fill="var(--muted)">
            Stacked T (s) · Dash: Mean · Dash-Dot: On-Axis · Coral: 0-DM · Teal: PSFR
          </text>
        </svg>
        <div v-else class="metric-row" style="margin-top: 0.35rem">
          <div class="metric-chip">
            <div class="k">On-Axis d<sub>H</sub></div>
            <div class="v">{{ curStack.hellinger_on_axis.toFixed(4) }}</div>
          </div>
          <div class="metric-chip">
            <div class="k">Mean-PSF d<sub>H</sub></div>
            <div class="v">{{ curStack.hellinger_mean_psf.toFixed(4) }}</div>
          </div>
          <div class="metric-chip">
            <div class="k">Zero-DM d<sub>H</sub></div>
            <div class="v">{{ curStack.hellinger_zero_dm.toFixed(4) }}</div>
          </div>
          <div class="metric-chip">
            <div class="k">Transformer d<sub>H</sub></div>
            <div class="v" style="color: var(--spot-text)">{{ curStack.hellinger_transformer.toFixed(4) }}</div>
          </div>
        </div>
      </div>
    </div>

    <!-- Row 3: 3-Zone Radial Profile (0.2 s vs Stacked T_k) & 1-Step 2.0 ms DM Lag -->
    <div class="grid-2" :style="{ marginBottom: hasPhaseQ2S && showPhaseQ2S ? '0.9rem' : '0' }">
      <div class="panel-box">
        <div class="panel-label">
          <span>3-Zone Radial Profile: 0.2 s Window vs {{ curStack.integration_s.toFixed(1) }} s Stack</span>
          <span class="unit-tag">log₁₀ I(r)</span>
        </div>
        <svg :viewBox="`0 0 ${radChart.w} ${radChart.h}`" class="svg-chart" role="img" aria-label="Radial profile">
          <rect :x="radChart.padL" :y="radChart.padT" :width="radChart.xCore - radChart.padL" :height="radChart.plotH" fill="var(--query-soft)" />
          <rect :x="radChart.xCore" :y="radChart.padT" :width="radChart.xNyq - radChart.xCore" :height="radChart.plotH" fill="var(--spot-soft)" />
          <rect :x="radChart.xNyq" :y="radChart.padT" :width="radChart.xRight - radChart.xNyq" :height="radChart.plotH" fill="var(--omega-soft)" />
          <line :x1="radChart.xCore" :x2="radChart.xCore" :y1="radChart.padT" :y2="radChart.padT + radChart.plotH" stroke="var(--muted)" stroke-dasharray="2,2" />
          <line :x1="radChart.xNyq" :x2="radChart.xNyq" :y1="radChart.padT" :y2="radChart.padT + radChart.plotH" stroke="var(--navy)" stroke-dasharray="4,3" />
          <path :d="radChart.win0Path" fill="none" stroke="var(--dm)" stroke-width="1.5" stroke-dasharray="4,2" />
          <path :d="radChart.truePath" fill="none" stroke="var(--ink)" stroke-width="2.1" />
          <path :d="radChart.predPath" fill="none" stroke="var(--spot)" stroke-width="1.9" />
          <text x="8" :y="radChart.yNeg1 + 3" font-size="10" fill="var(--muted)">-1.5</text>
          <text x="8" :y="radChart.yNeg3 + 3" font-size="10" fill="var(--muted)">-3.5</text>
          <text x="8" :y="radChart.yNeg5 + 3" font-size="10" fill="var(--muted)">-5.2</text>
          <text :x="radChart.padL" :y="radChart.h - 8" font-size="10" fill="var(--muted)">
            r (λ/D) · Coral Dash: 0.2 s (1 win) · Ink: Truth {{ curStack.integration_s.toFixed(1) }} s · Teal: PSFR
          </text>
        </svg>
      </div>

      <div class="panel-box">
        <div class="panel-label">
          <span>1-Step (2.0 ms) Applied DM Lag (0.2 s Window)</span>
          <span class="unit-tag">nm RMS OPD</span>
        </div>
        <svg :viewBox="`0 0 ${dmChart.w} ${dmChart.h}`" class="svg-chart" role="img" aria-label="DM lag chart">
          <line :x1="dmChart.padL" :x2="dmChart.w - dmChart.padR" :y1="dmChart.yZero" :y2="dmChart.yZero" stroke="var(--divider)" stroke-dasharray="3,3" />
          <path :d="dmChart.ctrlPath" fill="none" stroke="var(--spot)" stroke-width="1.6" stroke-dasharray="4,3" />
          <path :d="dmChart.appPath" fill="none" stroke="var(--dm)" stroke-width="2.0" />
          <line :x1="dmChart.cursorX" :x2="dmChart.cursorX" y1="12" :y2="dmChart.h - 26" stroke="var(--navy)" stroke-width="1.4" />
          <text x="6" y="22" font-size="10" fill="var(--muted)">{{ dmChart.vMax }}</text>
          <text x="6" :y="dmChart.yZero + 3" font-size="10" fill="var(--muted)">0</text>
          <text x="6" :y="dmChart.h - 28" font-size="10" fill="var(--muted)">{{ dmChart.vMin }}</text>
          <text :x="dmChart.padL" :y="dmChart.h - 8" font-size="10" fill="var(--muted)">
            Time (ms) · Solid Coral: Applied DM u<tspan font-size="8" dy="2">t−1</tspan><tspan dy="-2"> · Dashed Teal: Ctrl c</tspan><tspan font-size="8" dy="2">t</tspan>
          </text>
        </svg>
      </div>
    </div>

    <!-- Interactive OnAxisPhaseDecoder Query-Sliced Q->S (2D-RoPE Local Footprint) Explorer -->
    <div v-if="hasPhaseQ2S && showPhaseQ2S && curQ2STile" class="panel-box" data-testid="phase-q2s-panel">
      <div class="panel-label">
        <span>Phase Decoder Q→S (2D-RoPE Local Footprint)</span>
        <span class="unit-tag">
          Query-Sliced float32 · N<sub>sel</sub> = {{ data.phase_q2s.tiles.length }} ≤ 8 Tiles · Σw = {{ curQ2STile.row_sum.toFixed(3) }}
        </span>
      </div>
      <div style="display: grid; grid-template-columns: minmax(175px, 210px) 1fr; gap: 1rem; align-items: center">
        <div>
          <div
            style="position: relative; width: 100%; aspect-ratio: 1 / 1; cursor: pointer"
            title="Click on pupil to snap to nearest query tile (+y up)"
            @click="onQ2SCanvasClick"
          >
            <canvas
              ref="q2sCanvasRef"
              class="square-img"
              style="image-rendering: pixelated"
              aria-label="OnAxisPhaseDecoder query-sliced Q to S pupil attention (+y up)"
            />
            <div
              :style="{
                position: 'absolute',
                left: q2sBoxStyle.nbhdLeft,
                top: q2sBoxStyle.nbhdTop,
                width: q2sBoxStyle.nbhdWidth,
                height: q2sBoxStyle.nbhdHeight,
                border: '1.5px dashed #193d51',
                pointerEvents: 'none',
              }"
            />
            <div
              :style="{
                position: 'absolute',
                left: q2sBoxStyle.tileLeft,
                top: q2sBoxStyle.tileTop,
                width: q2sBoxStyle.tileSize,
                height: q2sBoxStyle.tileSize,
                border: '2px solid #19272e',
                background: 'rgba(244, 216, 79, 0.55)',
                pointerEvents: 'none',
              }"
            />
          </div>
          <div style="margin-top: 0.35rem">
            <div style="height: 7px; border-radius: 4px; background: linear-gradient(90deg, #ffffd9, #c7e9b4, #41b6c4, #1d91c0, #081d58)" />
            <div style="display: flex; justify-content: space-between; font-size: 0.71rem; color: var(--muted); margin-top: 0.1rem">
              <span>0.0</span>
              <span>w<sub>max</sub> = {{ curQ2STile.peak_weight.toFixed(3) }}</span>
            </div>
          </div>
        </div>

        <div>
          <div style="display: flex; flex-wrap: wrap; gap: 0.35rem; margin-bottom: 0.55rem">
            <button
              v-for="(tile, ti) in data.phase_q2s.tiles"
              :key="tile.tile_index"
              class="ctrl-btn"
              type="button"
              :class="{ active: q2sTileIdx === ti }"
              @click="q2sTileIdx = ti"
            >
              Tile {{ ti + 1 }} ({{ tile.x_norm >= 0 ? "+" : "" }}{{ tile.x_norm.toFixed(2) }}, {{ tile.y_norm >= 0 ? "+" : "" }}{{ tile.y_norm.toFixed(2) }})
            </button>
          </div>
          <div class="spec-strip" style="margin-bottom: 0.45rem">
            <div class="spec-card" style="padding: 0.45rem 0.65rem">
              <div class="spec-label">Pupil Tile (col, row)</div>
              <div class="spec-val">[{{ curQ2STile.col }}, {{ curQ2STile.row }}] / {{ data.phase_q2s.patch_grid }}×{{ data.phase_q2s.patch_grid }}</div>
            </div>
            <div class="spec-card" style="padding: 0.45rem 0.65rem">
              <div class="spec-label">Local 5×5 RoPE Share</div>
              <div class="spec-val" style="color: var(--spot-text)">{{ (100 * curQ2STile.local_5x5_share).toFixed(1) }}%</div>
            </div>
            <div class="spec-card" style="padding: 0.45rem 0.65rem">
              <div class="spec-label">Peak Key Weight <span class="math-keep">w<sub>max</sub></span></div>
              <div class="spec-val">{{ curQ2STile.peak_weight.toFixed(4) }}</div>
            </div>
          </div>
          <p class="fig-desc" style="margin: 0; font-size: 0.84rem">
            <code>OnAxisPhaseDecoder</code> cross-attends each pupil query tile (gold square) against illuminated SHWFS
            subaperture keys with axial 2D RoPE, concentrating
            <strong>{{ (100 * curQ2STile.local_5x5_share).toFixed(1) }}%</strong> of attention mass inside the dashed
            <code>5×5</code> subaperture neighborhood while integrating global low-order pupil modes without
            materializing dense <code>[N, N]</code> score matrices.
          </p>
        </div>
      </div>
    </div>
  </section>
</template>
