<script setup>
import { ref, computed, watch, onMounted, onBeforeUnmount } from "vue";
import { drawArrayPlusYUp, ylgnbuRgb } from "../utils/colormaps.js";

const props = defineProps({
  data: { type: Object, required: true },
  media: { type: Object, default: null },
  baseUrl: { type: String, default: "./bundle/" },
});

const slotIdx = ref(props.data.frames.length - 1);
const playing = ref(false);
const psfCompareMode = ref("pred");
const showPhaseQ2S = ref(true);
const q2sTileIdx = ref(0);
const q2sCanvasRef = ref(null);
let timer = null;

function togglePlay() {
  if (playing.value) {
    clearInterval(timer);
    timer = null;
    playing.value = false;
  } else {
    playing.value = true;
    timer = setInterval(() => {
      slotIdx.value = (slotIdx.value + 1) % props.data.frames.length;
    }, 110);
  }
}

onBeforeUnmount(() => {
  if (timer) clearInterval(timer);
});

const curFrame = computed(() => props.data.frames[slotIdx.value]);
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
  const w = 360;
  const h = 158;
  const padL = 42;
  const padR = 12;
  const padT = 12;
  const padB = 26;
  const sx = (t) => padL + ((t - tMin) / (tMax - tMin)) * (w - padL - padR);
  const sy = (v) => padT + ((vMax - v) / Math.max(1e-6, vMax - vMin)) * (h - padT - padB);
  const mkPath = (ys) =>
    ys.map((v, i) => `${i === 0 ? "M" : "L"}${sx(tArr[i]).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
  return {
    w,
    h,
    appPath: mkPath(app),
    ctrlPath: mkPath(ctrl),
    cursorX: sx(curFrame.value.time_ms),
    yZero: sy(0),
    vMin: vMin.toFixed(0),
    vMax: vMax.toFixed(0),
  };
});

// SVG 3-Zone Radial Intensity Curve (r in lambda/D)
const radChart = computed(() => {
  const rArr = props.data.radial_centers_lam_d;
  const yTrue = props.data.radial_true_log10;
  const yPred = props.data.radial_pred_log10;
  const yRun = curFrame.value.radial_running_log10;
  const rMax = Math.min(32, rArr[rArr.length - 1]);
  const yMin = -5.6;
  const yMax = -1.0;
  const w = 360;
  const h = 158;
  const padL = 42;
  const padR = 12;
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
    truePath: mkPath(yTrue),
    predPath: mkPath(yPred),
    runPath: mkPath(yRun),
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
</script>

<template>
  <section id="fig01" class="fig-section">
    <div class="fig-header">
      <div>
        <div class="fig-kicker">Figure 1 · Spatiotemporal Closed-Loop Telemetry</div>
        <h2 class="fig-title">0.2 s Exposure Cinema — PSF-Reconstruction Transformer</h2>
        <p class="fig-desc">
          Scrub a 100-frame (500 Hz, 2.0 ms) <strong>SPECULA</strong> closed-loop exposure: 700 nm SHWFS spots
          (electrons), 1-step (2.0 ms) applied DM lag (<code>nm</code> RMS wavefront OPD), J-band residual phase
          reconstruction (<code>rad</code> at 1250 nm), and speckle-averaging Fraunhofer
          <code>Ī₁:ₜ</code> converging onto the field-dependent <code>FieldPSFDecoder</code>.
        </p>
      </div>
      <div v-if="media" class="media-links">
        <a class="pill-link" :href="baseUrl + media.pdf" target="_blank" rel="noopener">300 DPI PDF</a>
        <a class="pill-link" :href="baseUrl + media.png" target="_blank" rel="noopener">PNG Twin</a>
        <a class="pill-link" :href="baseUrl + media.video" target="_blank" rel="noopener">20 fps MP4</a>
      </div>
    </div>

    <div class="toolbar">
      <button class="ctrl-btn" :class="{ active: playing }" @click="togglePlay">
        {{ playing ? "Pause" : "Play 0.2 s Loop" }}
      </button>
      <div class="ctrl-group" style="flex: 1; min-width: 210px">
        <label for="f01-scrub">Exposure Time:</label>
        <input
          id="f01-scrub"
          v-model.number="slotIdx"
          class="ctrl-range"
          type="range"
          min="0"
          :max="data.frames.length - 1"
          style="flex: 1"
        />
        <span>{{ curFrame.time_ms.toFixed(1) }} ms (frame {{ curFrame.frame_index + 1 }})</span>
      </div>
      <div class="ctrl-group">
        <span>Right PSF Stamp:</span>
        <button class="ctrl-btn" :class="{ active: psfCompareMode === 'pred' }" @click="psfCompareMode = 'pred'">
          Transformer
        </button>
        <button class="ctrl-btn" :class="{ active: psfCompareMode === 'true' }" @click="psfCompareMode = 'true'">
          SPECULA Truth
        </button>
        <button
          v-if="hasPhaseQ2S"
          class="ctrl-btn"
          :class="{ active: showPhaseQ2S }"
          @click="showPhaseQ2S = !showPhaseQ2S"
        >
          Phase Q→S (2D-RoPE)
        </button>
      </div>
    </div>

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
          <span class="unit-tag">RMS {{ curRms.toFixed(3) }} rad</span>
        </div>
        <img class="square-img" :src="baseUrl + curFrame.phase_diff_img" alt="Residual phase error (+y up)" />
      </div>
    </div>

    <div class="grid-3" :style="{ marginBottom: hasPhaseQ2S && showPhaseQ2S ? '0.9rem' : '0' }">
      <div class="panel-box">
        <div class="panel-label">
          <span>Running Fraunhofer Ī₁:ₜ vs 0.2 s PSF</span>
          <span class="unit-tag">log₁₀(I / I<sub>max</sub>)</span>
        </div>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.45rem">
          <div>
            <img class="square-img" :src="baseUrl + curFrame.running_psf_img" alt="Running speckle PSF" />
            <div class="unit-tag" style="text-align: center; margin-top: 0.2rem">Running Ī₁:ₜ</div>
          </div>
          <div>
            <img
              class="square-img"
              :src="baseUrl + (psfCompareMode === 'pred' ? data.psf_pred_img : data.psf_true_img)"
              alt="0.2 s long-exposure PSF"
            />
            <div class="unit-tag" style="text-align: center; margin-top: 0.2rem">
              {{ psfCompareMode === "pred" ? "Transformer 0.2 s" : "Truth 0.2 s" }}
            </div>
          </div>
        </div>
      </div>

      <div class="panel-box">
        <div class="panel-label">
          <span>1-Step (2.0 ms) Applied DM Lag</span>
          <span class="unit-tag">nm RMS OPD</span>
        </div>
        <svg :viewBox="`0 0 ${dmChart.w} ${dmChart.h}`" class="svg-chart" role="img" aria-label="DM lag chart">
          <line :x1="42" :x2="dmChart.w - 12" :y1="dmChart.yZero" :y2="dmChart.yZero" stroke="var(--divider)" stroke-dasharray="3,3" />
          <path :d="dmChart.ctrlPath" fill="none" stroke="var(--spot)" stroke-width="1.6" stroke-dasharray="4,3" />
          <path :d="dmChart.appPath" fill="none" stroke="var(--dm)" stroke-width="2.0" />
          <line :x1="dmChart.cursorX" :x2="dmChart.cursorX" y1="12" :y2="dmChart.h - 26" stroke="var(--navy)" stroke-width="1.4" />
          <text x="6" y="22" font-size="10" fill="var(--muted)">{{ dmChart.vMax }}</text>
          <text x="6" :y="dmChart.yZero + 3" font-size="10" fill="var(--muted)">0</text>
          <text x="6" :y="dmChart.h - 28" font-size="10" fill="var(--muted)">{{ dmChart.vMin }}</text>
          <text x="42" :y="dmChart.h - 8" font-size="10" fill="var(--muted)">Time (ms) · Solid: Applied DM uₜ₋₁ · Dashed: Ctrl cₜ</text>
        </svg>
      </div>

      <div class="panel-box">
        <div class="panel-label">
          <span>3-Zone Radial Intensity Profile</span>
          <span class="unit-tag">log₁₀ I(r)</span>
        </div>
        <svg :viewBox="`0 0 ${radChart.w} ${radChart.h}`" class="svg-chart" role="img" aria-label="Radial profile">
          <rect :x="radChart.padL" :y="radChart.padT" :width="radChart.xCore - radChart.padL" :height="radChart.plotH" fill="var(--query-soft)" />
          <rect :x="radChart.xCore" :y="radChart.padT" :width="radChart.xNyq - radChart.xCore" :height="radChart.plotH" fill="var(--spot-soft)" />
          <rect :x="radChart.xNyq" :y="radChart.padT" :width="radChart.xRight - radChart.xNyq" :height="radChart.plotH" fill="var(--omega-soft)" />
          <line :x1="radChart.xCore" :x2="radChart.xCore" :y1="radChart.padT" :y2="radChart.padT + radChart.plotH" stroke="var(--muted)" stroke-dasharray="2,2" />
          <line :x1="radChart.xNyq" :x2="radChart.xNyq" :y1="radChart.padT" :y2="radChart.padT + radChart.plotH" stroke="var(--navy)" stroke-dasharray="4,3" />
          <path :d="radChart.truePath" fill="none" stroke="var(--ink)" stroke-width="2.0" />
          <path :d="radChart.runPath" fill="none" stroke="var(--dm)" stroke-width="1.6" stroke-dasharray="4,2" />
          <path :d="radChart.predPath" fill="none" stroke="var(--spot)" stroke-width="1.8" />
          <text x="8" :y="radChart.yNeg1 + 3" font-size="10" fill="var(--muted)">-1.5</text>
          <text x="8" :y="radChart.yNeg3 + 3" font-size="10" fill="var(--muted)">-3.5</text>
          <text x="8" :y="radChart.yNeg5 + 3" font-size="10" fill="var(--muted)">-5.2</text>
          <text x="42" :y="radChart.h - 8" font-size="10" fill="var(--muted)">Radius r (λ/D): 2.44 Core · 16.0 SHWFS Nyquist</text>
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
