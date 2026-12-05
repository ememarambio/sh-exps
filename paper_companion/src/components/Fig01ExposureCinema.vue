<script setup>
import { ref, computed, onBeforeUnmount } from "vue";

const props = defineProps({
  data: { type: Object, required: true },
  media: { type: Object, default: null },
  baseUrl: { type: String, default: "./bundle/" },
});

const slotIdx = ref(props.data.frames.length - 1);
const playing = ref(false);
const psfCompareMode = ref("pred");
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
          <span>SPECULA φ_J</span>
          <span class="unit-tag">±{{ data.phase_lim_rad }} rad</span>
        </div>
        <img class="square-img" :src="baseUrl + curFrame.phase_true_img" alt="Target J-band phase (+y up)" />
      </div>
      <div class="panel-box">
        <div class="panel-label">
          <span>Transformer φ_J</span>
          <span class="unit-tag">1250 nm rad</span>
        </div>
        <img class="square-img" :src="baseUrl + curFrame.phase_pred_img" alt="Predicted J-band phase (+y up)" />
      </div>
      <div class="panel-box">
        <div class="panel-label">
          <span>Residual Δφ_J</span>
          <span class="unit-tag">RMS {{ curRms.toFixed(3) }} rad</span>
        </div>
        <img class="square-img" :src="baseUrl + curFrame.phase_diff_img" alt="Residual phase error (+y up)" />
      </div>
    </div>

    <div class="grid-3">
      <div class="panel-box">
        <div class="panel-label">
          <span>Running Fraunhofer Ī₁:ₜ vs 0.2 s PSF</span>
          <span class="unit-tag">log₁₀(I / I_max)</span>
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
  </section>
</template>
