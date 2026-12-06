<script setup>
import { ref, computed } from "vue";

const props = defineProps({
  data: { type: Object, required: true },
  media: { type: Object, default: null },
  isPreview: { type: Boolean, default: false },
  baseUrl: { type: String, default: "./bundle/" },
});

const showUntrainedReadoutWarning = computed(
  () => !props.isPreview && props.data.has_pretrained_readout === false
);

const dropoutMode = ref("dirichlet");
const frameSlot = ref(Math.floor(props.data.frames.length / 2));

const curFrame = computed(() => props.data.frames[frameSlot.value]);
const reconImg = computed(() =>
  dropoutMode.value === "dmdrop" ? curFrame.value.recon_dmdrop_img : curFrame.value.recon_dirichlet_img
);

const kymoCursorPct = computed(() => {
  const tArr = props.data.full_time_ms;
  const tMin = tArr[0];
  const tMax = Math.max(tMin + 1, tArr[tArr.length - 1]);
  return ((curFrame.value.time_ms - tMin) / (tMax - tMin)) * 100;
});

const dmChart = computed(() => {
  const tArr = props.data.full_time_ms;
  const gt = props.data.dm_true_mode0_opd_nm;
  const rec =
    dropoutMode.value === "dmdrop" ? props.data.dm_dmdrop_mode0_opd_nm : props.data.dm_dirichlet_mode0_opd_nm;
  const visMask = props.data.dm_visible_mask_dirichlet || [];
  const all = [...gt, ...rec];
  const vMin = Math.min(...all) - 4;
  const vMax = Math.max(...all) + 4;
  const tMin = tArr[0];
  const tMax = Math.max(tMin + 1, tArr[tArr.length - 1]);
  const w = 680;
  const h = 158;
  const padL = 44;
  const padR = 14;
  const padT = 14;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const sx = (t) => padL + ((t - tMin) / (tMax - tMin)) * plotW;
  const sy = (v) => padT + ((vMax - v) / Math.max(1e-6, vMax - vMin)) * plotH;
  const mk = (ys) => ys.map((v, i) => `${i === 0 ? "M" : "L"}${sx(tArr[i]).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");

  const stepW = Math.max(2.5, plotW / Math.max(1, tArr.length));
  const visBands = [];
  if (dropoutMode.value === "dirichlet") {
    for (let i = 0; i < tArr.length; i++) {
      if (visMask[i]) {
        visBands.push({ x: sx(tArr[i]) - 0.5 * stepW, w: stepW });
      }
    }
  }
  const visCount = dropoutMode.value === "dirichlet" ? visBands.length : 0;

  return {
    w,
    h,
    padT,
    plotH,
    gtPath: mk(gt),
    recPath: mk(rec),
    visBands,
    visCount,
    totalFrames: tArr.length,
    cursorX: sx(curFrame.value.time_ms),
    vMin: vMin.toFixed(0),
    vMax: vMax.toFixed(0),
  };
});
</script>

<template>
  <section id="fig06" class="fig-section">
    <div class="fig-header">
      <div>
        <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 0.55rem">
          <div class="fig-kicker">Figure 6 · Self-Supervised Cross-Modal Pretraining</div>
          <span
            v-if="showUntrainedReadoutWarning"
            class="warn-badge"
            data-testid="untrained-readout-badge"
          >
            UNTRAINED READOUT — pass --pretrainer-checkpoint
          </span>
        </div>
        <h2 class="fig-title">Frozen-Flow Wind-Tube MultiMAE & 100% DM Modality Dropout</h2>
        <p class="fig-desc">
          <code>TubeMaskPretrainer</code> masks 75% of SHWFS spots in frozen-flow wind tubes of duration
          <code>K = {{ data.tube_frames }} frames</code> (<code>v<sub>max</sub> = {{ data.wind_mps.toFixed(1) }} m/s</code>,
          <code>d = {{ data.pitch_m.toFixed(3) }} m</code>) and reconstructs both full-frame detector electrons and
          whole-exposure withheld DM modal commands (<code>nm</code> RMS wavefront OPD).
        </p>
      </div>
      <div v-if="media" class="media-links">
        <a class="pill-link" :href="baseUrl + media.pdf" target="_blank" rel="noopener">300 DPI PDF</a>
        <a class="pill-link" :href="baseUrl + media.png" target="_blank" rel="noopener">PNG Twin</a>
        <a class="pill-link" :href="baseUrl + media.video" target="_blank" rel="noopener">20 fps MP4</a>
      </div>
    </div>

    <div class="toolbar">
      <div class="ctrl-group">
        <span>Telemetry Dropout Regime:</span>
        <button class="ctrl-btn" :class="{ active: dropoutMode === 'dirichlet' }" @click="dropoutMode = 'dirichlet'">
          Dirichlet Budget (75% Spot + Partial DM)
        </button>
        <button class="ctrl-btn" :class="{ active: dropoutMode === 'dmdrop' }" @click="dropoutMode = 'dmdrop'">
          100% Whole-Exposure DM Dropout
        </button>
      </div>
      <div class="ctrl-group" style="flex: 1; min-width: 190px">
        <label for="f06-time">Frame Time:</label>
        <input
          id="f06-time"
          v-model.number="frameSlot"
          class="ctrl-range"
          type="range"
          min="0"
          :max="data.frames.length - 1"
          style="flex: 1"
        />
        <span>{{ curFrame.time_ms.toFixed(1) }} ms</span>
      </div>
    </div>

    <div class="grid-4" style="margin-bottom: 0.9rem">
      <div v-if="data.kymograph_img" class="panel-box">
        <div class="panel-label" style="white-space: nowrap">
          <span>Wind Tubes (K = {{ data.tube_frames }})</span>
          <span class="unit-tag">Teal / Coral</span>
        </div>
        <div style="position: relative">
          <img class="square-img" :src="baseUrl + data.kymograph_img" style="object-fit: fill" alt="Wind-tube mask kymograph" />
          <div
            :style="{
              position: 'absolute',
              left: `${kymoCursorPct}%`,
              top: 0,
              bottom: 0,
              width: '2px',
              background: 'var(--ink)',
              pointerEvents: 'none',
            }"
          />
        </div>
      </div>
      <div class="panel-box">
        <div class="panel-label">
          <span>True SHWFS (700 nm)</span>
          <span class="unit-tag">asinh(e⁻)</span>
        </div>
        <img class="square-img" :src="baseUrl + curFrame.true_img" alt="Ground-truth SHWFS frame (+y up)" />
      </div>
      <div class="panel-box">
        <div class="panel-label">
          <span>75% Tube Mask</span>
          <span class="unit-tag" style="color: var(--dm-text)">Coral = Masked</span>
        </div>
        <img class="square-img" :src="baseUrl + curFrame.masked_img" alt="Wind-tube masked SHWFS frame (+y up)" />
      </div>
      <div class="panel-box">
        <div class="panel-label">
          <span>{{ dropoutMode === "dmdrop" ? "100% DM-Drop Recon" : "Dirichlet Recon" }}</span>
          <span class="unit-tag">
            MSE {{ (dropoutMode === "dmdrop" ? data.metrics.spots_mse_dmdrop : data.metrics.spots_mse_dirichlet).toFixed(4) }}
          </span>
        </div>
        <img class="square-img" :src="baseUrl + reconImg" alt="Reconstructed full-frame SHWFS spots (+y up)" />
      </div>
    </div>

    <div class="panel-box">
      <div class="panel-label">
        <span>
          Applied DM Mode 1 —
          {{
            dropoutMode === "dmdrop"
              ? `0 / ${dmChart.totalFrames} DM Frames Visible (100% Modality Dropout)`
              : `${dmChart.visCount} / ${dmChart.totalFrames} DM Frames Visible (Teal Bands)`
          }}
        </span>
        <span class="unit-tag">
          nm RMS OPD · Scaled MSE {{ (dropoutMode === "dmdrop" ? data.metrics.dm_mse_dmdrop : data.metrics.dm_mse_dirichlet).toFixed(4) }}
        </span>
      </div>
      <svg :viewBox="`0 0 ${dmChart.w} ${dmChart.h}`" class="svg-chart" role="img" aria-label="MultiMAE DM reconstruction">
        <rect
          v-for="(band, bi) in dmChart.visBands"
          :key="bi"
          :x="band.x"
          :y="dmChart.padT"
          :width="band.w"
          :height="dmChart.plotH"
          fill="var(--spot-soft)"
        />
        <path :d="dmChart.gtPath" fill="none" stroke="var(--ink)" stroke-width="2.0" />
        <path :d="dmChart.recPath" fill="none" stroke="var(--omega)" stroke-width="2.0" stroke-dasharray="5,3" />
        <line :x1="dmChart.cursorX" :x2="dmChart.cursorX" y1="14" :y2="dmChart.h - 26" stroke="var(--navy)" stroke-width="1.5" />
        <text x="6" y="22" font-size="10" fill="var(--muted)">{{ dmChart.vMax }}</text>
        <text x="6" :y="dmChart.h - 28" font-size="10" fill="var(--muted)">{{ dmChart.vMin }}</text>
        <text x="44" :y="dmChart.h - 8" font-size="10" fill="var(--muted)">
          Exposure Time (ms) · Solid: True Applied DM (nm RMS OPD) · Dashed: TubeMaskPretrainer Reconstruction
        </text>
      </svg>
    </div>
  </section>
</template>
