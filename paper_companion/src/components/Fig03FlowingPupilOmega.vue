<script setup>
import { ref, computed } from "vue";

const props = defineProps({
  data: { type: Object, required: true },
  media: { type: Object, default: null },
  baseUrl: { type: String, default: "./bundle/" },
});

const pairSlot = ref(0);
const omegaSlot = ref(Math.min(1, props.data.omega_stage_labels.length - 1));
const timeSlot = ref(Math.floor(props.data.time_ms.length / 2));

const curTimeMs = computed(() => props.data.time_ms[timeSlot.value]);
const maxTimeMs = computed(() => Math.max(1, props.data.time_ms[props.data.time_ms.length - 1]));
const crosshairPct = computed(() => (curTimeMs.value / maxTimeMs.value) * 100);

const varPct = computed(() => {
  const arr = props.data.pca_variance_ratio[pairSlot.value] || [];
  return (100 * arr.reduce((a, b) => a + b, 0)).toFixed(1);
});

const rmsChart = computed(() => {
  const rows = props.data.pair_token_rms;
  const ls = props.data.pair_layerscale_rms;
  const n = rows.length;
  const vals = rows.flat().concat(ls.map((v) => v * 10));
  const vMax = Math.max(0.2, ...vals) * 1.08;
  const w = 340;
  const h = 190;
  const padL = 38;
  const padR = 14;
  const padT = 14;
  const padB = 28;
  const sx = (i) => padL + (n <= 1 ? 0.5 : i / (n - 1)) * (w - padL - padR);
  const sy = (v) => padT + ((vMax - v) / vMax) * (h - padT - padB);
  const mk = (fn) => rows.map((r, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(fn(r, i)).toFixed(1)}`).join(" ");
  return {
    w,
    h,
    spotPath: mk((r) => r[0]),
    dmPath: mk((r) => r[1]),
    regPath: mk((r) => r[2]),
    lsPath: mk((_r, i) => ls[i] * 10),
    vMax: vMax.toFixed(2),
  };
});
</script>

<template>
  <section id="fig03" class="fig-section">
    <div class="fig-header">
      <div>
        <div class="fig-kicker">Figure 3 · Representation Flow & Register Bottleneck</div>
        <h2 class="fig-title">Flowing Pupil Token PCA & 400 × 400 Ω Register Exchange</h2>
        <p class="fig-desc">
          Sign-stabilized top-3 PCA → RGB projection of illuminated <code>32 × 32</code> Subaru subaperture tokens
          across encoder pairs alongside the compact <code>{{ data.omega_matrix_size }} × {{ data.omega_matrix_size }}</code>
          register-only cross-frame exchange matrices (never materializing the 104k × 104k global score matrix).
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
        <span>Encoder Depth:</span>
        <button
          v-for="(pNum, pi) in data.pair_labels"
          :key="pNum"
          class="ctrl-btn"
          :class="{ active: pairSlot === pi }"
          @click="pairSlot = pi"
        >
          Pair {{ pNum }}
        </button>
      </div>
      <div class="ctrl-group">
        <span>Ω Register Stage:</span>
        <button
          v-for="(sNum, si) in data.omega_stage_labels"
          :key="sNum"
          class="ctrl-btn"
          :class="{ active: omegaSlot === si }"
          @click="omegaSlot = si"
        >
          Stage {{ sNum }}
        </button>
      </div>
      <div class="ctrl-group" style="flex: 1; min-width: 190px">
        <label for="f03-time">Time:</label>
        <input
          id="f03-time"
          v-model.number="timeSlot"
          class="ctrl-range"
          type="range"
          min="0"
          :max="data.time_ms.length - 1"
          style="flex: 1"
        />
        <span>{{ curTimeMs.toFixed(1) }} ms</span>
      </div>
    </div>

    <div class="grid-3">
      <div class="panel-box">
        <div class="panel-label">
          <span>Pupil PCA → RGB (Pair {{ data.pair_labels[pairSlot] }})</span>
          <span class="unit-tag">{{ varPct }}% variance</span>
        </div>
        <img
          class="square-img"
          :src="baseUrl + data.pca_images[pairSlot][timeSlot]"
          alt="Subaperture token PCA RGB map (+y up)"
        />
      </div>

      <div class="panel-box">
        <div class="panel-label">
          <span>Ω Stage {{ data.omega_stage_labels[omegaSlot] }} Attention</span>
          <span class="unit-tag">{{ data.omega_matrix_size }}×{{ data.omega_matrix_size }} log₁₀ P</span>
        </div>
        <div style="position: relative">
          <img
            class="square-img"
            :src="baseUrl + data.omega_images[omegaSlot]"
            alt="400x400 Omega register attention matrix (+y up)"
          />
          <div
            :style="{
              position: 'absolute',
              left: `${crosshairPct}%`,
              top: 0,
              bottom: 0,
              width: '1.5px',
              background: 'var(--dm)',
              pointerEvents: 'none',
            }"
          />
          <div
            :style="{
              position: 'absolute',
              bottom: `${crosshairPct}%`,
              left: 0,
              right: 0,
              height: '1.5px',
              background: 'var(--dm)',
              pointerEvents: 'none',
            }"
          />
        </div>
      </div>

      <div class="panel-box">
        <div class="panel-label">
          <span>Token & 10×LayerScale RMS</span>
          <span class="unit-tag">By Encoder Pair</span>
        </div>
        <svg :viewBox="`0 0 ${rmsChart.w} ${rmsChart.h}`" class="svg-chart" role="img" aria-label="Token RMS by pair">
          <path :d="rmsChart.spotPath" fill="none" stroke="var(--spot)" stroke-width="2.0" />
          <path :d="rmsChart.dmPath" fill="none" stroke="var(--dm)" stroke-width="2.0" />
          <path :d="rmsChart.regPath" fill="none" stroke="var(--muted)" stroke-width="1.8" />
          <path :d="rmsChart.lsPath" fill="none" stroke="var(--omega)" stroke-width="1.6" stroke-dasharray="4,3" />
          <text x="6" y="20" font-size="10" fill="var(--muted)">{{ rmsChart.vMax }}</text>
          <text x="38" :y="rmsChart.h - 8" font-size="10" fill="var(--muted)">
            Teal: Spots · Coral: DM · Grey: Reg · Dashed: 10×LS
          </text>
        </svg>
      </div>
    </div>
  </section>
</template>
