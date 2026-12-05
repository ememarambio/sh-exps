<script setup>
import { ref, computed } from "vue";
import { spin2WhiskerSvgSegment } from "../utils/colormaps.js";

const props = defineProps({
  data: { type: Object, required: true },
  media: { type: Object, default: null },
  baseUrl: { type: String, default: "./bundle/" },
});

const regime = ref("wing");
const bandIdx = ref(0);
const runIdx = ref(0);
const selectedFieldIdx = ref(0);

const svgSize = 248;
const padT = 22;
const padB = 22;
const padL = 22;
const padR = 22;
const fovLim = 12.2;
const scaleArcsecPerE = 13.0;
const toSvgX = (x) => padL + ((x + fovLim) / (2 * fovLim)) * (svgSize - padL - padR);
// +y-up Cartesian -> SVG screen y (+y-down), guaranteeing identical stick angles to Matplotlib origin="lower"!
const toSvgY = (y) => padT + ((fovLim - y) / (2 * fovLim)) * (svgSize - padT - padB);
const refStickPx = ((0.20 * scaleArcsecPerE) / (2 * fovLim)) * (svgSize - padL - padR);

const regBlock = computed(() => props.data.regimes[regime.value]);

const panels = computed(() => {
  const rb = regBlock.value;
  const r = runIdx.value;
  const b = bandIdx.value;
  const xy = props.data.field_xy_arcsec;
  const stride = xy.length > 100 ? Math.max(1, Math.floor(xy.length / 81)) : 1;

  const buildPanel = (title, e1Arr, e2Arr, colorCss, isResidual = false) => {
    const sticks = [];
    let sumMag = 0;
    for (let i = 0; i < xy.length; i += stride) {
      const seg = spin2WhiskerSvgSegment(xy[i][0], xy[i][1], e1Arr[i], e2Arr[i], scaleArcsecPerE, toSvgX, toSvgY);
      sticks.push({ idx: i, xArc: xy[i][0], yArc: xy[i][1], e1: e1Arr[i], e2: e2Arr[i], ...seg });
      sumMag += seg.mag;
    }
    const meanMag = sticks.length ? sumMag / sticks.length : 0;
    return { title, sticks, colorCss, meanMag, isResidual };
  };

  const tE1 = rb.true_e1[r][b];
  const tE2 = rb.true_e2[r][b];
  const mE1 = rb.mean_psf_e1[r][b];
  const mE2 = rb.mean_psf_e2[r][b];
  const pE1 = rb.transformer_e1[r][b];
  const pE2 = rb.transformer_e2[r][b];
  const dE1 = pE1.map((v, i) => v - tE1[i]);
  const dE2 = pE2.map((v, i) => v - tE2[i]);

  return [
    buildPanel("SPECULA Truth", tE1, tE2, "var(--navy)", false),
    buildPanel("Mean-PSF", mE1, mE2, "var(--dm)", false),
    buildPanel("Transformer", pE1, pE2, "var(--spot)", false),
    buildPanel("Residual δe", dE1, dE2, "var(--omega)", true),
  ];
});

const selPoint = computed(() => {
  const idx = Math.min(selectedFieldIdx.value, props.data.field_xy_arcsec.length - 1);
  const [x, y] = props.data.field_xy_arcsec[idx];
  const rb = regBlock.value;
  const r = runIdx.value;
  const b = bandIdx.value;
  const hMeanArr = rb.mean_psf_hellinger[r][b];
  const hPredArr = rb.transformer_hellinger[r][b];
  const hMeanVal = Array.isArray(hMeanArr) ? hMeanArr[idx] : Number(hMeanArr);
  const hPredVal = Array.isArray(hPredArr) ? hPredArr[idx] : Number(hPredArr);
  const hMeanFov = Array.isArray(hMeanArr)
    ? hMeanArr.reduce((a, v) => a + v, 0) / Math.max(1, hMeanArr.length)
    : hMeanVal;
  const hPredFov = Array.isArray(hPredArr)
    ? hPredArr.reduce((a, v) => a + v, 0) / Math.max(1, hPredArr.length)
    : hPredVal;
  return {
    x,
    y,
    sx: toSvgX(x),
    sy: toSvgY(y),
    trueE1: rb.true_e1[r][b][idx],
    trueE2: rb.true_e2[r][b][idx],
    predE1: rb.transformer_e1[r][b][idx],
    predE2: rb.transformer_e2[r][b][idx],
    hMean: hMeanVal,
    hPred: hPredVal,
    hMeanFov,
    hPredFov,
  };
});
</script>

<template>
  <section id="fig02" class="fig-section">
    <div class="fig-header">
      <div>
        <div class="fig-kicker">Figure 2 · Core Anisoplanatism vs Wing Wind-Butterfly</div>
        <h2 class="fig-title">Wide-Field PSF Whisker Weather Across Atmospheric Realizations</h2>
        <p class="fig-desc">
          Spin-2 quadrupole ellipticity sticks (<code>θ = ½ atan2(e₂, e₁)</code> in <code>+y</code>-up sky coordinates)
          separate radially elongated off-axis cores (<code>r ≤ 2.44 λ/D</code>) from wind-sheared outer seeing halos
          (<code>r &gt; 16 λ/D</code>) that a static training-set Mean-PSF cancels out.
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
        <span>Focal Regime:</span>
        <button class="ctrl-btn" :class="{ active: regime === 'core' }" @click="regime = 'core'">
          Core (r ≤ 2.44 λ/D)
        </button>
        <button class="ctrl-btn" :class="{ active: regime === 'wing' }" @click="regime = 'wing'">
          Super-Nyquist Wings (r &gt; 16 λ/D)
        </button>
      </div>
      <div class="ctrl-group">
        <span>Band:</span>
        <button
          v-for="(wl, bi) in data.bands_nm"
          :key="wl"
          class="ctrl-btn"
          :class="{ active: bandIdx === bi }"
          @click="bandIdx = bi"
        >
          {{ wl < 1600 ? `J (${wl.toFixed(0)} nm)` : `K (${wl.toFixed(0)} nm)` }}
        </button>
      </div>
      <div class="ctrl-group">
        <label for="f02-run">Atmospheric Run:</label>
        <select id="f02-run" v-model.number="runIdx" class="ctrl-select">
          <option v-for="(rName, ri) in data.run_ids" :key="rName" :value="ri">{{ rName }}</option>
        </select>
      </div>
      <div class="ctrl-group" style="margin-left: auto">
        <svg width="46" height="14" viewBox="0 0 46 14" aria-hidden="true">
          <line :x1="23 - refStickPx / 2" y1="7" :x2="23 + refStickPx / 2" y2="7" stroke="var(--ink)" stroke-width="2.5" stroke-linecap="round" />
        </svg>
        <span class="unit-tag">Scale: |e| = 0.20 (2.6″)</span>
      </div>
    </div>

    <div class="grid-4">
      <div v-for="panel in panels" :key="panel.title" class="panel-box">
        <div class="panel-label" style="white-space: nowrap">
          <span>{{ panel.title }}</span>
          <span class="unit-tag">
            {{ panel.isResidual ? `⟨|δe|⟩=${panel.meanMag.toFixed(3)}` : `⟨|e|⟩=${panel.meanMag.toFixed(2)}` }}
          </span>
        </div>
        <svg :viewBox="`0 0 ${svgSize} ${svgSize}`" class="svg-chart" role="img" :aria-label="panel.title">
          <rect :x="padL" :y="padT" :width="svgSize - padL - padR" :height="svgSize - padT - padB" fill="var(--panel)" stroke="var(--divider)" stroke-width="0.8" rx="4" />
          <line :x1="toSvgX(0)" :x2="toSvgX(0)" :y1="padT" :y2="svgSize - padB" stroke="var(--divider)" stroke-dasharray="2,3" />
          <line :x1="padL" :x2="svgSize - padR" :y1="toSvgY(0)" :y2="toSvgY(0)" stroke="var(--divider)" stroke-dasharray="2,3" />
          <circle :cx="selPoint.sx" :cy="selPoint.sy" r="6" fill="var(--query-soft)" stroke="var(--query-text)" stroke-width="1.2" />
          <g v-for="st in panel.sticks" :key="st.idx" style="cursor: pointer" @click="selectedFieldIdx = st.idx">
            <line
              :x1="st.x1"
              :y1="st.y1"
              :x2="st.x2"
              :y2="st.y2"
              :stroke="panel.colorCss"
              stroke-width="2.1"
              stroke-linecap="round"
            />
            <circle :cx="toSvgX(st.xArc)" :cy="toSvgY(st.yArc)" r="5" fill="transparent" />
          </g>
          <text :x="padL" y="14" font-size="9.5" fill="var(--muted)">+y (+10.5″ N)</text>
          <text :x="padL" :y="svgSize - 6" font-size="9.5" fill="var(--muted)">−10.5″</text>
          <text :x="svgSize - padR" :y="svgSize - 6" text-anchor="end" font-size="9.5" fill="var(--muted)">+10.5″ x</text>
        </svg>
      </div>
    </div>

    <div class="metric-row">
      <div class="metric-chip">
        <div class="k">Selected Field (x, y)</div>
        <div class="v">({{ selPoint.x.toFixed(1) }}″, {{ selPoint.y.toFixed(1) }}″)</div>
      </div>
      <div class="metric-chip">
        <div class="k">Truth (e₁, e₂)</div>
        <div class="v">({{ selPoint.trueE1.toFixed(3) }}, {{ selPoint.trueE2.toFixed(3) }})</div>
      </div>
      <div class="metric-chip">
        <div class="k">Transformer (e₁, e₂)</div>
        <div class="v">({{ selPoint.predE1.toFixed(3) }}, {{ selPoint.predE2.toFixed(3) }})</div>
      </div>
      <div class="metric-chip">
        <div class="k">Field Hellinger (Mean → PSFR)</div>
        <div class="v">{{ selPoint.hMean.toFixed(4) }} → {{ selPoint.hPred.toFixed(4) }}</div>
      </div>
    </div>
  </section>
</template>
