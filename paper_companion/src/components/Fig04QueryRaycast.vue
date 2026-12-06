<script setup>
import { ref, computed, watch, onMounted } from "vue";
import { drawArrayPlusYUp, infernoRgb, ylgnbuRgb, trilinearRaycast } from "../utils/colormaps.js";

const props = defineProps({
  data: { type: Object, required: true },
  media: { type: Object, default: null },
  opticalGeometry: { type: Object, required: true },
  baseUrl: { type: String, default: "./bundle/" },
});

const qx = ref(5.25);
const qy = ref(3.5);
const qLambda = ref(1250);
const dragging = ref(false);
const fovPadRef = ref(null);
const psfCanvasRef = ref(null);
const attnCanvasRef = ref(null);

const raycast = computed(() => trilinearRaycast(props.data, qx.value, qy.value, qLambda.value));
const masPerPx = computed(
  () =>
    props.opticalGeometry.pixel_scale_j_mas *
    (qLambda.value / props.opticalGeometry.phase_ref_wavelength_nm)
);

function redrawCanvases() {
  const rc = raycast.value;
  drawArrayPlusYUp(psfCanvasRef.value, rc.psfLog10, -4.0, 0.0, infernoRgb);
  let maxA = 1e-9;
  for (const row of rc.pupilAttn) {
    for (const v of row) if (v > maxA) maxA = v;
  }
  drawArrayPlusYUp(attnCanvasRef.value, rc.pupilAttn, 0.0, maxA, ylgnbuRgb);
}

watch(raycast, redrawCanvases, { flush: "post" });
onMounted(redrawCanvases);

function updateFromPointer(evt) {
  const el = fovPadRef.value;
  if (!el) return;
  const rect = el.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (evt.clientX - rect.left) / Math.max(1, rect.width)));
  const ny = Math.max(0, Math.min(1, (evt.clientY - rect.top) / Math.max(1, rect.height)));
  // +y-up astronomical sky convention: top edge = +10.5", bottom edge = -10.5"
  qx.value = Number(((nx * 2 - 1) * 10.5).toFixed(2));
  qy.value = Number(((1 - ny * 2) * 10.5).toFixed(2));
}

function onPointerDown(evt) {
  dragging.value = true;
  if (evt.currentTarget.setPointerCapture) {
    evt.currentTarget.setPointerCapture(evt.pointerId);
  }
  updateFromPointer(evt);
}

function onPointerMove(evt) {
  if (dragging.value) updateFromPointer(evt);
}

function onPointerUp() {
  dragging.value = false;
}

const markerPct = computed(() => ({
  left: `${((qx.value + 10.5) / 21.0) * 100}%`,
  top: `${((10.5 - qy.value) / 21.0) * 100}%`,
}));

const curvesSvg = computed(() => {
  const rArr = props.data.radial_centers_lam_d;
  const uArr = props.data.mtf_centers_u_norm;
  const radY = raycast.value.radialLog10;
  const mtfY = raycast.value.mtfPred;
  const w = 340;
  const h = 156;
  const padL = 40;
  const padR = 12;
  const padT = 12;
  const padB = 26;
  const sxR = (r) => padL + (Math.min(32, r) / 32) * (w - padL - padR);
  const syR = (v) => padT + ((-1.0 - Math.max(-5.6, Math.min(-1.0, v))) / 4.6) * (h - padT - padB);
  const radPath = rArr
    .map((r, i) => (r <= 32 ? `${i === 0 ? "M" : "L"}${sxR(r).toFixed(1)},${syR(radY[i]).toFixed(1)}` : ""))
    .filter(Boolean)
    .join(" ");

  const uMax = 1.3;
  const sxU = (u) => padL + (Math.min(uMax, u) / uMax) * (w - padL - padR);
  const syU = (v) => padT + ((0.5 - Math.max(0, Math.min(0.5, v))) / 0.5) * (h - padT - padB);
  const mtfPath = uArr
    .map((u, i) => (u <= uMax ? `${i === 0 ? "M" : "L"}${sxU(u).toFixed(1)},${syU(mtfY[i]).toFixed(1)}` : ""))
    .filter(Boolean)
    .join(" ");

  return {
    w,
    h,
    radPath,
    mtfPath,
    xCutoff: sxU(1.0),
    xCore: sxR(2.44),
    xNyq: sxR(16.0),
    yR1: syR(-1.5),
    yR3: syR(-3.5),
    yR5: syR(-5.2),
    yMTop: syU(0.45),
    yMMid: syU(0.25),
    yMBot: syU(0.0),
    padT,
    plotH: h - padT - padB,
  };
});
</script>

<template>
  <section id="fig04" class="fig-section">
    <div class="fig-header">
      <div>
        <div class="fig-kicker">Figure 4 · Continuous Field & Chromatic Querying</div>
        <h2 class="fig-title">D4RT Continuous (x, y, λ) Query Raycast & Spot-vs-DM Attention Gauge</h2>
        <p class="fig-desc">
          Click or drag anywhere across the <code>[-10.5″, +10.5″]²</code> science FoV and sweep wavelength
          <code>1250 → 2200 nm</code>: angular pixel scale expands as <code>0.5 λ/D</code>
          (<code>{{ masPerPx.toFixed(2) }} mas/px</code>) while optical MTF respects the diffraction cutoff
          <code>u = D/λ</code>.
        </p>
      </div>
      <div v-if="media" class="media-links">
        <a class="pill-link" :href="baseUrl + media.pdf" target="_blank" rel="noopener">300 DPI PDF</a>
        <a class="pill-link" :href="baseUrl + media.png" target="_blank" rel="noopener">PNG Twin</a>
        <a class="pill-link" :href="baseUrl + media.video" target="_blank" rel="noopener">20 fps MP4</a>
      </div>
    </div>

    <div class="toolbar">
      <div class="ctrl-group" style="flex: 1; min-width: 240px">
        <label for="f04-wl">Wavelength λ:</label>
        <input id="f04-wl" v-model.number="qLambda" class="ctrl-range" type="range" min="1250" max="2200" step="10" style="flex: 1" />
        <span>{{ qLambda }} nm ({{ masPerPx.toFixed(1) }} mas/px)</span>
      </div>
      <div class="ctrl-group">
        <span>Presets:</span>
        <button class="ctrl-btn" @click="qx = 0; qy = 0; qLambda = 1250">On-Axis J</button>
        <button class="ctrl-btn" @click="qx = 7.5; qy = 5.25; qLambda = 1650">Mid-FoV H</button>
        <button class="ctrl-btn" @click="qx = -10.5; qy = 10.5; qLambda = 2200">Corner K</button>
      </div>
    </div>

    <div class="grid-3" style="margin-bottom: 0.9rem">
      <div class="panel-box">
        <div class="panel-label">
          <span>Interactive FoV Pad (Click / Drag)</span>
          <span class="unit-tag">({{ qx >= 0 ? "+" : "" }}{{ qx.toFixed(1) }}″, {{ qy >= 0 ? "+" : "" }}{{ qy.toFixed(1) }}″)</span>
        </div>
        <div
          ref="fovPadRef"
          style="
            position: relative;
            width: 100%;
            aspect-ratio: 1 / 1;
            background: var(--panel);
            border: 1px solid var(--divider);
            border-radius: 6px;
            cursor: crosshair;
            touch-action: none;
            user-select: none;
          "
          @pointerdown="onPointerDown"
          @pointermove="onPointerMove"
          @pointerup="onPointerUp"
          @pointercancel="onPointerUp"
        >
          <div style="position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: var(--divider)" />
          <div style="position: absolute; top: 50%; left: 0; right: 0; height: 1px; background: var(--divider)" />
          <div
            style="
              position: absolute;
              left: 14.3%;
              top: 14.3%;
              width: 71.4%;
              height: 71.4%;
              border: 1px dashed var(--divider);
              border-radius: 50%;
              pointer-events: none;
            "
          />
          <div
            :style="{
              position: 'absolute',
              left: markerPct.left,
              top: markerPct.top,
              width: '14px',
              height: '14px',
              transform: 'translate(-50%, -50%)',
              borderRadius: '50%',
              background: 'var(--query)',
              border: '2px solid var(--ink)',
              pointerEvents: 'none',
            }"
          />
          <span style="position: absolute; left: 6px; top: 4px; font-size: 11px; color: var(--muted)">+y (+10.5″)</span>
          <span style="position: absolute; right: 6px; bottom: 4px; font-size: 11px; color: var(--muted)">+x (+10.5″)</span>
        </div>
      </div>

      <div class="panel-box">
        <div class="panel-label">
          <span>Decoded PSF Stamp (64×64 crop)</span>
          <span class="unit-tag">±{{ ((32 * masPerPx) / 1000).toFixed(2) }}″</span>
        </div>
        <canvas ref="psfCanvasRef" class="square-img" aria-label="Continuous query PSF stamp (+y up)" />
        <div style="margin-top: 0.4rem">
          <div style="height: 8px; border-radius: 4px; background: linear-gradient(90deg, #000004, #320a5e, #781c6d, #bc3754, #f3761b, #fcffa4)" />
          <div style="display: flex; justify-content: space-between; font-size: 0.72rem; color: var(--muted); margin-top: 0.12rem">
            <span>−4.0</span>
            <span>log₁₀(I / I<sub>max</sub>)</span>
            <span>0.0</span>
          </div>
        </div>
      </div>

      <div class="panel-box">
        <div class="panel-label">
          <span>Pupil Key Attention (Q → K)</span>
          <span class="unit-tag">32×32 Subaps</span>
        </div>
        <canvas ref="attnCanvasRef" class="square-img" aria-label="Query-sliced pupil attention (+y up)" />
        <div style="margin-top: 0.4rem">
          <div style="height: 8px; border-radius: 4px; background: linear-gradient(90deg, #ffffd9, #c7e9b4, #41b6c4, #1d91c0, #081d58)" />
          <div style="display: flex; justify-content: space-between; font-size: 0.72rem; color: var(--muted); margin-top: 0.12rem">
            <span>0.0</span>
            <span>Peak-Normalized Attn</span>
            <span>1.0</span>
          </div>
        </div>
      </div>
    </div>

    <div class="grid-3">
      <div class="panel-box">
        <div class="panel-label">
          <span>Spot-vs-DM Key Attention Gauge</span>
          <span class="unit-tag">Softmax Mass = 100%</span>
        </div>
        <div style="margin: 0.7rem 0 0.45rem; height: 24px; border-radius: 999px; overflow: hidden; display: flex; border: 1px solid var(--border)">
          <div
            :style="{ width: `${(100 * raycast.spotFraction).toFixed(1)}%`, background: 'var(--spot)' }"
            title="Subaperture Spot Keys"
          />
          <div
            :style="{ width: `${(100 * raycast.dmFraction).toFixed(1)}%`, background: 'var(--dm)' }"
            title="Applied DM Command Keys"
          />
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.82rem; font-weight: 700">
          <span style="color: var(--spot-text)">SHWFS Spots: {{ (100 * raycast.spotFraction).toFixed(1) }}%</span>
          <span style="color: var(--dm-text)">Applied DM: {{ (100 * raycast.dmFraction).toFixed(1) }}%</span>
        </div>
      </div>

      <div class="panel-box">
        <div class="panel-label">
          <span>Radial Profile log₁₀ I(r)</span>
          <span class="unit-tag">r in λ/D</span>
        </div>
        <svg :viewBox="`0 0 ${curvesSvg.w} ${curvesSvg.h}`" class="svg-chart" role="img" aria-label="Query radial profile">
          <line :x1="curvesSvg.xCore" :x2="curvesSvg.xCore" :y1="curvesSvg.padT" :y2="curvesSvg.padT + curvesSvg.plotH" stroke="var(--muted)" stroke-dasharray="2,2" />
          <line :x1="curvesSvg.xNyq" :x2="curvesSvg.xNyq" :y1="curvesSvg.padT" :y2="curvesSvg.padT + curvesSvg.plotH" stroke="var(--navy)" stroke-dasharray="4,3" />
          <path :d="curvesSvg.radPath" fill="none" stroke="var(--spot)" stroke-width="2.1" />
          <text x="6" :y="curvesSvg.yR1 + 3" font-size="10" fill="var(--muted)">−1.5</text>
          <text x="6" :y="curvesSvg.yR3 + 3" font-size="10" fill="var(--muted)">−3.5</text>
          <text x="6" :y="curvesSvg.yR5 + 3" font-size="10" fill="var(--muted)">−5.2</text>
          <text x="40" :y="curvesSvg.h - 6" font-size="10" fill="var(--muted)">Radius r (2.44 Core · 16.0 Nyq · 32 λ/D)</text>
        </svg>
      </div>

      <div class="panel-box">
        <div class="panel-label">
          <span>Optical MTF & Diffraction Cutoff</span>
          <span class="unit-tag">u / (D/λ)</span>
        </div>
        <svg :viewBox="`0 0 ${curvesSvg.w} ${curvesSvg.h}`" class="svg-chart" role="img" aria-label="Query optical MTF">
          <line :x1="curvesSvg.xCutoff" :x2="curvesSvg.xCutoff" :y1="curvesSvg.padT" :y2="curvesSvg.padT + curvesSvg.plotH" stroke="var(--navy)" stroke-dasharray="3,2" />
          <path :d="curvesSvg.mtfPath" fill="none" stroke="var(--dm)" stroke-width="2.1" />
          <text x="8" :y="curvesSvg.yMTop + 3" font-size="10" fill="var(--muted)">0.45</text>
          <text x="8" :y="curvesSvg.yMMid + 3" font-size="10" fill="var(--muted)">0.25</text>
          <text x="8" :y="curvesSvg.yMBot + 3" font-size="10" fill="var(--muted)">0.00</text>
          <text x="40" :y="curvesSvg.h - 6" font-size="10" fill="var(--muted)">Spatial Freq u / (D/λ) · Cutoff at 1.0</text>
        </svg>
      </div>
    </div>
  </section>
</template>
