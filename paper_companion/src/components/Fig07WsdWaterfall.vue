<script setup>
import { ref, computed, watch, onMounted } from "vue";
import { drawWaterfallKymograph } from "../utils/colormaps.js";

const props = defineProps({
  data: { type: Object, required: true },
  media: { type: Object, default: null },
  baseUrl: { type: String, default: "./bundle/" },
});

const stepIdx = ref(props.data.steps.length - 1);
const showMse = ref(Boolean(props.data.has_mse_comparison));
const showCons = ref(Boolean(props.data.has_consistency_branch));
const wfLeftCanvas = ref(null);
const wfRightCanvas = ref(null);
const draggingWf = ref(false);

const curStep = computed(() => props.data.steps[stepIdx.value]);
const curLr = computed(() => props.data.lr[stepIdx.value] ?? 0);
const curMuon = computed(() => props.data.muon_grad_norm[stepIdx.value] ?? 0);
const curAdamw = computed(() => props.data.adamw_grad_norm[stepIdx.value] ?? 0);

const curPhaseName = computed(() => {
  const s = curStep.value;
  if (s < props.data.warmup_end_step) return "Linear Warmup";
  if (s < props.data.cooldown_start_step) return "Constant WSD Plateau";
  return "1 − √τ Cooldown (Post .stable.pt)";
});

const rightWaterfallMatrix = computed(() => {
  const hMat = props.data.dex_waterfall_hellinger;
  const cMat = props.data.dex_waterfall_consistency;
  if (!showCons.value || !props.data.has_consistency_branch) return hMat;
  return hMat.map((row, si) =>
    row.map((val, ri) => {
      const cVal = cMat[si] ? cMat[si][ri] : null;
      return cVal !== null && cVal !== undefined ? cVal : val;
    })
  );
});

const wfMaxDex = computed(() => {
  let mx = 0.25;
  for (const mat of [props.data.dex_waterfall_hellinger, props.data.dex_waterfall_mse]) {
    if (!mat) continue;
    for (const row of mat) {
      for (const v of row) {
        if (v !== null && v !== undefined && v > mx) mx = v;
      }
    }
  }
  return Math.min(0.65, mx);
});

function renderWaterfalls() {
  const rCenters = props.data.radial_centers_lam_d;
  const leftMat = props.data.has_mse_comparison
    ? props.data.dex_waterfall_mse
    : props.data.dex_waterfall_hellinger;
  drawWaterfallKymograph(wfLeftCanvas.value, leftMat, rCenters, 32.0, 0.0, wfMaxDex.value);
  drawWaterfallKymograph(wfRightCanvas.value, rightWaterfallMatrix.value, rCenters, 32.0, 0.0, wfMaxDex.value);
}

watch([showCons, rightWaterfallMatrix], renderWaterfalls, { flush: "post" });
onMounted(renderWaterfalls);

function scrubFromWfEvent(evt) {
  const rect = evt.currentTarget.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (evt.clientX - rect.left) / Math.max(1, rect.width)));
  stepIdx.value = Math.round(frac * (props.data.steps.length - 1));
}

function onWfPointerDown(evt) {
  draggingWf.value = true;
  if (evt.currentTarget.setPointerCapture) evt.currentTarget.setPointerCapture(evt.pointerId);
  scrubFromWfEvent(evt);
}

function onWfPointerMove(evt) {
  if (draggingWf.value) scrubFromWfEvent(evt);
}

function onWfPointerUp() {
  draggingWf.value = false;
}

const wfCursorPct = computed(() =>
  props.data.steps.length <= 1 ? 0 : (stepIdx.value / (props.data.steps.length - 1)) * 100
);

const wfStablePct = computed(() => {
  const sMax = Math.max(1, props.data.steps[props.data.steps.length - 1]);
  return (props.data.cooldown_start_step / sMax) * 100;
});

const charts = computed(() => {
  const rArr = props.data.radial_centers_lam_d;
  const uArr = props.data.mtf_centers_u_norm;
  const idx = stepIdx.value;
  const dexH = props.data.dex_waterfall_hellinger[idx] || [];
  const dexM = props.data.dex_waterfall_mse[idx] || [];
  const dexC = props.data.dex_waterfall_consistency[idx] || [];
  const mtfH = props.data.mtf_waterfall_hellinger[idx] || [];
  const mtfM = props.data.mtf_waterfall_mse[idx] || [];
  const mtfC = props.data.mtf_waterfall_consistency[idx] || [];

  const w = 440;
  const h = 175;
  const padL = 44;
  const padR = 14;
  const padT = 14;
  const padB = 26;

  const dexMax = Math.max(0.45, wfMaxDex.value * 1.1);
  const sxR = (r) => padL + (Math.min(32, r) / 32) * (w - padL - padR);
  const syD = (v) => padT + ((dexMax - Math.max(0, Math.min(dexMax, v ?? 0))) / dexMax) * (h - padT - padB);
  const mkR = (ys) => {
    const pts = [];
    for (let i = 0; i < rArr.length; i++) {
      if (rArr[i] <= 32 && ys[i] !== null && ys[i] !== undefined) {
        pts.push(`${pts.length === 0 ? "M" : "L"}${sxR(rArr[i]).toFixed(1)},${syD(ys[i]).toFixed(1)}`);
      }
    }
    return pts.join(" ");
  };

  const mtfMax = 0.35;
  const sxU = (u) => padL + (Math.min(1.25, u) / 1.25) * (w - padL - padR);
  const syM = (v) => padT + ((mtfMax - Math.max(0, Math.min(mtfMax, v ?? 0))) / mtfMax) * (h - padT - padB);
  const mkU = (ys) => {
    const pts = [];
    for (let i = 0; i < uArr.length; i++) {
      if (uArr[i] <= 1.25 && ys[i] !== null && ys[i] !== undefined) {
        pts.push(`${pts.length === 0 ? "M" : "L"}${sxU(uArr[i]).toFixed(1)},${syM(ys[i]).toFixed(1)}`);
      }
    }
    return pts.join(" ");
  };

  // Schedule + twin-scaled gradient norms
  const sArr = props.data.steps;
  const sMax = Math.max(1, sArr[sArr.length - 1]);
  const lrMax = Math.max(1e-6, ...props.data.lr.filter((v) => v !== null)) * 1.15;
  const gMax = Math.max(
    0.5,
    ...props.data.muon_grad_norm.filter((v) => v !== null),
    ...props.data.adamw_grad_norm.filter((v) => v !== null)
  ) * 1.15;
  const schedW = w * 2;
  const schedH = 122;
  const sxS = (s) => padL + (s / sMax) * (schedW - padL - 44);
  const syL = (v) => padT + ((lrMax - (v ?? 0)) / lrMax) * (schedH - padT - 24);
  const syG = (v) => padT + ((gMax - (v ?? 0)) / gMax) * (schedH - padT - 24);
  const lrPath = sArr
    .map((s, i) => `${i === 0 ? "M" : "L"}${sxS(s).toFixed(1)},${syL(props.data.lr[i]).toFixed(1)}`)
    .join(" ");
  const muonPath = sArr
    .map((s, i) => `${i === 0 ? "M" : "L"}${sxS(s).toFixed(1)},${syG(props.data.muon_grad_norm[i]).toFixed(1)}`)
    .join(" ");
  const adamwPath = sArr
    .map((s, i) => `${i === 0 ? "M" : "L"}${sxS(s).toFixed(1)},${syG(props.data.adamw_grad_norm[i]).toFixed(1)}`)
    .join(" ");

  return {
    w,
    h,
    padT,
    plotH: h - padT - padB,
    xCore: sxR(2.44),
    xNyq: sxR(16.0),
    xCut: sxU(1.0),
    dexMax: dexMax.toFixed(2),
    dexMid: (0.5 * dexMax).toFixed(2),
    mtfMax: mtfMax.toFixed(2),
    mtfMid: (0.5 * mtfMax).toFixed(2),
    dexHPath: mkR(dexH),
    dexMPath: mkR(dexM),
    dexCPath: mkR(dexC),
    mtfHPath: mkU(mtfH),
    mtfMPath: mkU(mtfM),
    mtfCPath: mkU(mtfC),
    schedW,
    schedH,
    lrPath,
    muonPath,
    adamwPath,
    lrTopLabel: (lrMax * 1e4).toFixed(1),
    gTopLabel: gMax.toFixed(1),
    xStable: sxS(props.data.cooldown_start_step),
    xCursor: sxS(curStep.value),
  };
});
</script>

<template>
  <section id="fig07" class="fig-section">
    <div class="fig-header">
      <div>
        <div class="fig-kicker">Figure 7 · Optimization Dynamics & Spatial-Frequency Tightening</div>
        <h2 class="fig-title">WSD Schedule Waterfall: Pixel MSE vs Squared Hellinger & .stable.pt Branching</h2>
        <p class="fig-desc">
          Click or drag across the 2D Step × <code>λ/D</code> spatial-frequency waterfalls to scrub linear warmup, the
          constant <code>Muon + 2-group AdamW</code> plateau, the pre-cooldown <code>&lt;stem&gt;.stable.pt</code>
          branch point, and the <code>1 − √τ</code> cooldown.
        </p>
      </div>
      <div v-if="media" class="media-links">
        <a class="pill-link" :href="baseUrl + media.pdf" target="_blank" rel="noopener">300 DPI PDF</a>
        <a class="pill-link" :href="baseUrl + media.png" target="_blank" rel="noopener">PNG Twin</a>
        <a class="pill-link" :href="baseUrl + media.video" target="_blank" rel="noopener">20 fps MP4</a>
      </div>
    </div>

    <div class="toolbar">
      <div class="ctrl-group" style="flex: 1; min-width: 230px">
        <label for="f07-step">Optimizer Update:</label>
        <input
          id="f07-step"
          v-model.number="stepIdx"
          class="ctrl-range"
          type="range"
          min="0"
          :max="data.steps.length - 1"
          style="flex: 1"
        />
        <span>Step {{ curStep }} / {{ data.total_updates }} ({{ curPhaseName }})</span>
      </div>
      <div class="ctrl-group">
        <button
          v-if="data.has_mse_comparison"
          class="ctrl-btn"
          :class="{ active: showMse }"
          @click="showMse = !showMse"
        >
          Pixel MSE Control
        </button>
        <button
          v-if="data.has_consistency_branch"
          class="ctrl-btn"
          :class="{ active: showCons }"
          @click="showCons = !showCons"
        >
          + 0.1× Fraunhofer Branch
        </button>
      </div>
    </div>

    <div class="panel-box" style="margin-bottom: 0.9rem">
      <div class="panel-label">
        <span>WSD Learning Rate (×10⁻⁴, Left) & Independent Pool Grad Norms ‖g‖ (Right)</span>
        <span class="unit-tag">
          LR {{ (curLr * 1e4).toFixed(2) }}×10⁻⁴ · Muon ‖g‖ {{ curMuon.toFixed(2) }} · AdamW ‖g‖ {{ curAdamw.toFixed(2) }}
        </span>
      </div>
      <svg :viewBox="`0 0 ${charts.schedW} ${charts.schedH}`" class="svg-chart" role="img" aria-label="WSD learning rate schedule">
        <line :x1="charts.xStable" :x2="charts.xStable" y1="14" :y2="charts.schedH - 24" stroke="var(--omega)" stroke-width="1.6" stroke-dasharray="4,3" />
        <path :d="charts.muonPath" fill="none" stroke="var(--spot)" stroke-width="1.5" opacity="0.85" />
        <path :d="charts.adamwPath" fill="none" stroke="var(--dm)" stroke-width="1.5" stroke-dasharray="4,3" opacity="0.85" />
        <path :d="charts.lrPath" fill="none" stroke="var(--navy)" stroke-width="2.2" />
        <line :x1="charts.xCursor" :x2="charts.xCursor" y1="14" :y2="charts.schedH - 24" stroke="var(--ink)" stroke-width="1.6" stroke-dasharray="2,2" />
        <text x="6" y="22" font-size="10.5" fill="var(--navy)">{{ charts.lrTopLabel }}</text>
        <text x="6" :y="charts.schedH - 26" font-size="10.5" fill="var(--navy)">0.0</text>
        <text :x="charts.schedW - 6" y="22" text-anchor="end" font-size="10.5" fill="var(--dm-text)">‖g‖ {{ charts.gTopLabel }}</text>
        <text :x="charts.schedW - 6" :y="charts.schedH - 26" text-anchor="end" font-size="10.5" fill="var(--dm-text)">0.0</text>
        <text :x="charts.xStable + 10" y="34" font-size="10.5" fill="var(--omega-text)">.stable.pt (Step {{ data.cooldown_start_step }})</text>
        <text x="44" :y="charts.schedH - 7" font-size="10.5" fill="var(--muted)">
          Update Step (0 → {{ data.total_updates }}) · Navy: LR · Teal: Muon ‖g‖ · Coral: AdamW ‖g‖
        </text>
      </svg>
    </div>

    <!-- Interactive 2D Step x Radius (lam/D) Waterfall Kymographs -->
    <div class="grid-2" style="margin-bottom: 0.9rem">
      <div class="panel-box">
        <div class="panel-label">
          <span>2D Waterfall — Pixel MSE Radial Error (dex)</span>
          <span class="unit-tag">Click / Drag Step · +y = 32 λ/D</span>
        </div>
        <div
          style="position: relative; width: 100%; height: 155px; border-radius: 5px; overflow: hidden; border: 1px solid var(--divider); cursor: ew-resize; touch-action: none"
          @pointerdown="onWfPointerDown"
          @pointermove="onWfPointerMove"
          @pointerup="onWfPointerUp"
          @pointercancel="onWfPointerUp"
        >
          <canvas ref="wfLeftCanvas" style="width: 100%; height: 100%; display: block; image-rendering: pixelated" aria-label="Pixel MSE 2D waterfall kymograph" />
          <!-- r = 16 lam/D SHWFS Nyquist guide (50% height) & r = 2.44 lam/D core guide -->
          <div style="position: absolute; left: 0; right: 0; bottom: 50%; border-top: 1.5px dashed #67d4f8; pointer-events: none" />
          <div style="position: absolute; left: 0; right: 0; bottom: 7.6%; border-top: 1px dotted #ffffff; pointer-events: none" />
          <div :style="{ position: 'absolute', left: `${wfStablePct}%`, top: 0, bottom: 0, borderLeft: '1.5px dashed var(--omega)', pointerEvents: 'none' }" />
          <div :style="{ position: 'absolute', left: `${wfCursorPct}%`, top: 0, bottom: 0, width: '2px', background: '#ffffff', boxShadow: '0 0 0 1px #19272e', pointerEvents: 'none' }" />
          <span style="position: absolute; left: 6px; top: 4px; font-size: 10px; font-weight: 700; color: #ffffff; text-shadow: 0 1px 2px #000">32 λ/D</span>
          <span style="position: absolute; left: 6px; top: 46%; font-size: 10px; font-weight: 700; color: #67d4f8; text-shadow: 0 1px 2px #000">16 λ/D Nyq</span>
          <span style="position: absolute; left: 6px; bottom: 3px; font-size: 10px; font-weight: 700; color: #19272e; background: rgba(255,255,255,0.75); padding: 0 3px; border-radius: 2px">0 λ/D</span>
        </div>
      </div>

      <div class="panel-box">
        <div class="panel-label">
          <span>2D Waterfall — Sq. Hellinger {{ showCons ? "+ .stable.pt Branch" : "" }} (dex)</span>
          <span class="unit-tag">0.0 → {{ wfMaxDex.toFixed(2) }} dex</span>
        </div>
        <div
          style="position: relative; width: 100%; height: 155px; border-radius: 5px; overflow: hidden; border: 1px solid var(--divider); cursor: ew-resize; touch-action: none"
          @pointerdown="onWfPointerDown"
          @pointermove="onWfPointerMove"
          @pointerup="onWfPointerUp"
          @pointercancel="onWfPointerUp"
        >
          <canvas ref="wfRightCanvas" style="width: 100%; height: 100%; display: block; image-rendering: pixelated" aria-label="Squared Hellinger 2D waterfall kymograph" />
          <div style="position: absolute; left: 0; right: 0; bottom: 50%; border-top: 1.5px dashed #67d4f8; pointer-events: none" />
          <div style="position: absolute; left: 0; right: 0; bottom: 7.6%; border-top: 1px dotted #ffffff; pointer-events: none" />
          <div :style="{ position: 'absolute', left: `${wfStablePct}%`, top: 0, bottom: 0, borderLeft: '1.5px dashed var(--omega)', pointerEvents: 'none' }" />
          <div :style="{ position: 'absolute', left: `${wfCursorPct}%`, top: 0, bottom: 0, width: '2px', background: '#ffffff', boxShadow: '0 0 0 1px #19272e', pointerEvents: 'none' }" />
          <span style="position: absolute; right: 6px; top: 4px; font-size: 10px; font-weight: 700; color: #19272e; background: rgba(255,255,255,0.82); padding: 0 4px; border-radius: 2px">.stable.pt @ {{ data.cooldown_start_step }}</span>
        </div>
      </div>
    </div>

    <div style="margin: -0.35rem 0 0.9rem; padding: 0 0.25rem">
      <div style="height: 8px; border-radius: 4px; background: linear-gradient(90deg, #fcfdbf, #fe9f6d, #de4968, #8c2981, #3b0f70, #000004)" />
      <div style="display: flex; justify-content: space-between; font-size: 0.73rem; color: var(--muted); margin-top: 0.14rem">
        <span>0.00 dex (Exact Halo Match)</span>
        <span>2D Waterfall Color Scale — Radial Log-Intensity Error (dex)</span>
        <span>{{ wfMaxDex.toFixed(2) }} dex</span>
      </div>
    </div>

    <div class="grid-2">
      <div class="panel-box">
        <div class="panel-label">
          <span>Radial Error (dex) @ Step {{ curStep }}</span>
          <span class="unit-tag">dex (lower is better)</span>
        </div>
        <svg :viewBox="`0 0 ${charts.w} ${charts.h}`" class="svg-chart" role="img" aria-label="Radial dex error slice">
          <line :x1="charts.xCore" :x2="charts.xCore" :y1="charts.padT" :y2="charts.padT + charts.plotH" stroke="var(--muted)" stroke-dasharray="2,2" />
          <line :x1="charts.xNyq" :x2="charts.xNyq" :y1="charts.padT" :y2="charts.padT + charts.plotH" stroke="var(--navy)" stroke-dasharray="4,3" />
          <path v-if="showMse && charts.dexMPath" :d="charts.dexMPath" fill="none" stroke="var(--dm)" stroke-width="1.9" stroke-dasharray="5,3" />
          <path :d="charts.dexHPath" fill="none" stroke="var(--spot)" stroke-width="2.2" />
          <path v-if="showCons && charts.dexCPath" :d="charts.dexCPath" fill="none" stroke="var(--omega)" stroke-width="2.2" />
          <text x="6" y="22" font-size="10" fill="var(--muted)">{{ charts.dexMax }}</text>
          <text x="6" :y="charts.padT + charts.plotH / 2 + 3" font-size="10" fill="var(--muted)">{{ charts.dexMid }}</text>
          <text x="6" :y="charts.h - 26" font-size="10" fill="var(--muted)">0.00</text>
          <text x="44" :y="charts.h - 8" font-size="10.5" fill="var(--muted)">
            r (λ/D) · Teal: Sq. Hellinger · Coral: Pixel MSE · Lavender: +0.1× Fraun.
          </text>
        </svg>
      </div>

      <div class="panel-box">
        <div class="panel-label">
          <span>Radial Optical MTF Relative Error @ Step {{ curStep }}</span>
          <span class="unit-tag">u / (D/λ)</span>
        </div>
        <svg :viewBox="`0 0 ${charts.w} ${charts.h}`" class="svg-chart" role="img" aria-label="MTF error slice">
          <line :x1="charts.xCut" :x2="charts.xCut" :y1="charts.padT" :y2="charts.padT + charts.plotH" stroke="var(--navy)" stroke-dasharray="3,2" />
          <path v-if="showMse && charts.mtfMPath" :d="charts.mtfMPath" fill="none" stroke="var(--dm)" stroke-width="1.9" stroke-dasharray="5,3" />
          <path :d="charts.mtfHPath" fill="none" stroke="var(--spot)" stroke-width="2.2" />
          <path v-if="showCons && charts.mtfCPath" :d="charts.mtfCPath" fill="none" stroke="var(--omega)" stroke-width="2.2" />
          <text x="6" y="22" font-size="10" fill="var(--muted)">{{ charts.mtfMax }}</text>
          <text x="6" :y="charts.padT + charts.plotH / 2 + 3" font-size="10" fill="var(--muted)">{{ charts.mtfMid }}</text>
          <text x="6" :y="charts.h - 26" font-size="10" fill="var(--muted)">0.00</text>
          <text x="44" :y="charts.h - 8" font-size="10.5" fill="var(--muted)">
            Normalized Spatial Freq u / (D/λ) · Diffraction Cutoff at 1.0
          </text>
        </svg>
      </div>
    </div>
  </section>
</template>
