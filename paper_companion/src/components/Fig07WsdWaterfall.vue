<script setup>
import { ref, computed } from "vue";

const props = defineProps({
  data: { type: Object, required: true },
  media: { type: Object, default: null },
  baseUrl: { type: String, default: "./bundle/" },
});

const stepIdx = ref(props.data.steps.length - 1);
const showMse = ref(Boolean(props.data.has_mse_comparison));
const showCons = ref(Boolean(props.data.has_consistency_branch));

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
  const padL = 42;
  const padR = 14;
  const padT = 14;
  const padB = 26;

  const dexMax = 0.65;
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

  const mtfMax = 0.55;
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

  // Schedule curve
  const sArr = props.data.steps;
  const sMax = Math.max(1, sArr[sArr.length - 1]);
  const lrMax = Math.max(1e-6, ...props.data.lr.filter((v) => v !== null));
  const sxS = (s) => padL + (s / sMax) * (w * 2 - padL - padR);
  const syL = (v) => padT + ((lrMax - (v ?? 0)) / lrMax) * (115 - padT - 22);
  const lrPath = sArr
    .map((s, i) => `${i === 0 ? "M" : "L"}${sxS(s).toFixed(1)},${syL(props.data.lr[i]).toFixed(1)}`)
    .join(" ");

  return {
    w,
    h,
    padT,
    plotH: h - padT - padB,
    xCore: sxR(2.44),
    xNyq: sxR(16.0),
    xCut: sxU(1.0),
    dexHPath: mkR(dexH),
    dexMPath: mkR(dexM),
    dexCPath: mkR(dexC),
    mtfHPath: mkU(mtfH),
    mtfMPath: mkU(mtfM),
    mtfCPath: mkU(mtfC),
    schedW: w * 2,
    lrPath,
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
          Scrub across linear warmup, the constant <code>Muon + 2-group AdamW</code> plateau, the pre-cooldown
          <code>&lt;stem&gt;.stable.pt</code> branch point, and the <code>1 − √τ</code> cooldown to see why core-dominated
          Pixel MSE stalls in the outer fitting halo (<code>r &gt; 16 λ/D</code>) while Squared Hellinger and
          <code>0.1×</code> Fraunhofer consistency tighten high spatial frequencies.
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
        <span>Warmup–Stable–Decay (WSD) Learning Rate & .stable.pt Cooldown Boundary</span>
        <span class="unit-tag">
          LR {{ (curLr * 1e4).toFixed(2) }}×10⁻⁴ · Muon ‖g‖ {{ curMuon.toFixed(2) }} · AdamW ‖g‖ {{ curAdamw.toFixed(2) }}
        </span>
      </div>
      <svg :viewBox="`0 0 ${charts.schedW} 115`" class="svg-chart" role="img" aria-label="WSD learning rate schedule">
        <line :x1="charts.xStable" :x2="charts.xStable" y1="12" y2="93" stroke="var(--omega)" stroke-width="1.6" stroke-dasharray="4,3" />
        <path :d="charts.lrPath" fill="none" stroke="var(--navy)" stroke-width="2.2" />
        <line :x1="charts.xCursor" :x2="charts.xCursor" y1="12" y2="93" stroke="var(--dm)" stroke-width="1.8" />
        <text :x="charts.xStable + 5" y="24" font-size="11" fill="var(--omega-text)">.stable.pt (Step {{ data.cooldown_start_step }})</text>
        <text x="44" y="108" font-size="11" fill="var(--muted)">Optimizer Update Step (0 → {{ data.total_updates }})</text>
      </svg>
    </div>

    <div class="grid-2">
      <div class="panel-box">
        <div class="panel-label">
          <span>Radial Log-Intensity Error Δ_dex(r) @ Step {{ curStep }}</span>
          <span class="unit-tag">dex (lower is better)</span>
        </div>
        <svg :viewBox="`0 0 ${charts.w} ${charts.h}`" class="svg-chart" role="img" aria-label="Radial dex error slice">
          <line :x1="charts.xCore" :x2="charts.xCore" :y1="charts.padT" :y2="charts.padT + charts.plotH" stroke="var(--muted)" stroke-dasharray="2,2" />
          <line :x1="charts.xNyq" :x2="charts.xNyq" :y1="charts.padT" :y2="charts.padT + charts.plotH" stroke="var(--navy)" stroke-dasharray="4,3" />
          <path v-if="showMse && charts.dexMPath" :d="charts.dexMPath" fill="none" stroke="var(--dm)" stroke-width="1.9" stroke-dasharray="5,3" />
          <path :d="charts.dexHPath" fill="none" stroke="var(--spot)" stroke-width="2.2" />
          <path v-if="showCons && charts.dexCPath" :d="charts.dexCPath" fill="none" stroke="var(--omega)" stroke-width="2.2" />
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
          <text x="44" :y="charts.h - 8" font-size="10.5" fill="var(--muted)">
            Normalized Spatial Freq u / (D/λ) · Diffraction Cutoff at 1.0
          </text>
        </svg>
      </div>
    </div>
  </section>
</template>
