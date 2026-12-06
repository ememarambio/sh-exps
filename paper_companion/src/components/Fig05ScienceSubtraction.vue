<script setup>
import { ref, computed, onBeforeUnmount } from "vue";

const props = defineProps({
  data: { type: Object, required: true },
  media: { type: Object, default: null },
  baseUrl: { type: String, default: "./bundle/" },
});

const stackSlot = ref(Math.max(0, props.data.stack_milestones.length - 1));
const methodIdx = ref(props.data.method_names.length - 1);
const wipePct = ref(62);
const blinkObserved = ref(false);
const showCompanionRing = ref(true);
const playingStack = ref(false);
let stackTimer = null;

function stopStack() {
  if (stackTimer) {
    clearInterval(stackTimer);
    stackTimer = null;
  }
  playingStack.value = false;
}

function togglePlayStack() {
  if (props.data.stack_milestones.length <= 1) return;
  if (playingStack.value) {
    stopStack();
  } else {
    playingStack.value = true;
    stackTimer = setInterval(() => {
      stackSlot.value = (stackSlot.value + 1) % props.data.stack_milestones.length;
    }, 280);
  }
}

onBeforeUnmount(stopStack);

const curMilestone = computed(
  () => props.data.stack_milestones[Math.min(stackSlot.value, props.data.stack_milestones.length - 1)]
);
const maxIntegrationS = computed(() => {
  const arr = props.data.curves.integration_s;
  return arr.length > 0 ? arr[arr.length - 1] : curMilestone.value.integration_s;
});
const activeMethod = computed(() => curMilestone.value.methods[methodIdx.value]);

const snrBarScale = computed(() => {
  const flat = props.data.curves.snr_by_method.flat();
  return Math.max(12, ...flat);
});

// +y-up exported image parity: companion_yx_px = [y_cart, x_cart] where y_cart=0 is physical bottom.
const companionScreenPct = computed(() => {
  const n = props.data.scene_size_px;
  const [yCart, xCart] = props.data.companion_yx_px;
  return {
    left: `${((xCart + 0.5) / n) * 100}%`,
    top: `${(1 - (yCart + 0.5) / n) * 100}%`,
  };
});

// SVG Companion Matched-Filter SNR vs Integration Time T (0.2 -> 10.0 s)
const snrChart = computed(() => {
  const tArr = props.data.curves.integration_s;
  const snrMat = props.data.curves.snr_by_method;
  const w = 440;
  const h = 152;
  const padL = 38;
  const padR = 14;
  const padT = 12;
  const padB = 26;
  const tMin = tArr[0] ?? 0.2;
  const tMax = Math.max(tMin + 0.2, tArr[tArr.length - 1] ?? 10.0);
  const yMax = Math.max(10, Math.ceil(snrBarScale.value * 1.08));
  const sx = (t) => padL + ((t - tMin) / (tMax - tMin)) * (w - padL - padR);
  const sy = (v) => padT + ((yMax - Math.max(0, Math.min(yMax, v))) / yMax) * (h - padT - padB);
  const mkPath = (ys) =>
    ys.map((v, i) => `${i === 0 ? "M" : "L"}${sx(tArr[i]).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
  const milestoneDots = props.data.stack_milestones.map((m, idx) => ({
    idx,
    x: sx(m.integration_s),
    y: sy(m.methods[3].snr),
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
    yMax,
    isMulti: tArr.length > 1,
    onAxisPath: mkPath(snrMat[0]),
    meanPath: mkPath(snrMat[1]),
    zdmPath: mkPath(snrMat[2]),
    trPath: mkPath(snrMat[3]),
    milestoneDots,
    cursorX: sx(curMilestone.value.integration_s),
    y5Sigma: sy(5.0),
    yMid: sy(Math.round(yMax * 0.5)),
    yMidLabel: Math.round(yMax * 0.5),
  };
});

function onSnrChartClick(evt) {
  const ms = props.data.stack_milestones;
  if (ms.length <= 1) return;
  const svg = evt.currentTarget;
  const rect = svg.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (evt.clientX - rect.left) / Math.max(1, rect.width)));
  const svgX = nx * snrChart.value.w;
  const plotW = snrChart.value.w - snrChart.value.padL - snrChart.value.padR;
  const tClick =
    snrChart.value.tMin +
    Math.max(0, Math.min(1, (svgX - snrChart.value.padL) / Math.max(1, plotW))) *
      (snrChart.value.tMax - snrChart.value.tMin);
  let best = 0;
  let bestDist = Infinity;
  ms.forEach((m, i) => {
    const d = Math.abs(m.integration_s - tClick);
    if (d < bestDist) {
      bestDist = d;
      best = i;
    }
  });
  stackSlot.value = best;
}
</script>

<template>
  <section id="fig05" class="fig-section">
    <div class="fig-header">
      <div>
        <div class="fig-kicker">Figure 5 · Multi-Window Crowded-Field &amp; Companion Discovery</div>
        <h2 class="fig-title">
          PRIME-Style Crowded Field &amp; Δmag = {{ data.companion_dmag.toFixed(1) }} Companion Subtraction (0.2 →
          {{ maxIntegrationS.toFixed(1) }} s)
        </h2>
        <p class="fig-desc">
          Off-axis science field ({{ data.star_yx_px.length }} stars + faint companion) at
          <code>({{ data.field_xy_arcsec[0].toFixed(1) }}″, {{ data.field_xy_arcsec[1].toFixed(1) }}″)</code> stacked
          across <code>{{ data.stack_num_windows }}</code> windows
          (<code>{{ data.stack_total_frames.toLocaleString() }}</code> frames) with independent per-window Poisson photon
          + read noise and a close companion at <code>r = {{ data.companion_sep_lam_d.toFixed(1) }} λ/D</code> inside
          the anisoplanatic AO wing.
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
        <button
          v-if="data.stack_milestones.length > 1"
          class="ctrl-btn"
          type="button"
          :class="{ active: playingStack }"
          @click="togglePlayStack"
        >
          {{ playingStack ? "Pause Buildup" : `Play ${maxIntegrationS.toFixed(0)} s Buildup` }}
        </button>
        <div class="ctrl-group" style="flex: 1.25; min-width: 260px">
          <label for="f05-stack">Integration Stack:</label>
          <input
            id="f05-stack"
            v-model.number="stackSlot"
            class="ctrl-range"
            type="range"
            min="0"
            :max="data.stack_milestones.length - 1"
            :disabled="data.stack_milestones.length <= 1"
            style="flex: 1"
          />
          <span>
            T = {{ curMilestone.integration_s.toFixed(1) }} s ({{ curMilestone.window_count }}/{{
              data.stack_num_windows
            }}
            win)
          </span>
        </div>

        <div class="ctrl-group" style="flex: 0.9; min-width: 200px">
          <label for="f05-wipe">Curtain Wipe:</label>
          <input id="f05-wipe" v-model.number="wipePct" class="ctrl-range" type="range" min="0" max="100" style="flex: 1" />
          <span>{{ wipePct }}%</span>
        </div>
      </div>

      <div class="toolbar-row">
        <div class="ctrl-group" style="flex-wrap: wrap">
          <span>Subtraction Model:</span>
          <button
            v-for="(mName, mi) in data.method_names"
            :key="mName"
            class="ctrl-btn"
            type="button"
            :class="{ active: methodIdx === mi }"
            @click="methodIdx = mi"
          >
            {{ mName }}
          </button>
        </div>

        <div class="ctrl-group" style="margin-left: auto">
          <button
            class="ctrl-btn"
            type="button"
            :class="{ active: blinkObserved }"
            @click="blinkObserved = !blinkObserved"
          >
            {{ blinkObserved ? "Showing Observed" : "Blink Observed" }}
          </button>
          <button
            class="ctrl-btn"
            type="button"
            :class="{ active: showCompanionRing }"
            @click="showCompanionRing = !showCompanionRing"
          >
            Companion Ring
          </button>
        </div>
      </div>
    </div>

    <div class="grid-2">
      <div class="panel-box">
        <div class="panel-label" style="white-space: nowrap">
          <span>Curtain Wipe @ T = {{ curMilestone.integration_s.toFixed(1) }} s: Observed ↔ Residual (±5σ)</span>
          <span class="unit-tag">{{ data.pixel_scale_mas.toFixed(1) }} mas/px</span>
        </div>
        <div style="position: relative; width: 100%; aspect-ratio: 1 / 1; overflow: hidden; border-radius: 6px; border: 1px solid var(--divider)">
          <img
            :src="baseUrl + curMilestone.observed_img"
            alt="Observed stacked crowded star field (+y up)"
            style="position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; image-rendering: pixelated"
          />
          <img
            v-if="!blinkObserved"
            :src="baseUrl + activeMethod.residual_img"
            alt="PSF-subtracted residual pull map (+y up)"
            :style="{
              position: 'absolute',
              inset: 0,
              width: '100%',
              height: '100%',
              objectFit: 'cover',
              imageRendering: 'pixelated',
              clipPath: `inset(0 ${100 - wipePct}% 0 0)`,
            }"
          />
          <div
            v-if="!blinkObserved"
            :style="{
              position: 'absolute',
              left: `${wipePct}%`,
              top: 0,
              bottom: 0,
              width: '2px',
              background: 'var(--query)',
              pointerEvents: 'none',
            }"
          />
          <div
            v-if="showCompanionRing"
            :style="{
              position: 'absolute',
              left: companionScreenPct.left,
              top: companionScreenPct.top,
              width: '26px',
              height: '26px',
              transform: 'translate(-50%, -50%)',
              borderRadius: '50%',
              border: '2px solid var(--query)',
              boxShadow: '0 0 0 1px var(--ink)',
              pointerEvents: 'none',
            }"
          />
        </div>
      </div>

      <div class="panel-box" style="display: flex; flex-direction: column; justify-content: space-between; gap: 0.65rem">
        <div v-if="snrChart.isMulti">
          <div class="panel-label">
            <span>Companion Matched-Filter SNR vs Integration T</span>
            <span class="unit-tag">5σ Discovery Threshold</span>
          </div>
          <svg
            :viewBox="`0 0 ${snrChart.w} ${snrChart.h}`"
            class="svg-chart"
            style="cursor: pointer"
            role="img"
            aria-label="Companion SNR versus stacked integration time"
            @click="onSnrChartClick"
          >
            <line
              :x1="snrChart.padL"
              :x2="snrChart.w - snrChart.padR"
              :y1="snrChart.y5Sigma"
              :y2="snrChart.y5Sigma"
              stroke="var(--ink)"
              stroke-width="1.0"
              stroke-dasharray="3,3"
            />
            <line
              :x1="snrChart.padL"
              :x2="snrChart.w - snrChart.padR"
              :y1="snrChart.yMid"
              :y2="snrChart.yMid"
              stroke="var(--divider)"
              stroke-dasharray="2,3"
            />
            <path :d="snrChart.onAxisPath" fill="none" stroke="var(--omega)" stroke-width="1.6" stroke-dasharray="6,3,2,3" />
            <path :d="snrChart.meanPath" fill="none" stroke="var(--muted)" stroke-width="1.6" stroke-dasharray="5,3" />
            <path :d="snrChart.zdmPath" fill="none" stroke="var(--dm)" stroke-width="1.8" />
            <path :d="snrChart.trPath" fill="none" stroke="var(--spot)" stroke-width="2.3" />
            <circle
              v-for="pt in snrChart.milestoneDots"
              :key="pt.idx"
              :cx="pt.x"
              :cy="pt.y"
              :r="pt.idx === stackSlot ? 4.2 : 2.3"
              :fill="pt.idx === stackSlot ? 'var(--navy)' : 'var(--spot)'"
            />
            <line
              :x1="snrChart.cursorX"
              :x2="snrChart.cursorX"
              :y1="snrChart.padT"
              :y2="snrChart.h - snrChart.padB"
              stroke="var(--navy)"
              stroke-width="1.4"
              stroke-dasharray="3,2"
            />
            <text x="5" :y="snrChart.padT + 8" font-size="10" fill="var(--muted)">{{ snrChart.yMax }}σ</text>
            <text x="5" :y="snrChart.yMid + 3" font-size="10" fill="var(--muted)">{{ snrChart.yMidLabel }}σ</text>
            <text x="5" :y="snrChart.y5Sigma + 3" font-size="10" fill="var(--ink)">5σ</text>
            <text :x="snrChart.padL" :y="snrChart.h - 7" font-size="10" fill="var(--muted)">
              Stacked T (s) · Baselines flatline ~6σ · Teal PSFR climbs ∝ √T
            </text>
          </svg>
        </div>

        <div>
          <div class="panel-label">
            <span>4-Way Companion Metrics @ T = {{ curMilestone.integration_s.toFixed(1) }} s</span>
            <span class="unit-tag">Δmag = {{ data.companion_dmag.toFixed(1) }}</span>
          </div>
          <div v-for="(m, mi) in curMilestone.methods" :key="m.name" style="margin-bottom: 0.5rem">
            <div style="display: flex; justify-content: space-between; font-size: 0.8rem; font-weight: 600; margin-bottom: 0.16rem">
              <span :style="{ fontWeight: mi === methodIdx ? '800' : '600' }">{{ m.name }}</span>
              <span>SNR {{ m.snr.toFixed(2) }}σ · |Δmag| {{ Math.abs(m.dmag_bias).toFixed(3) }} · {{ m.astrometry_error_mas.toFixed(1) }} mas</span>
            </div>
            <div style="height: 10px; background: var(--panel); border-radius: 999px; overflow: hidden; border: 1px solid var(--border)">
              <div
                :style="{
                  width: `${Math.min(100, Math.max(4, (m.snr / snrBarScale) * 100)).toFixed(1)}%`,
                  height: '100%',
                  background: mi === 3 ? 'var(--spot)' : mi === 2 ? 'var(--dm)' : mi === 0 ? 'var(--omega)' : 'var(--muted)',
                }"
              />
            </div>
          </div>
        </div>

        <div class="metric-row" style="margin-top: 0">
          <div class="metric-chip">
            <div class="k">Companion SNR ({{ curMilestone.integration_s.toFixed(1) }} s)</div>
            <div class="v">{{ activeMethod.snr.toFixed(2) }} σ</div>
          </div>
          <div class="metric-chip">
            <div class="k">Photometric Δmag Bias</div>
            <div class="v">
              {{ activeMethod.dmag_bias >= 0 ? "+" : "" }}{{ activeMethod.dmag_bias.toFixed(3) }} mag ({{
                activeMethod.flux_rel_error_pct >= 0 ? "+" : ""
              }}{{ activeMethod.flux_rel_error_pct.toFixed(1) }}%)
            </div>
          </div>
          <div class="metric-chip">
            <div class="k">Astrometric Centroid Error</div>
            <div class="v">{{ activeMethod.astrometry_error_mas.toFixed(2) }} mas</div>
          </div>
        </div>
      </div>
    </div>
  </section>
</template>
