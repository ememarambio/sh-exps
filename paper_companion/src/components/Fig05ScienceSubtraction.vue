<script setup>
import { ref, computed } from "vue";

const props = defineProps({
  data: { type: Object, required: true },
  media: { type: Object, default: null },
  baseUrl: { type: String, default: "./bundle/" },
});

const methodIdx = ref(props.data.methods.length - 1);
const wipePct = ref(58);
const blinkObserved = ref(false);
const showCompanionRing = ref(true);

const activeMethod = computed(() => props.data.methods[methodIdx.value]);

// +y-up exported image parity: companion_yx_px = [y_cart, x_cart] where y_cart=0 is physical bottom.
const companionScreenPct = computed(() => {
  const n = props.data.scene_size_px;
  const [yCart, xCart] = props.data.companion_yx_px;
  return {
    left: `${((xCart + 0.5) / n) * 100}%`,
    top: `${(1 - (yCart + 0.5) / n) * 100}%`,
  };
});
</script>

<template>
  <section id="fig05" class="fig-section">
    <div class="fig-header">
      <div>
        <div class="fig-kicker">Figure 5 · Off-Axis Crowded-Field & Companion Discovery</div>
        <h2 class="fig-title">
          PRIME-Style Crowded Field & Δmag = {{ data.companion_dmag.toFixed(1) }} Close-Companion Subtraction
        </h2>
        <p class="fig-desc">
          Off-axis science field at
          <code>({{ data.field_xy_arcsec[0].toFixed(1) }}″, {{ data.field_xy_arcsec[1].toFixed(1) }}″)</code> with Poisson
          shot + detector read noise and a faint companion embedded at
          <code>r = {{ data.companion_sep_lam_d.toFixed(1) }} λ/D</code> inside the anisoplanatic AO wing.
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
        <span>Subtraction Model:</span>
        <button
          v-for="(m, mi) in data.methods"
          :key="m.name"
          class="ctrl-btn"
          :class="{ active: methodIdx === mi }"
          @click="methodIdx = mi"
        >
          {{ m.name }}
        </button>
      </div>
      <div class="ctrl-group" style="flex: 1; min-width: 190px">
        <label for="f05-wipe">Curtain Wipe:</label>
        <input id="f05-wipe" v-model.number="wipePct" class="ctrl-range" type="range" min="0" max="100" style="flex: 1" />
        <span>{{ wipePct }}%</span>
      </div>
      <div class="ctrl-group">
        <button
          class="ctrl-btn"
          :class="{ active: blinkObserved }"
          @mousedown="blinkObserved = true"
          @mouseup="blinkObserved = false"
          @mouseleave="blinkObserved = false"
          @click="blinkObserved = !blinkObserved"
        >
          {{ blinkObserved ? "Showing Observed" : "Blink Observed" }}
        </button>
        <button class="ctrl-btn" :class="{ active: showCompanionRing }" @click="showCompanionRing = !showCompanionRing">
          Companion Ring
        </button>
      </div>
    </div>

    <div class="grid-2">
      <div class="panel-box">
        <div class="panel-label" style="white-space: nowrap">
          <span>Curtain Wipe: Observed (log₁₀ e⁻) ↔ Residual (±5σ)</span>
          <span class="unit-tag">{{ data.pixel_scale_mas.toFixed(1) }} mas/px</span>
        </div>
        <div style="position: relative; width: 100%; aspect-ratio: 1 / 1; overflow: hidden; border-radius: 6px; border: 1px solid var(--divider)">
          <img
            :src="baseUrl + data.observed_img"
            alt="Observed crowded star field (+y up)"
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

      <div class="panel-box" style="display: flex; flex-direction: column; justify-content: space-between">
        <div>
          <div class="panel-label">
            <span>4-Way Companion Recovery & Science Metrics</span>
            <span class="unit-tag">Δmag = {{ data.companion_dmag.toFixed(1) }}</span>
          </div>
          <div v-for="(m, mi) in data.methods" :key="m.name" style="margin-bottom: 0.65rem">
            <div style="display: flex; justify-content: space-between; font-size: 0.82rem; font-weight: 600; margin-bottom: 0.2rem">
              <span :style="{ fontWeight: mi === methodIdx ? '800' : '600' }">{{ m.name }}</span>
              <span>SNR {{ m.snr.toFixed(2) }}σ · |Δmag| {{ Math.abs(m.dmag_bias).toFixed(3) }} · {{ m.astrometry_error_mas.toFixed(1) }} mas</span>
            </div>
            <div style="height: 12px; background: var(--panel); border-radius: 999px; overflow: hidden; border: 1px solid var(--border)">
              <div
                :style="{
                  width: `${Math.min(100, Math.max(4, (m.snr / 16) * 100)).toFixed(1)}%`,
                  height: '100%',
                  background: mi === 3 ? 'var(--spot)' : mi === 2 ? 'var(--dm)' : 'var(--muted)',
                }"
              />
            </div>
          </div>
        </div>

        <div class="metric-row">
          <div class="metric-chip">
            <div class="k">Selected Companion SNR</div>
            <div class="v">{{ activeMethod.snr.toFixed(2) }} σ</div>
          </div>
          <div class="metric-chip">
            <div class="k">Photometric Δmag Bias</div>
            <div class="v">{{ activeMethod.dmag_bias >= 0 ? "+" : "" }}{{ activeMethod.dmag_bias.toFixed(3) }} mag</div>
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
