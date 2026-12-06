<script setup>
import { ref, onMounted } from "vue";
import Fig01ExposureCinema from "./components/Fig01ExposureCinema.vue";
import Fig02WhiskerWeather from "./components/Fig02WhiskerWeather.vue";
import Fig03FlowingPupilOmega from "./components/Fig03FlowingPupilOmega.vue";
import Fig04QueryRaycast from "./components/Fig04QueryRaycast.vue";
import Fig05ScienceSubtraction from "./components/Fig05ScienceSubtraction.vue";
import Fig06MultimaeTubes from "./components/Fig06MultimaeTubes.vue";
import Fig07WsdWaterfall from "./components/Fig07WsdWaterfall.vue";

const theme = ref("light");
const loading = ref(true);
const loadError = ref("");
const manifest = ref(null);
const sections = ref({});
const bundleBase = "./bundle/";

function toggleTheme() {
  theme.value = theme.value === "light" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", theme.value);
}

onMounted(async () => {
  document.documentElement.setAttribute("data-theme", theme.value);
  try {
    const res = await fetch(`${bundleBase}companion_manifest.json`);
    if (!res.ok) {
      throw new Error(
        `Could not load ${bundleBase}companion_manifest.json (HTTP ${res.status}). Run 'ultimate-project psfr render-paper <bundle_dir> --companion-dir paper_companion/public/bundle' first.`
      );
    }
    const man = await res.json();
    manifest.value = man;
    const loaded = {};
    for (const [key, relFile] of Object.entries(man.sections)) {
      const secRes = await fetch(`${bundleBase}${relFile}`);
      if (!secRes.ok) throw new Error(`Failed loading ${relFile} (HTTP ${secRes.status})`);
      loaded[key] = await secRes.json();
    }
    sections.value = loaded;
  } catch (err) {
    loadError.value = err instanceof Error ? err.message : String(err);
  } finally {
    loading.value = false;
  }
});
</script>

<template>
  <div>
    <header class="topbar">
      <div class="topbar-inner">
        <div class="brand-group">
          <span class="brand-title">PSF-Reconstruction Transformer</span>
          <span class="sim-pill">Simulator: SPECULA (Subaru 7.92 m)</span>
          <span v-if="manifest && manifest.is_preview" class="preview-badge" data-testid="preview-badge">
            {{ manifest.preview_badge_text || "PREVIEW DATA" }}
          </span>
        </div>

        <nav class="nav-controls" aria-label="Figure navigation">
          <a class="jump-link" href="#fig01">Fig 1</a>
          <a class="jump-link" href="#fig02">Fig 2</a>
          <a class="jump-link" href="#fig03">Fig 3</a>
          <a class="jump-link" href="#fig04">Fig 4</a>
          <a class="jump-link" href="#fig05">Fig 5</a>
          <a class="jump-link" href="#fig06">Fig 6</a>
          <a class="jump-link" href="#fig07">Fig 7</a>
          <button class="theme-btn" type="button" @click="toggleTheme">
            {{ theme === "light" ? "Dark Observatory" : "Light Editorial" }}
          </button>
        </nav>
      </div>
    </header>

    <main class="article-shell">
      <div v-if="loading" class="panel-box">Loading PSF-Reconstruction Transformer companion bundle…</div>
      <div v-else-if="loadError" class="panel-box" style="border-color: var(--dm)">
        <strong>Companion bundle not yet populated:</strong> {{ loadError }}
      </div>

      <template v-else-if="manifest">
        <section class="hero">
          <div style="display: flex; flex-wrap: wrap; gap: 0.6rem; align-items: center; margin-bottom: 0.5rem">
            <span class="sim-pill">Closed-Loop Wide-Field Adaptive Optics</span>
            <span v-if="manifest.is_preview" class="preview-badge">
              {{ manifest.preview_badge_text || "PREVIEW DATA" }} — Seeded Preview Bundle
            </span>
          </div>
          <h1>
            Closed-Loop Wide-Field PSF Reconstruction from Multi-Frame Wavefront Telemetry
          </h1>
          <p class="hero-sub">
            Interactive digital-paper companion for the <strong>PSF-Reconstruction Transformer</strong>
            (<code>PSFReconstructionTransformer</code> &amp; <code>TubeMaskPretrainer</code>) bridging 100-frame
            (<code>0.2 s</code> at <code>500 Hz</code>) closed-loop <strong>SPECULA</strong> adaptive-optics windows
            into
            <code>{{ manifest.stacking_summary ? manifest.stacking_summary.total_integration_s.toFixed(1) : "10.0" }} s</code>
            (<code>{{ manifest.stacking_summary ? manifest.stacking_summary.total_frames.toLocaleString() : "5,000" }}</code>-frame)
            science stacks on the Subaru <code>D = {{ manifest.optical_geometry.diameter_m.toFixed(2) }} m</code> aperture.
          </p>

          <div class="spec-strip">
            <div class="spec-card">
              <div class="spec-label">Primary &amp; SHWFS</div>
              <div class="spec-val">
                D = {{ manifest.optical_geometry.diameter_m.toFixed(2) }} m · 32×32 @ 700 nm
              </div>
            </div>
            <div class="spec-card">
              <div class="spec-label">Two-Timescale Stack</div>
              <div class="spec-val">
                0.2 s (500 Hz, 1-step lag) →
                {{
                  manifest.stacking_summary
                    ? `${manifest.stacking_summary.total_integration_s.toFixed(1)} s (${manifest.stacking_summary.num_windows}×)`
                    : "10.0 s (50×)"
                }}
              </div>
            </div>
            <div class="spec-card">
              <div class="spec-label">J / K Sampling <span class="math-keep">(0.5 λ/D)</span></div>
              <div class="spec-val">
                {{ manifest.optical_geometry.pixel_scale_j_mas.toFixed(2) }} /
                {{ manifest.optical_geometry.pixel_scale_k_mas.toFixed(2) }} mas/px
              </div>
            </div>
            <div class="spec-card">
              <div class="spec-label">Science FoV &amp; Nyquist</div>
              <div class="spec-val">
                21″ × 21″ · r<sub>Nyq</sub> = {{ (manifest.optical_geometry.ao_nyquist_radius_lam_d ?? 16).toFixed(0) }} λ/D
              </div>
            </div>
          </div>
        </section>

        <Fig01ExposureCinema
          v-if="sections.fig01"
          :data="sections.fig01"
          :media="manifest.figure_media.fig01_exposure_cinema"
          :base-url="bundleBase"
        />
        <Fig02WhiskerWeather
          v-if="sections.fig02"
          :data="sections.fig02"
          :media="manifest.figure_media.fig02_whisker_weather"
          :base-url="bundleBase"
        />
        <Fig03FlowingPupilOmega
          v-if="sections.fig03"
          :data="sections.fig03"
          :media="manifest.figure_media.fig03_flowing_pupil_pca_omega"
          :base-url="bundleBase"
        />
        <Fig04QueryRaycast
          v-if="sections.fig04"
          :data="sections.fig04"
          :media="manifest.figure_media.fig04_query_raycast_chromatic"
          :optical-geometry="manifest.optical_geometry"
          :base-url="bundleBase"
        />
        <Fig05ScienceSubtraction
          v-if="sections.fig05"
          :data="sections.fig05"
          :media="manifest.figure_media.fig05_science_subtraction"
          :base-url="bundleBase"
        />
        <Fig06MultimaeTubes
          v-if="sections.fig06"
          :data="sections.fig06"
          :media="manifest.figure_media.fig06_multimae_wind_tubes"
          :is-preview="Boolean(manifest.is_preview)"
          :base-url="bundleBase"
        />
        <Fig07WsdWaterfall
          v-if="sections.fig07"
          :data="sections.fig07"
          :media="manifest.figure_media.fig07_wsd_frequency_waterfall"
          :base-url="bundleBase"
        />
      </template>
    </main>
  </div>
</template>
