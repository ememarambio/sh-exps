<script setup lang="ts">
import { computed, ref } from 'vue'
import manifest from '../data/interactive_manifest.json'
import M from './M.vue'

const fields = manifest.fov_fields
const rbins = manifest.radial_bins_px

const selectedIdx = ref(4) // Start on dramatic Outer Corner vs On-Axis comparison
const band = ref<'J' | 'K'>('J')

const selectedField = computed(() => fields[selectedIdx.value] ?? fields[0])
const evalZoneLabel = computed(() => {
  const r = selectedField.value.r_arcsec
  if (r <= 1e-6) return 'on_axis'
  if (r <= 7.5) return 'inner_field (≤ 7.5″)'
  return 'outer_field (> 7.5″)'
})
const onAxisBand = computed(() => fields[0].bands[band.value])
const currentBand = computed(() => selectedField.value.bands[band.value])

// Map arcsec [-10.5, 10.5] to SVG [22, 178] inside a 200x200 FoV box (7.5" -> r = 55.7)
function fovCoord(arcsec: number) {
  return 100 + (arcsec / 10.5) * 78
}

// Radial profile SVG helper (32 px = 16 lambda/D SHWFS Nyquist boundary)
const profW = 250
const profH = 104
const nyquistX = 10 + (32 / (rbins.length - 1)) * (profW - 20)
function radialPath(vals: number[]) {
  return vals
    .map((v, i) => {
      const x = 10 + (i / (rbins.length - 1)) * (profW - 20)
      const clamped = Math.max(-6.2, Math.min(-1.0, v))
      const y = profH - 8 - ((clamped - (-6.2)) / 5.2) * (profH - 16)
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`
    })
    .join(' ')
}

const onAxisPath = computed(() => radialPath(onAxisBand.value.radial_log10))
const currentPath = computed(() => radialPath(currentBand.value.radial_log10))
</script>

<template>
  <div
    class="rounded-xl border border-[#c1c9ce] bg-[#eff1f2] p-3.5 shadow-sm"
    @click.stop
    @pointerdown.stop
  >
    <!-- Top selector bar -->
    <div class="mb-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#c1c9ce] bg-white px-3 py-1.5">
      <div class="flex flex-wrap items-center gap-1.5">
        <span class="mr-1 text-xs font-bold text-[#193d51]">Field location:</span>
        <button
          v-for="f in fields"
          :key="f.index"
          class="rounded-md px-2 py-0.5 text-[11px] font-bold transition"
          :class="selectedIdx === f.index
            ? 'bg-[#193d51] text-white shadow-sm'
            : 'bg-[#eff1f2] text-[#19272e] hover:bg-[#cdeaf5]'"
          @click="selectedIdx = f.index"
        >
          {{ f.label }}
        </button>
      </div>

      <div class="flex items-center gap-1.5">
        <button
          class="rounded-md px-2.5 py-0.5 text-xs font-bold transition"
          :class="band === 'J' ? 'bg-[#48b0da] text-[#19272e]' : 'bg-[#eff1f2] text-[#697276]'"
          @click="band = 'J'"
        >
          J (1250 nm)
        </button>
        <button
          class="rounded-md px-2.5 py-0.5 text-xs font-bold transition"
          :class="band === 'K' ? 'bg-[#f4d84f] text-[#19272e]' : 'bg-[#eff1f2] text-[#697276]'"
          @click="band = 'K'"
        >
          K (2200 nm)
        </button>
      </div>
    </div>

    <!-- 3-column live FoV + PSF + Radial comparison -->
    <div class="grid grid-cols-3 gap-3">
      <!-- 1. Clickable 21" FoV map -->
      <div class="flex flex-col items-center rounded-lg border border-[#c1c9ce] bg-white p-2">
        <div class="text-xs font-bold text-[#193d51]">
          Click on 21″ × 21″ FoV Map
        </div>
        <svg viewBox="0 0 200 200" class="mt-1 h-[164px] w-[164px]">
          <rect x="22" y="22" width="156" height="156" fill="#fcf7f5" stroke="#cf7970" stroke-width="1.5" />
          <circle cx="100" cy="100" r="55.7" fill="#cdeaf5" fill-opacity="0.65" stroke="#48b0da" stroke-width="1.2" />
          <circle cx="100" cy="100" r="14" fill="#fdf5cd" stroke="#8a6d1b" stroke-width="1.2" />
          <line x1="100" y1="18" x2="100" y2="182" stroke="#c1c9ce" stroke-dasharray="3 3" />
          <line x1="18" y1="100" x2="182" y2="100" stroke="#c1c9ce" stroke-dasharray="3 3" />

          <g
            v-for="f in fields"
            :key="`pt-${f.index}`"
            class="cursor-pointer"
            @click="selectedIdx = f.index"
          >
            <circle
              :cx="fovCoord(f.x_arcsec)"
              :cy="200 - fovCoord(f.y_arcsec)"
              :r="selectedIdx === f.index ? 7.5 : 5"
              :fill="selectedIdx === f.index ? '#cf7970' : '#193d51'"
              stroke="#ffffff"
              stroke-width="1.8"
            />
          </g>
        </svg>
        <div class="text-[11px] text-[#697276]">
          Zone: <strong class="font-mono text-[#19272e]">{{ evalZoneLabel }}</strong> (<M :t="`r = ${selectedField.r_arcsec}^{\\prime\\prime}`" />)
        </div>
      </div>

      <!-- 2. Live SPECULA 128x128 PSF Stamp -->
      <div class="flex flex-col items-center rounded-lg border border-[#c1c9ce] bg-white p-2">
        <div class="text-xs font-bold text-[#193d51]">
          SPECULA {{ band }}-Band Integrated PSF
        </div>
        <img
          :src="currentBand.url"
          class="mt-1 h-[164px] w-[164px] rounded border border-[#19272e] object-contain"
          alt="Selected FoV SPECULA PSF"
        />
        <div class="mt-1 flex gap-3 text-[11px]">
          <span>Crop flux: <strong class="font-mono">{{ currentBand.crop_flux.toFixed(3) }}</strong></span>
          <span>Core (<M t="r \le 6" /> px): <strong class="font-mono">{{ (100 * currentBand.core_flux_r6).toFixed(1) }}%</strong></span>
        </div>
      </div>

      <!-- 3. Live Radial Profile vs On-Axis Reference -->
      <div class="flex flex-col justify-between rounded-lg border border-[#c1c9ce] bg-white p-2.5">
        <div class="text-center text-xs font-bold text-[#193d51]">
          Radial Profile vs. On-Axis Reference
        </div>
        <div>
          <div class="mb-1 flex flex-wrap items-center justify-between gap-1 px-1 text-[10.5px] font-bold">
            <span class="text-[#193d51]">--- On-axis (0″, 0″)</span>
            <span class="text-[#8f4841]">― {{ selectedField.label }}</span>
          </div>
          <svg :viewBox="`0 0 ${profW} ${profH}`" class="w-full rounded border border-[#eff1f2] bg-[#eff1f2]/55">
            <line :x1="nyquistX" y1="6" :x2="nyquistX" :y2="profH - 6" stroke="#2f5d55" stroke-dasharray="3 2" stroke-width="1.1" />
            <text :x="nyquistX + 3" y="14" fill="#2f5d55" style="font-size: 7.8px; font-weight: 700;">16 λ/D (Nyq)</text>
            <path :d="onAxisPath" fill="none" stroke="#193d51" stroke-width="1.7" stroke-dasharray="4 3" />
            <path :d="currentPath" fill="none" stroke="#cf7970" stroke-width="2.4" />
          </svg>
          <div class="mt-0.5 text-center text-[10px] text-[#697276]">
            Radius (0 → 55 px; <M t="32\text{ px} = 16\,\lambda/D" /> SHWFS Nyquist, <M t="\log_{10}" /> intensity)
          </div>
        </div>
        <div class="rounded bg-[#eff1f2] px-2.5 py-1.5 text-[11px] leading-snug text-[#19272e]">
          <strong>Why regional reporting matters:</strong> Compare <code>On-axis</code> vs. <code>Outer corner</code> in J vs. K — anisoplanatic core drop and halo broadening are immediately visible.
        </div>
      </div>
    </div>
  </div>
</template>
