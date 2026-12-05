<script setup lang="ts">
import { computed, ref } from 'vue'
import M from './M.vue'

const windMps = ref(25)
const visiblePct = ref(25)
const pitchM = 7.92223 / 32.0 // 0.24757 m
const cadenceS = 0.002
const totalFrames = 24 // 24 frames displayed (48 ms strip) so K = 10 -> 3 visibly resizes across strip

const tubeFrames = computed(() => {
  const raw = Math.floor((2 * pitchM) / (cadenceS * windMps.value) + 0.5)
  return Math.max(1, Math.min(100, raw))
})

const crossingMs = computed(() => {
  return `${((pitchM / windMps.value) * 1000).toFixed(1)} ms`
})

// Exact deterministic tube visibility per (row, tubeIdx) using full computed tubeFrames K
function isSpotVisible(row: number, frame: number) {
  const k = tubeFrames.value
  const tubeIdx = Math.floor(frame / k)
  const hash = ((row + 1) * 37 + (tubeIdx + 1) * 23) % 100
  return hash < visiblePct.value
}

function isTubeBoundary(frame: number) {
  return frame > 0 && frame % tubeFrames.value === 0
}

function isDmVisible(frame: number) {
  const hash = ((frame + 3) * 29) % 100
  return hash < visiblePct.value
}
</script>

<template>
  <div
    class="rounded-xl border border-[#c1c9ce] bg-[#eff1f2] p-3.5 shadow-sm"
    @click.stop
    @pointerdown.stop
  >
    <!-- Sliders -->
    <div class="mb-3 grid grid-cols-2 gap-3 rounded-lg border border-[#c1c9ce] bg-white p-2.5">
      <div>
        <div class="flex justify-between text-xs font-bold text-[#193d51]">
          <span>Fastest layer wind speed <M t="v_{\max}" /> (25–80 m/s)</span>
          <span class="font-mono text-[#193d51]">{{ windMps }} m/s</span>
        </div>
        <input
          v-model.number="windMps"
          type="range"
          min="25"
          max="80"
          step="1"
          class="mt-1 h-1.5 w-full cursor-pointer accent-[#48b0da]"
        />
        <div class="text-[10.5px] text-[#697276]">
          1-subaperture crossing time: <strong>{{ crossingMs }}</strong> (<M t="d = 0.248\text{ m},\; \Delta t = 2\text{ ms}" />)
        </div>
      </div>

      <div>
        <div class="flex justify-between text-xs font-bold text-[#193d51]">
          <span>Visible measurement budget</span>
          <span class="font-mono text-[#8f4841]">{{ visiblePct }}% visible</span>
        </div>
        <input
          v-model.number="visiblePct"
          type="range"
          min="15"
          max="55"
          step="5"
          class="mt-1 h-1.5 w-full cursor-pointer accent-[#cf7970]"
        />
        <div class="text-[10.5px] text-[#697276]">
          Tube window: <strong class="text-[#19272e]"><M t="K = \lfloor 2d / (v_{\max}\Delta t) + 0.5 \rfloor" /> = {{ tubeFrames }} frames ({{ tubeFrames * 2 }} ms)</strong>
        </div>
      </div>
    </div>

    <!-- Live Space-Time Tube Grid -->
    <div class="rounded-lg border border-[#c1c9ce] bg-white p-3">
      <div class="mb-1.5 flex items-center justify-between text-xs">
        <span class="font-bold text-[#193d51]">
          Live 24-Frame (48 ms) Space-Time Strip — dashed ticks mark tube boundaries every <M :t="`K = ${tubeFrames}`" /> frames
        </span>
        <div class="flex items-center gap-3 text-[11px]">
          <span class="flex items-center gap-1"><span class="inline-block h-3 w-3 rounded-sm border border-[#19272e] bg-[#48b0da]" /> Visible spot</span>
          <span class="flex items-center gap-1"><span class="inline-block h-3 w-3 rounded-sm border border-[#8f4841] bg-[#cf7970]" /> Visible DM</span>
          <span class="flex items-center gap-1"><span class="inline-block h-3 w-3 rounded-sm border border-[#b5c4cb] bg-[#edf1f3]" /> Masked tube</span>
        </div>
      </div>

      <div class="space-y-1">
        <div v-for="row in 5" :key="`sub-${row}`" class="flex items-center gap-1">
          <span class="w-16 text-right font-mono text-[10.5px] text-[#697276]">Subap {{ row }}</span>
          <div class="flex-1 gap-0.5" style="display: grid; grid-template-columns: repeat(24, minmax(0, 1fr));">
            <div
              v-for="f in totalFrames"
              :key="`cell-${row}-${f}`"
              class="h-5 rounded-xs border transition-colors duration-200"
              :class="[
                isSpotVisible(row - 1, f - 1)
                  ? 'bg-[#48b0da] border-[#193d51]'
                  : 'bg-[#edf1f3] border-[#c1c9ce]',
                isTubeBoundary(f - 1) ? 'border-l-2 !border-l-[#193d51]' : '',
              ]"
            />
          </div>
        </div>

        <!-- DM row -->
        <div class="flex items-center gap-1 border-t border-[#eff1f2] pt-1">
          <span class="w-16 text-right font-mono text-[10.5px] font-bold text-[#8f4841]">DM (702)</span>
          <div class="flex-1 gap-0.5" style="display: grid; grid-template-columns: repeat(24, minmax(0, 1fr));">
            <div
              v-for="f in totalFrames"
              :key="`dm-${f}`"
              class="h-5 rounded-xs border transition-colors duration-200"
              :class="isDmVisible(f - 1)
                ? 'bg-[#cf7970] border-[#8f4841]'
                : 'bg-[#edf1f3] border-[#c1c9ce]'"
            />
          </div>
        </div>
      </div>

      <div class="mt-2 text-[11px] text-[#697276]">
        <strong>Drag <M t="v_{\max}" /> from 25 → 80 m/s:</strong> tube length contracts from <strong><M t="K = 10" /> frames (20 ms)</strong> at 25 m/s down to <strong><M t="K = 3" /> frames (6 ms)</strong> under an 80 m/s jet-stream layer (for <M t="v_{\max} = 0" />, <M t="K" /> clamps to the full 100-frame exposure).
      </div>
    </div>
  </div>
</template>
