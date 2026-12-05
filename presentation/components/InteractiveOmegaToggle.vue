<script setup lang="ts">
import { computed, ref } from 'vue'
import M from './M.vue'

const mode = ref<'interleaved' | 'omega'>('omega')
const selectedStage = ref<number>(6)

const omegaSet = new Set([2, 6, 10])

const stages = computed(() =>
  Array.from({ length: 12 }, (_, i) => {
    const num = i + 1
    const isRegisterOnly = mode.value === 'omega' && omegaSet.has(num)
    return {
      num,
      isRegisterOnly,
      kind: isRegisterOnly ? 'Register-Only (Ω)' : 'Full Global',
    }
  }),
)

const activeStageInfo = computed(() => {
  const s = stages.value[selectedStage.value - 1]
  return s
})
</script>

<template>
  <div
    class="rounded-xl border border-[#c1c9ce] bg-[#eff1f2] p-3.5 shadow-sm"
    @click.stop
    @pointerdown.stop
  >
    <!-- Mode switcher + live summary -->
    <div class="mb-3 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#c1c9ce] bg-white px-3.5 py-2">
      <div class="flex items-center gap-2">
        <span class="text-xs font-bold text-[#193d51]">Encoder schedule:</span>
        <button
          class="rounded-md px-3 py-1 text-xs font-bold transition-all duration-250"
          :class="mode === 'interleaved'
            ? 'bg-[#2f5d55] text-white shadow-sm'
            : 'bg-[#eff1f2] text-[#19272e] hover:bg-[#e3f2ef]'"
          @click="mode = 'interleaved'"
        >
          Interleaved (12 Global)
        </button>
        <button
          class="rounded-md px-3 py-1 text-xs font-bold transition-all duration-250"
          :class="mode === 'omega'
            ? 'bg-[#5b4685] text-white shadow-sm'
            : 'bg-[#eff1f2] text-[#19272e] hover:bg-[#eae4f5]'"
          @click="mode = 'omega'; selectedStage = 6"
        >
          Ω Schedule (Stages 2, 6, 10 Register-Only)
        </button>
      </div>
      <div class="text-xs text-[#697276]">
        Click any cross-frame stage <code>1–12</code> below to inspect token routing
      </div>
    </div>

    <!-- Interactive 12-stage cross-frame bar -->
    <div class="mb-3 grid grid-cols-12 gap-1.5">
      <button
        v-for="st in stages"
        :key="st.num"
        class="flex flex-col items-center justify-center rounded-lg border py-2 transition-all duration-300"
        :class="[
          st.isRegisterOnly
            ? 'bg-[#9e8ac7] text-white border-[#5b4685]'
            : 'bg-[#a8d5cc] text-[#19272e] border-[#2f5d55]',
          selectedStage === st.num ? 'ring-2 ring-[#19272e] -translate-y-0.5 shadow' : 'opacity-90 hover:opacity-100',
        ]"
        @click="selectedStage = st.num"
      >
        <span class="text-xs font-extrabold">{{ st.num }}</span>
        <span class="text-[9px] font-semibold uppercase tracking-tight">
          {{ st.isRegisterOnly ? 'Ω Reg' : 'Global' }}
        </span>
      </button>
    </div>

    <!-- Animated routing diagram for selected pair -->
    <div class="grid grid-cols-12 gap-3 rounded-lg border border-[#c1c9ce] bg-white p-3 items-center">
      <!-- Frame-local half-step -->
      <div class="col-span-4 rounded-lg border border-[#48b0da] bg-[#cdeaf5]/45 p-2.5">
        <div class="text-xs font-bold text-[#193d51]">
          Pair {{ selectedStage }}a · Frame-Local Block
        </div>
        <p class="mt-1 text-[11.5px] text-[#19272e]">
          Within each frame <M t="t" /> independently, spots, 12 DM tokens, and 4 registers mix spatially via 2D RoPE.
        </p>
        <div class="mt-2 flex gap-1">
          <span v-for="n in 4" :key="`s-${n}`" class="h-3.5 w-3.5 rounded-sm bg-[#48b0da] border border-[#19272e]" />
          <span v-for="n in 2" :key="`d-${n}`" class="h-3.5 w-3.5 rounded-sm bg-[#cf7970] border border-[#19272e]" />
          <span v-for="n in 2" :key="`r-${n}`" class="h-3.5 w-3.5 rounded-sm bg-[#777d82] border border-[#19272e]" />
        </div>
      </div>

      <!-- Animated Routing Arrows -->
      <div class="col-span-3 flex flex-col items-center justify-center gap-2 text-center">
        <div
          class="w-full rounded px-2 py-1 text-[11px] font-bold transition-all duration-300"
          :class="activeStageInfo.isRegisterOnly
            ? 'bg-[#eae4f5] text-[#5b4685] border border-[#9e8ac7]'
            : 'bg-[#e3f2ef] text-[#2f5d55] border border-[#a8d5cc]'"
        >
          {{ activeStageInfo.isRegisterOnly ? '4 registers / frame enter →' : 'All tokens enter →' }}
        </div>
        <div
          v-if="activeStageInfo.isRegisterOnly"
          class="w-full rounded border border-dashed border-[#697276] bg-[#eff1f2] px-2 py-1 text-[10.5px] font-semibold text-[#19272e]"
        >
          ⤴ Spots, DM &amp; Aux bypass cleanly
        </div>
      </div>

      <!-- Cross-frame half-step -->
      <div
        class="col-span-5 rounded-lg border p-2.5 transition-all duration-300"
        :class="activeStageInfo.isRegisterOnly
          ? 'border-[#5b4685] bg-[#eae4f5]/65'
          : 'border-[#2f5d55] bg-[#e3f2ef]/65'"
      >
        <div class="flex items-center justify-between">
          <span class="text-xs font-bold text-[#193d51]">
            Pair {{ selectedStage }}b · {{ activeStageInfo.kind }}
          </span>
          <span
            class="rounded-full px-2 py-0.5 text-[10px] font-bold text-white"
            :class="activeStageInfo.isRegisterOnly ? 'bg-[#5b4685]' : 'bg-[#2f5d55]'"
          >
            1D Time RoPE
          </span>
        </div>
        <p v-if="activeStageInfo.isRegisterOnly" class="mt-1 text-[11.5px] text-[#19272e]">
          <strong>Bottleneck exchange:</strong> Only the 4 learned summary registers from each of the 100 frames exchange temporal state globally. Bypassed spots &amp; DM tokens read the updated registers in Pair {{ Math.min(selectedStage + 1, 12) }}a!
        </p>
        <p v-else class="mt-1 text-[11.5px] text-[#19272e]">
          <strong>Full exposure coupling:</strong> Every illuminated spot, applied DM token, register, and auxiliary reading attends directly across all 100 frames.
        </p>
      </div>
    </div>
  </div>
</template>
