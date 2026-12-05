<script setup lang="ts">
import { computed, ref } from 'vue'
import { useNav } from '@slidev/client'
import { renderInlineMath } from '../utils/math'

export type BlockId =
  | 'B1' | 'B2' | 'B3'
  | 'B4' | 'B5' | 'B6' | 'B7' | 'B8'
  | 'B9' | 'B10' | 'B11' | 'B12' | 'B13'

interface BlockSpec {
  id: BlockId
  stage: 1 | 2 | 3
  inspector: string
  // Exact analytical coordinates in viewBox="0 0 1000 472.22" matching fig16_detailed_block_diagram.png
  sx: number
  sy: number
  sw: number
  sh: number
  activeBg: string
  activeBorder: string
}

const props = withDefaults(defineProps<{
  mode?: 'full' | 'strip'
  highlight?: BlockId[]
  caption?: string
}>(), {
  mode: 'full',
  highlight: () => [],
  caption: '',
})

const { isPrintMode } = useNav()
const mapOpen = ref(false)
const selectedId = ref<BlockId | null>(null)
const fig16Url = new URL('../figures/fig16_detailed_block_diagram.png', import.meta.url).href

const blocks: BlockSpec[] = [
  {
    id: 'B1',
    stage: 1,
    inspector: '<strong>B1 (Spot Gather &amp; $\\operatorname{asinh}$):</strong> Slices only $A = 788$ illuminated $7\\times 7$ patches from $[100, 224, 224]$, applies $\\operatorname{asinh}(I)$, and projects $49 \\to 144$ (dark tiles = 0 FLOPs).',
    sx: 29, sy: 86, sw: 235, sh: 56,
    activeBg: '#cdeaf5', activeBorder: '#193d51',
  },
  {
    id: 'B2',
    stage: 1,
    inspector: '<strong>B2 (2D Fourier Tag):</strong> Adds unit-gain dyadic harmonics $+\\, W_{\\text{pos}}\\Phi(x_i, y_i)$ ($18 \\to 144$, $g_0 = 1$) so gathered spots retain exact 2D pupil coordinates.',
    sx: 93, sy: 159, sw: 171, sh: 51,
    activeBg: '#48b0da', activeBorder: '#19272e',
  },
  {
    id: 'B3',
    stage: 1,
    inspector: '<strong>B3 (DM, Registers &amp; Pack $X$):</strong> Projects 702 applied DM modes $\\to 12\\times 144$ (+ slot IDs), appends 4 registers/frame (+ optional async aux), packing $X \\in \\mathbb{R}^{100\\times 804\\times 144}$.',
    sx: 28, sy: 224, sw: 236, sh: 206,
    activeBg: '#f0cfc9', activeBorder: '#8f4841',
  },
  {
    id: 'B4',
    stage: 2,
    inspector: '<strong>B4 (Frame-Local Self-Attention):</strong> Applies $\\mathrm{Pre\\text{-}RMSNorm}(144) \\to Q,K,V \\to \\mathrm{QK\\text{-}RMSNorm}(24) \\to$ 2D Pupil RoPE $\\to$ 6-head SDPA + $\\mathrm{LayerScale}(10^{-4})$.',
    sx: 320, sy: 127, sw: 290, sh: 49,
    activeBg: '#cdeaf5', activeBorder: '#193d51',
  },
  {
    id: 'B5',
    stage: 2,
    inspector: '<strong>B5 (Frame-Local FFN):</strong> Applies $\\mathrm{Pre\\text{-}RMSNorm}(144) \\to 4\\times\\,\\mathrm{GELU\\;MLP}\\;(144\\to 576\\to 144) \\to \\mathrm{LayerScale}(10^{-4})$ on the residual stream.',
    sx: 320, sy: 179, sw: 290, sh: 41,
    activeBg: '#cdeaf5', activeBorder: '#193d51',
  },
  {
    id: 'B6',
    stage: 2,
    inspector: '<strong>B6 (Global / $\\Omega$ Router):</strong> Full global stages mix all $80{,}400$ (+ aux) tokens; in $\\Omega$ stages $(2, 6, 10)$, only the $400$ registers attend while spots, DM, and aux bypass.',
    sx: 320, sy: 253, sw: 290, sh: 34,
    activeBg: '#eae4f5', activeBorder: '#5b4685',
  },
  {
    id: 'B7',
    stage: 2,
    inspector: '<strong>B7 (Cross-Frame Self-Attention &amp; MLP):</strong> Rotates per-head normalized $Q, K$ by frame time $(t, 0)$ so attention depends strictly on lag $\\Delta t = t_q - t_k$, followed by $\\mathrm{Pre\\text{-}RMSNorm} + 4\\times$ MLP.',
    sx: 320, sy: 289, sw: 290, sh: 69,
    activeBg: '#e3f2ef', activeBorder: '#2f5d55',
  },
  {
    id: 'B8',
    stage: 2,
    inspector: '<strong>B8 (Symmetric Exit $\\mathrm{RMSNorm} \\to M$):</strong> Drops the 4 scratchpad registers/frame and applies $\\mathrm{RMSNorm}(144)$ symmetrically to spots, DM commands, and aux context.',
    sx: 300, sy: 379, sw: 330, sh: 50,
    activeBg: '#e3f2ef', activeBorder: '#193d51',
  },
  {
    id: 'B9',
    stage: 3,
    inspector: '<strong>B9 (Phase Pupil-Tile Queries):</strong> Projects all 64 native pupil samples per $8\\times 8$ tile ($1{,}024$ tiles) to $d=144$ and adds unit-gain $\\Phi(x, y)$.',
    sx: 676, sy: 106, sw: 208, sh: 41,
    activeBg: '#fdf5cd', activeBorder: '#8a6d1b',
  },
  {
    id: 'B10',
    stage: 3,
    inspector: '<strong>B10 (Frame-Locked Phase Decoder, $L=3$):</strong> Cross-attends strictly to frame $t$ spots ($788$ keys, batched by <code>--frame-chunk</code>) with $\\mathrm{Pre/QK\\text{-}RMSNorm}$, 2D RoPE, $4\\times$ MLP, optional asymmetric <code>decoder_dim</code>, and $\\mathrm{Linear}\\to 64$.',
    sx: 676, sy: 150, sw: 288, sh: 94,
    activeBg: '#cdeaf5', activeBorder: '#193d51',
  },
  {
    id: 'B11',
    stage: 3,
    inspector: '<strong>B11 (Science Field Query MLP):</strong> Maps normalized sky angle $(x/10.5^{\\prime\\prime},\\, y/10.5^{\\prime\\prime})$ and $\\ln(\\lambda/1250\\text{ nm})$ into query vector $Q_{\\text{field}} \\in \\mathbb{R}^{144}$.',
    sx: 676, sy: 277, sw: 204, sh: 40,
    activeBg: '#f4d84f', activeBorder: '#8a6d1b',
  },
  {
    id: 'B12',
    stage: 3,
    inspector: '<strong>B12 (Order-Invariant PSF Cross-Block, $L=1$):</strong> Computes $V_{\\text{in}} = \\mathrm{RMSNorm}(M)$, adds $+\\Phi(x,y)$/slot IDs to $K_{\\text{in}}$ only (supports asymmetric <code>decoder_dim</code> &amp; clean <code>--no-psf-commands</code> key omission), and runs $4\\times$ MLP.',
    sx: 676, sy: 320, sw: 288, sh: 57,
    activeBg: '#fdf5cd', activeBorder: '#8a6d1b',
  },
  {
    id: 'B13',
    stage: 3,
    inspector: '<strong>B13 (Factored PSF Readout):</strong> Applies final $\\mathrm{RMSNorm}(144)$ before $\\mathrm{log1p}$-safe $\\mathrm{FP32}$ spatial softmax ($128^2$ pixels) times sigmoid crop flux $\\hat{F} \\in (0, 1)$.',
    sx: 676, sy: 380, sw: 288, sh: 46,
    activeBg: '#fdf5cd', activeBorder: '#193d51',
  },
]

const stageGroups = [
  { stage: 1, ids: ['B1', 'B2', 'B3'] as BlockId[] },
  { stage: 2, ids: ['B4', 'B5', 'B6', 'B7', 'B8'] as BlockId[] },
]

const blockById = Object.fromEntries(blocks.map(b => [b.id, b])) as Record<BlockId, BlockSpec>
const uid = Math.random().toString(36).slice(2, 8)
const maskId = `bd-mask-${uid}`

const highlightSet = computed(() => new Set<BlockId>(props.highlight))
const hasHighlight = computed(() => props.highlight.length > 0)

function isBlockActive(id: BlockId) {
  if (!hasHighlight.value) return true
  return highlightSet.value.has(id)
}

function pillStyle(id: BlockId) {
  const b = blockById[id]
  if (isBlockActive(id)) {
    return {
      backgroundColor: b.activeBg,
      borderColor: b.activeBorder,
      color: '#19272e',
      fontWeight: '800',
    }
  }
  return {
    backgroundColor: '#eef1f3',
    borderColor: '#d0d7dc',
    color: '#7a8489',
    fontWeight: '600',
  }
}

const inspectorBlock = computed(() => {
  if (selectedId.value) return blockById[selectedId.value] ?? null
  if (props.highlight.length > 0) return blockById[props.highlight[0]] ?? null
  return blocks[0]
})
</script>

<template>
  <!-- MODE 1: Pixel-Crisp Wired Mini-Schematic Strip in Top-Left Header + 1-Click Full Map Pop-Out -->
  <div v-if="mode === 'strip'">
    <div
      class="absolute top-[0.30rem] left-[2.55rem] z-20 flex items-center gap-1"
      @click.stop
      @pointerdown.stop
    >
      <div
        class="flex cursor-pointer items-center gap-1 rounded-md border border-[#c1c9ce] bg-[#f8fafb] px-1.5 py-0.5 shadow-2xs transition hover:border-[#193d51]"
        title="Click to pop open full detailed block diagram"
        @click="mapOpen = !mapOpen"
      >
        <template v-for="grp in stageGroups" :key="grp.stage">
          <div class="flex items-center gap-0.5">
            <span
              v-for="id in grp.ids"
              :key="id"
              class="rounded border px-1 py-[1.5px] font-mono leading-none transition"
              style="font-size: 8.5px;"
              :style="pillStyle(id)"
            >
              {{ id }}
            </span>
          </div>
          <span class="text-[9px] font-bold text-[#95a3aa]">→</span>
        </template>

        <!-- Forked Stage 3: Top (Phase B9-B10) & Bottom (PSF B11-B13) -->
        <div class="flex items-center gap-0.5">
          <span
            v-for="id in (['B9', 'B10', 'B11', 'B12', 'B13'] as BlockId[])"
            :key="id"
            class="rounded border px-1 py-[1.5px] font-mono leading-none transition"
            style="font-size: 8.5px;"
            :style="pillStyle(id)"
          >
            {{ id }}
          </span>
        </div>
      </div>

      <button
        v-if="!isPrintMode"
        class="rounded-md border px-2 py-0.5 font-bold leading-tight transition"
        style="font-size: 9.5px;"
        :class="mapOpen
          ? 'border-[#19272e] bg-[#193d51] text-white shadow-xs'
          : 'border-[#c1c9ce] bg-white text-[#193d51] hover:bg-[#cdeaf5]'"
        @click="mapOpen = !mapOpen"
      >
        {{ mapOpen ? '✕ Close' : '🔍 Map' }}
      </button>
    </div>

    <!-- 1-Click Full-Diagram Pop-Out Modal over Opaque Slide Backdrop -->
    <Transition
      enter-active-class="transition duration-200 ease-out"
      enter-from-class="opacity-0 scale-98"
      leave-active-class="transition duration-150 ease-in"
      leave-to-class="opacity-0 scale-98"
    >
      <div
        v-if="mapOpen"
        class="absolute inset-x-5 top-[4.75rem] bottom-3 z-30 flex flex-col justify-between rounded-xl border-2 border-[#193d51] bg-[#f6f8fa] p-3 shadow-xl"
        @click.stop
        @pointerdown.stop
      >
        <div class="flex items-center justify-between px-1">
          <div class="flex items-center gap-2">
            <span class="rounded-full bg-[#193d51] px-2.5 py-0.5 text-[10.5px] font-bold text-white">
              YOU ARE HERE: {{ highlight.join(' + ') || 'B1–B13 (Full Model)' }}
            </span>
            <span class="text-xs font-semibold text-[#697276]">
              Click any block on the schematic below to inspect its exact formula
            </span>
          </div>
          <button
            class="rounded-md border border-[#c1c9ce] bg-white px-2.5 py-0.5 text-xs font-bold text-[#19272e] hover:bg-[#eff1f2]"
            @click="mapOpen = false"
          >
            ✕ Back to slide
          </button>
        </div>

        <ModelBlockDiagram mode="full" :highlight="highlight" />
      </div>
    </Transition>
  </div>

  <!-- MODE 2: High-Resolution 300-DPI Block Diagram + Precision SVG Spotlight Mask & Clickable Sub-Blocks -->
  <div v-else class="flex flex-col items-center" @click.stop @pointerdown.stop>
    <div class="relative inline-block overflow-hidden rounded-xl border border-[#c1c9ce] bg-white shadow-xs">
      <img
        :src="fig16Url"
        alt="Detailed block diagram of PSF-Reconstruction Transformer"
        class="block max-h-[344px] w-auto object-contain select-none"
      />

      <!-- Exact-aligned SVG spotlight veil + interactive block hitboxes -->
      <svg
        viewBox="0 0 1000 472.22"
        class="absolute inset-0 h-full w-full"
      >
        <defs v-if="hasHighlight">
          <mask :id="maskId">
            <!-- White = dim with translucent veil; Black = keep 100% crisp & vivid! -->
            <rect x="0" y="0" width="1000" height="472.22" fill="white" />
            <!-- Keep top title banner crisp -->
            <rect x="0" y="0" width="1000" height="56" fill="black" />
            <rect
              v-for="b in blocks.filter(bl => isBlockActive(bl.id))"
              :key="`cut-${b.id}`"
              :x="b.sx - 4"
              :y="b.sy - 4"
              :width="b.sw + 8"
              :height="b.sh + 8"
              rx="8"
              fill="black"
            />
          </mask>
        </defs>

        <!-- Soft dimming veil over non-active blocks -->
        <rect
          v-if="hasHighlight"
          x="0"
          y="0"
          width="1000"
          height="472.22"
          fill="rgba(255, 255, 255, 0.72)"
          :mask="`url(#${maskId})`"
        />

        <!-- Active & clickable sub-block frames -->
        <rect
          v-for="b in blocks"
          :key="`hit-${b.id}`"
          :x="b.sx - 3"
          :y="b.sy - 3"
          :width="b.sw + 6"
          :height="b.sh + 6"
          rx="8"
          fill="transparent"
          :stroke="selectedId === b.id ? '#cf7970' : (hasHighlight && isBlockActive(b.id) ? '#19272e' : 'transparent')"
          :stroke-width="selectedId === b.id ? 3.2 : 2.3"
          class="cursor-pointer transition"
          @click="selectedId = b.id"
        />
      </svg>
    </div>

    <!-- Bottom Live Block Inspector / Caption Bar -->
    <div
      v-if="inspectorBlock"
      class="mt-1.5 w-full rounded-md border-l-4 border-[#193d51] bg-[#eff1f2] px-3.5 py-1.5 text-[12.4px] leading-snug text-[#19272e]"
      v-html="selectedId ? renderInlineMath(inspectorBlock.inspector) : (caption ? renderInlineMath(caption) : renderInlineMath(inspectorBlock.inspector))"
    />
  </div>
</template>
