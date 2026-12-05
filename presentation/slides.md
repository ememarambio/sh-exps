---
theme: default
colorSchema: light
title: PSF-Reconstruction Transformer — Architecture, Training & Ablations
aspectRatio: 16/9
canvasWidth: 980
mdc: true
transition: slide-left | slide-right
duration: 60min
export:
  format: pdf
  withClicks: false
  withToc: false
contextMenu: false
---

<div
  v-motion
  :initial="{ opacity: 0, y: -12 }"
  :enter="{ opacity: 1, y: 0, transition: { duration: 420 } }"
  class="mb-3 flex flex-wrap gap-2"
>
  <span class="psfr-pill psfr-pill-spot">SHWFS Telemetry</span>
  <span class="psfr-pill psfr-pill-dm">Applied DM Commands</span>
  <span class="psfr-pill psfr-pill-omega">Alternating &amp; Ω Attention</span>
  <span class="psfr-pill psfr-pill-query">Wide-Field J/K PSFs</span>
</div>

# PSF-Reconstruction Transformer

<p
  v-motion
  :initial="{ opacity: 0, x: -16 }"
  :enter="{ opacity: 1, x: 0, transition: { delay: 110, duration: 420 } }"
  class="text-lg font-medium text-[#193d51] mb-4"
>
Architecture, Training Techniques, and Planned Ablations for Wide-Field Closed-Loop AO
</p>

<div
  v-motion
  :initial="{ opacity: 0, y: 16 }"
  :enter="{ opacity: 1, y: 0, transition: { delay: 220, duration: 460 } }"
  class="psfr-card mt-4"
>
  <div class="grid grid-cols-3 gap-6">
    <div>
      <div class="text-xs font-bold uppercase tracking-wider text-[#193d51]">Audience</div>
      <div class="text-sm mt-1">AO technical team — bridging wavefront physics to first-principles deep learning</div>
    </div>
    <div>
      <div class="text-xs font-bold uppercase tracking-wider text-[#193d51]">Interactive Format</div>
      <div class="text-sm mt-1">60-min seminar with pop-out cutouts &amp; live SPECULA, Fourier, RoPE, and Muon explorers</div>
    </div>
    <div>
      <div class="text-xs font-bold uppercase tracking-wider text-[#193d51]">Simulation Source</div>
      <div class="text-sm mt-1">Closed-loop 0.2 s telemetry &amp; wide-field PSFs generated with SPECULA</div>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Marambio-Jimenez et al. (SPIE 2026, SHWFS ViT) · Rossi, Puglisi &amp; Agapito (JATIS 2026, SPECULA) · Véran et al. (JOSA A 1997, Telemetry PSF-R)
</div>

<!--
[00:00–01:30] Welcome everyone. Today we walk through the multi-frame PSF-Reconstruction Transformer from first principles, combining closed-loop AO physics with interactive deep-learning walkthroughs. SPECULA refers strictly to the end-to-end AO simulator generating our closed-loop telemetry and PSFs; the neural network is the PSF-Reconstruction Transformer.
-->

---
clicks: 3
---

# Encode one 0.2 s closed-loop exposure once — query any phase or PSF

<FigureSpotlight
  src="./figures/fig01_exposure_io.png"
  alt="End-to-end closed-loop exposure I/O"
  :steps="[
    {
      x: 1.0, y: 12.5, w: 31.0, h: 81.0, color: '#48b0da',
      label: '1 · Closed-Loop Telemetry In ($0.2\\text{ s}$)',
      detail: '100 noisy $224\\times 224$ SHWFS detector images ($2\\text{ ms}$ cadence) paired with 100 applied 702-mode DM command vectors.',
      bullets: ['SHWFS recorded in raw detector electrons at $700\\text{ nm}$', 'DM modes in $\\text{nm}$ RMS wavefront OPD over the pupil'],
    },
    {
      x: 34.0, y: 20.0, w: 30.5, h: 71.0, color: '#193d51',
      label: '2 · Encode Exposure Once',
      detail: 'The PSF-Reconstruction Transformer processes the entire 100-frame window once into a reusable shared exposure memory.',
      bullets: ['Separates heavy 4D telemetry fusion from science readout', 'Produces normalized spot, DM, and optional aux tokens'],
    },
    {
      x: 66.5, y: 12.5, w: 32.0, h: 81.0, color: '#8a6d1b',
      label: '3 · Query Phase & PSFs On Demand',
      detail: 'Two lightweight cross-attention decoders read the same memory without re-running the encoder.',
      bullets: ['100 instantaneous $256\\times 256$ J-band residual phase maps', 'Arbitrary $(x, y, \\lambda)$ $128\\times 128$ J/K PSFs across the $21^{\\prime\\prime}$ FoV'],
    },
  ]"
>
  <strong>Core mental model:</strong> Separate <em>exposure encoding</em> (executed once per 100-frame window) from <em>query decoding</em> (reused across every phase frame and field angle).
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Véran et al. (JOSA A 1997, Control-loop PSF-R) · Beltramo-Martin et al. (SPIE 2020, PSF-R Review) · Zhang et al. (CVPR 2026, D4RT query interface)
</div>

<!--
[01:30–03:00] Step through the three pop-out cutouts: Telemetry inputs -> Shared Exposure Encoder/Memory -> Dual Science Outputs.
-->

---
clicks: 3
---

# Closed-loop residuals, 2 ms loop delay, and 100-frame integration

<FigureSpotlight
  src="./figures/fig02_closedloop_delay_fov.png"
  alt="Three AO physical constraints"
  :steps="[
    {
      x: 1.8, y: 12.5, w: 32.0, h: 81.5, color: '#48b0da',
      label: '1 · Residual Wavefront Sensing',
      detail: 'In closed loop, the SHWFS measures only the $1.21\\text{ rad}$ on-axis residual after subtracting the $4.34\\text{ rad}$ RMS mirror shape.',
      bullets: ['Atmosphere ($4.52\\text{ rad}$) $-$ DM ($4.34\\text{ rad}$) $=$ Residual ($1.21\\text{ rad}$)', 'Applied DM modes carry low-order phase state'],
    },
    {
      x: 34.0, y: 12.5, w: 32.8, h: 81.5, color: '#cf7970',
      label: '2 · 1-Step ($2\\text{ ms}$) Loop Delay',
      detail: 'The mirror surface shaping frame $t$ was computed at step $t - 1$ ($2\\text{ ms}$ earlier), not the newly emitted controller output $\\mathbf{u}(t)$.',
      bullets: ['Model pairs detector frame $I(t)$ with applied mirror state $\\mathbf{c}(t)$', 'Timestamp lag guard rejects zero-delay controller commands $\\mathbf{u}(t)$'],
    },
    {
      x: 67.0, y: 12.5, w: 31.5, h: 81.5, color: '#8a6d1b',
      label: '3 · 100-Frame Speckle & FoV Integration',
      detail: 'Every long-exposure PSF — on-axis and off-axis — requires integrating all 100 frames to average $2\\text{ ms}$ speckles and jitter.',
      bullets: ['Single $2\\text{ ms}$ frame = noisy instantaneous speckle snapshot', 'Off-axis stars additionally traverse sheared high-altitude layers'],
    },
  ]"
>
  <strong>Physical takeaway:</strong> Every science PSF integrates 100 frames of speckle boiling and jitter; off-axis stars additionally experience sheared high-altitude layers across the <M t="21^{\prime\prime}" /> FoV.
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Taylor (Proc. R. Soc. A 1938, Frozen flow) · Fried (JOSA 1982, Angular anisoplanatism) · Rossi, Puglisi &amp; Agapito (JATIS 2026, SPECULA)
</div>

<!--
[03:00–04:30] Emphasize that multi-frame integration is essential for ALL long-exposure PSFs (on-axis and off-axis), while off-axis stars additionally suffer angular anisoplanatism.
-->

---

# Why feed applied DM commands alongside SHWFS frames?

<div class="psfr-body">
  <div class="psfr-card">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <span><strong>What is a DM command value?</strong> Each coefficient <M t="c_m(t)" /> is the <strong>modal RMS wavefront OPD (in nm)</strong> of zero-mean orthonormal mode <M t="M_m" /> over the pupil (total DM wavefront RMS <M t="= \sqrt{\sum_m c_m^2}\text{ nm}" />).</span>
    </div>

$$
\phi_{\text{POL}}(\mathbf{r}, t) = \phi_{\text{res}}(\mathbf{0}, \mathbf{r}, t) + \phi_{\text{DM}}(\mathbf{r}, t)
$$

</div>
  <div class="grid grid-cols-3 gap-3">
    <div class="psfr-card-spot" v-click>
      <h2>1. Compact Low-Order Prior &amp; Pre-Window State</h2>
      <p>A <M t="0.2\text{ s}" /> window begins mid-loop: integrator state accumulated before <M t="t = 0" /> is unobservable from residual frames <M t="t \in [0, 99]" /> alone. 12 DM tokens provide a noise-filtered phase summary.</p>
    </div>
    <div class="psfr-card-dm" v-click>
      <h2>2. Pseudo-Open-Loop Layer Tomography</h2>
      <p>Closed loop strips <M t="\gt 90\%" /> of low-order power from residuals <span class="psfr-cite">Véran et al., 1997</span>. Recovering full <M t="\phi_{\text{POL}}" /> across 100 frames helps track wind-translating layers driving off-axis shear <M t="\Delta\mathbf{r}_\ell = h_\ell\boldsymbol{\theta}" /> <span class="psfr-cite">Britton, 2006</span>.</p>
    </div>
    <div class="psfr-card-global" v-click>
      <h2>3. Servo-Lag &amp; Spot-Gain Context</h2>
      <p>Step differences <M t="\mathbf{c}(t) - \mathbf{c}(t-1)" /> directly expose <M t="2\text{ ms}" /> temporal lag errors and help calibrate <M t="7 \times 7" /> SHWFS optical-gain / truncation shifts. <strong>Tested directly in Ablation 1.</strong></p>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Véran et al. (JOSA A 1997, Control-loop PSF-R) · Britton (PASP 2006, Anisoplanatic AO PSFs) · Beltramo-Martin et al. (SPIE 2020)
</div>

<!--
[04:30–06:15] Starts with 1 definition box on entry; click through the 3 testable physical hypotheses for why applied DM commands help SCAO reconstruction.
-->

---

# Live explorer: scrub all 100 frames of SPECULA telemetry &amp; 2 ms lag

<InteractiveExposureExplorer />

<div class="psfr-caption mt-1.5">
<strong>Interactive demo:</strong> Press <strong>Play</strong> or scrub across the entire <M t="0\text{–}196\text{ ms}" /> exposure — both the full 100-step trace and the sliding <M t="2\text{ ms}" /> zoom window track applied mirror mode <M t="c_0(t)" /> vs. emitted controller output <M t="u_0(t)" /> continuously.
</div>

<!--
[06:15–07:30] Play through the full 0.2 s exposure live.
-->

---

# Seminar roadmap: four acts from AO telemetry to ablations

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card-spot">
      <h2>Act 1 · Closed-Loop AO Problem</h2>
      <ul>
        <li><M t="0.2\text{ s}" /> exposure contract: 100 SHWFS frames + 100 delayed DM commands</li>
        <li>Residual-only sensing, <M t="2\text{ ms}" /> servo delay, and 100-frame speckle averaging</li>
        <li>Why applied mirror state <M t="\mathbf{c}(t)" /> aids wide-field reconstruction</li>
      </ul>
    </div>
    <div class="psfr-card-global" v-click>
      <h2>Act 2 · Detailed Block Diagram &amp; Data Flow</h2>
      <ul>
        <li>Full 13-block schematic upfront: <M t="(I, \mathbf{c}) \to X \to M \to (\hat{\phi}, \widehat{I})" /></li>
        <li>Live "You are here" schematic at every step of <strong>Tokenizer → Encoder → Decoders</strong></li>
        <li>Derive <M t="\operatorname{asinh}" />, Fourier <M t="\Phi" />, Self-Attn, <code>RMSNorm</code> + <code>LayerScale</code>, RoPE, <M t="\Omega" />, &amp; Cross-Attn</li>
      </ul>
    </div>
    <div class="psfr-card-dm" v-click>
      <h2>Act 3 · Pretraining, Losses &amp; Optimization</h2>
      <ul>
        <li>Wind-tube MultiMAE (<M t="25\text{–}80\text{ m/s}" />) &amp; DDP-compatible encoder transfer</li>
        <li>Hellinger/flux losses &amp; detached Fraunhofer <code>.stable.pt</code> branching</li>
        <li>3-way <code>Muon + AdamW</code>, independent clip, WSD, &amp; data invariants</li>
      </ul>
    </div>
    <div class="psfr-card-omega" v-click>
      <h2>Act 4 · Ablations &amp; 3-Regime PSF Suite</h2>
      <ul>
        <li><code>Interleaved</code> vs. <M t="\Omega" /> + <M t="2 \times 2" /> DM telemetry × capacity matrix</li>
        <li>Core, AO-control, &amp; super-Nyquist wing <code>dex</code> / Hellinger / MTF suite</li>
        <li><em>Backup B1–B8:</em> scaling, precision, WSD, sizing, &amp; references</li>
      </ul>
    </div>
  </div>
</div>

<!--
[07:30–08:15] Roadmap in 4 acts: instead of abstract DL theory in a vacuum, Act 2 puts the whole machine on screen first and derives every deep-learning piece as we follow one exposure left-to-right through the network.
-->

---
clicks: 3
---

# Master block diagram: all 13 sub-blocks, RMSNorms, and tensor shapes

<FigureSpotlight
  src="./figures/fig16_detailed_block_diagram.png"
  alt="PSF-Reconstruction Transformer detailed block diagram"
  :steps="[
    {
      x: 1.5, y: 11.5, w: 26.5, h: 83.5, color: '#48b0da',
      label: '1 · Stage 1: Telemetry Tokenizer (B1–B3)',
      detail: 'Gathers 788 illuminated $7\\times 7$ spots $\\to \\operatorname{asinh} \\to \\mathrm{Linear}(49\\to 144) + \\Phi(x,y)$, paired with 12 DM slot tokens and 4 registers.',
      bullets: ['Outputs uniform tensor $X \\in \\mathbb{R}^{100\\times 804\\times 144}$', 'Dark subapertures execute zero FLOPs'],
    },
    {
      x: 28.5, y: 11.5, w: 36.2, h: 83.5, color: '#2f5d55',
      label: '2 · Stage 2: Alternating Encoder (B4–B8)',
      detail: '12 pairs (24 ViT5Blocks) alternate Frame-local (2D RoPE) and Cross-frame Global/$\\Omega$ (1D Time RoPE) self-attention + $4\\times$ GELU MLP.',
      bullets: ['Pre-RMSNorm, per-head QK-RMSNorm(24), and LayerScale($10^{-4}$)', 'Drops registers and applies symmetric Exit RMSNorm(144) $\\to$ memory $M$'],
    },
    {
      x: 65.2, y: 11.5, w: 33.5, h: 83.5, color: '#8a6d1b',
      label: '3 · Stage 3: Dual Science Decoders (B9–B13)',
      detail: 'Shared memory $M$ forks into a $\\times 3$ frame-locked Phase decoder and a $\\times 1$ frame-order-invariant wide-field PSF decoder.',
      bullets: ['Phase ($L=3$): $8\\times 8$ pupil tiles + 2D RoPE $\\to \\hat{\\phi} \\in \\mathbb{R}^{100\\times 256^2}$', 'PSF ($L=1$): $(x,y,\\lambda)$ query, $K$-only $\\Phi$/IDs $\\to \\mathrm{softmax}(128^2)\\times\\sigma$'],
    },
  ]"
>
  <strong>How we will walk through this diagram:</strong> Each Stage starts with a full-diagram <em>"You are here"</em> checkpoint, and every slide carries a live mini-schematic + <code>🔍 Full Map</code> button at top-left.
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Dosovitskiy et al. (ICLR 2021, ViT) · Wang et al. (CVPR 2025, VGGT; CVPR 2026, VGGT-Ω) · Zhang et al. (CVPR 2026, D4RT) · Marambio-Jimenez et al. (SPIE 2026)
</div>

<!--
[08:15–09:45] Present the complete detailed engineering block diagram upfront! Pop out Stages 1, 2, and 3 so the team sees all 13 sub-blocks before we walk through them one by one.
-->

---

# You are here — Stage 1 (`B1–B3`): raw telemetry → token tensor <M t="X" />

<ModelBlockDiagram
  mode="full"
  :highlight="['B1', 'B2', 'B3']"
  caption="<strong>Entering Stage 1 (Blocks B1–B3):</strong> Convert 100 raw $224\times 224$ SHWFS frames and 702-mode DM vectors into token tensor $X \in \mathbb{R}^{100\times 804\times 144}$. Click any block above to inspect its formula."
/>

<!--
[09:45–10:15] Stage 1 full-diagram checkpoint: highlight B1, B2, and B3 so everyone sees exactly where we are in the machine.
-->

---
clicks: 3
---

<ModelBlockDiagram mode="strip" :highlight="['B1', 'B2', 'B3']" />

# Stage 1 (`B1–B3`): pack each frame into <M t="A = 788" /> spots + 16 tokens

<FigureSpotlight
  src="./figures/fig04_tokenization_pupil_mask.png"
  alt="Pupil-selective tokenization"
  :steps="[
    {
      x: 1.8, y: 12.5, w: 36.0, h: 81.0, color: '#48b0da',
      label: '1 · B1: Gather Illuminated Tiles Only',
      detail: 'Select only the $A = 788$ tiles where any $8\\times 8$ pupil sample $> 0$; $236$ completely dark tiles are never sliced.',
      bullets: ['Cuts token count by 23% before the first linear layer', 'Guarantees exact bitwise invariance to dark-pixel noise'],
    },
    {
      x: 39.8, y: 12.5, w: 27.0, h: 81.0, color: '#8a6d1b',
      label: '2 · B1–B2: Per-Spot Embedding ($49 \\to 144$)',
      detail: 'Each $7\\times 7$ detector patch ($49\\text{ e}^-$) passes through $\\operatorname{asinh}$ compression, linear projection, and 2D Fourier tagging.',
      bullets: ['$\\operatorname{asinh}(x)$ stays linear across signed readout noise near $0\\text{ e}^-$', '$+\\, W_{\\text{pos}}\\Phi(x_i, y_i)$ stamps exact 2D subaperture coordinates'],
    },
    {
      x: 68.8, y: 12.5, w: 29.5, h: 81.0, color: '#cf7970',
      label: '3 · B3: Single-Frame Sequence ($804 \\times 144$)',
      detail: 'Concatenates $788$ illuminated spots $+\\, 12$ applied DM tokens (from 702 modes) $+\\, 4$ register scratchpads $= 804$ tokens/frame.',
      bullets: ['DM tokens carry learned slot IDs (no pupil $x, y$)', 'Registers act as global scratchpads, dropped before decoding'],
    },
  ]"
>
  <strong>Next inside Stage 1:</strong> Unpack <code>B1</code> (gather &amp; <M t="\operatorname{asinh}" />), <code>B2</code> (2D Fourier <M t="\Phi" />), and <code>B3</code> (packing <M t="X" />).
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Dosovitskiy et al. (ICLR 2021, Patch ViT) · Lupton, Gunn &amp; Szalay (AJ 1999, asinh) · Darcet et al. (ICLR 2024, ViT Registers)
</div>

<!--
[10:15–11:15] Overview of B1, B2, and B3 inside Stage 1; point out the live mini-schematic + Full Map toggle at top-left.
-->

---

<ModelBlockDiagram mode="strip" :highlight="['B1']" />

# Inside `B1`: why dark pixels run zero FLOPs &amp; why <M t="\operatorname{asinh}(\text{e}^-)" />

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card">
      <h2>1. Why Bitwise Invariant (<M t="\text{rtol} = 0,\; \text{atol} = 0" />)?</h2>
      <p>In CNNs or post-masked ViTs, strided convolutions, normalization reductions, or floating-point sum order still touch masked regions.</p>
      <ul class="mt-1.5">
        <li>From the static <M t="256 \times 256" /> pupil mask, we precompute integer indices <M t="\mathcal{I}_{\text{illum}}" /> for the <M t="A = 788" /> tiles where any <M t="8 \times 8" /> pupil sample <M t="\gt 0" />.</li>
        <li>Spot gathering slices <strong>only</strong> those <M t="A = 788" /> disjoint <M t="7 \times 7" /> patches out of the raw frame <em>before</em> <M t="\operatorname{asinh}" />, linear layers, or norms.</li>
        <li>The 236 dark subapertures (11,564 pixels) execute <strong>zero FLOPs</strong> and never enter the computation graph — adding <M t="+500\text{ e}^-" /> there cannot alter a single bit.</li>
      </ul>
    </div>
    <div class="psfr-card-spot" v-click>
      <h2>2. Why <M t="\operatorname{asinh}(\text{electrons})" /> Compression? <span class="psfr-cite">Lupton et al., 1999</span></h2>

$$
\operatorname{asinh}(x) = \ln\!\left(x + \sqrt{x^2 + 1}\right) \approx \begin{cases} x, & |x| \ll 1 \\ \ln(2x), & x \gg 1 \end{cases}
$$

<ul class="mt-1">
  <li><strong>Signed readout noise near <M t="0\text{ e}^-" />:</strong> Bias-subtracted CCD pixels with <M t="1.6\text{ e}^-" /> read noise fluctuate negative and positive. Unlike <M t="\log x" /> or <M t="\sqrt{x}" />, <M t="\operatorname{asinh}(x)" /> is smooth, odd, and linear through zero without clipping bias.</li>
  <li><strong>Bright spot cores (<M t="x \gg 1\text{ e}^-" />):</strong> Logarithmic tail compresses wide guide-star flux and speckle contrast into <M t="\mathcal{O}(1)" /> activations while keeping faint spot wings resolved.</li>
</ul>
  </div>
</div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Lupton, Gunn &amp; Szalay (AJ 1999, Inverse hyperbolic sine astronomical flux scaling) · Dosovitskiy et al. (ICLR 2021, Patch tokenization)
</div>

<!--
[11:15–12:30] Block B1 highlighted on the mini-schematic: gather-before-project bitwise invariance and asinh dynamic-range compression.
-->

---

<ModelBlockDiagram mode="strip" :highlight="['B2']" />

# Inside `B2`: flat spot lists lose 2D geometry — why Fourier <M t="\Phi(x, y)" /> works

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card-dm">
      <h2>1. The Tokenizer Bottleneck: Why Raw <M t="(x, y)" /> Fails</h2>
      <p>Once 236 dark tiles are dropped into a flat list of <M t="788" /> vectors, list index <M t="i" /> no longer maps linearly to 2D pupil position. Why not just project raw <M t="(x_i, y_i) \in [-1, 1]^2" /> via <M t="W [x_i; y_i] + b" />?</p>
      <ul class="mt-1.5">
        <li>A linear map from <M t="\mathbb{R}^2 \to \mathbb{R}^{144}" /> has <M t="\operatorname{rank} \le 2" /> — it can only form <strong>planar tip/tilt ramps</strong> across the pupil.</li>
        <li>Every hidden unit is monotonic, peaking at the outer pupil rim and <strong>unable to isolate an interior subaperture or spider edge</strong>.</li>
      </ul>
    </div>
    <div class="psfr-card-spot" v-click>
      <h2>2. Optical Vernier: Dyadic Basis <M t="\Phi(x, y)" /> <span class="psfr-cite">Tancik et al., 2020</span></h2>
      <p>Lift <M t="x" /> and <M t="y" /> onto 5 octave harmonics <M t="f \in \{0.5, 1, 2, 4, 8\}" /> cycles across <M t="[-1, 1]" /> (up to subaperture Nyquist <M t="W/4 = 8" />; 18 basis terms):</p>
      <ul class="mt-1.5">
        <li>Evaluates <M t="\sin(2\pi f x),\; \cos(2\pi f x)" /> (dropping redundant Nyquist <M t="\cos" /> at cell centers where <M t="\cos(16\pi u) = 0" />).</li>
        <li><strong>Coarse-to-fine vernier:</strong> <M t="f = 0.5" /> fixes global pupil hemisphere without <M t="2\pi" /> wrap; <M t="f = 8" /> resolves a single subaperture.</li>
        <li>Added at unit gain (<M t="+ W_{\text{pos}}\Phi(x_i, y_i),\; g_0 = 1" />) so every token carries <M t="\mathcal{O}(1)" /> 2D identity into Stage 2.</li>
      </ul>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Tancik et al. (NeurIPS 2020, Fourier feature coordinate lifting &amp; spectral bias) · Marambio-Jimenez et al. (SPIE 2026, Non-aliased pupil harmonics)
</div>

<!--
[12:30–13:45] Block B2 highlighted on the mini-schematic: why raw (x, y) is rank-2 planar tilt and how dyadic Fourier waves form a coarse-to-fine optical vernier.
-->

---

<ModelBlockDiagram mode="strip" :highlight="['B2']" />

# Live explorer (`B2`): compare raw <M t="(x, y)" /> tilt vs. dyadic Fourier waves

<InteractiveFourierPosExplorer />

<!--
[13:45–15:00] Interactive walkthrough of Block B2.
-->

---

<ModelBlockDiagram mode="strip" :highlight="['B3']" />

# Inside `B3`: pack <M t="X \in \mathbb{R}^{100 \times 804 \times 144}" /> (+ optional async sensors)

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card">
      <h2>Synchronous Per-Frame Bundle (<M t="804" /> Tokens/Frame)</h2>
      <table>
        <thead>
          <tr><th>Stream</th><th>Tokenization</th><th>Coordinate / Slot Tag</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><span class="psfr-pill psfr-pill-spot">SHWFS</span></td>
            <td><M t="A = 788" /> spots (<M t="\operatorname{asinh}(\text{e}^-)" />)</td>
            <td><M t="+ W_{\text{pos}}\Phi(x_i, y_i)" />, frame <M t="t" /></td>
          </tr>
          <tr>
            <td><span class="psfr-pill psfr-pill-dm">DM</span></td>
            <td><M t="702" /> modes → <M t="12" /> tokens/frame</td>
            <td>Learned slot IDs <M t="0\dots 11" />, frame <M t="t" /></td>
          </tr>
          <tr>
            <td><span class="psfr-pill psfr-pill-reg">Registers</span></td>
            <td><M t="4" /> scratchpad tokens/frame</td>
            <td>Learned scratchpads <span class="psfr-cite">Darcet et al., 2024</span></td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="psfr-card-omega" v-click>
      <h2>Optional Asynchronous Auxiliary Telemetry</h2>
      <p class="mb-1.5">Slower instrument vectors (e.g. vibration, wind, or focal-plane tip/tilt) plug in via a named <code>TelemetryAdapter</code>:</p>
      <ul>
        <li>Keep <strong>native fractional frame timestamps</strong> (e.g., <M t="t = 1.25" />).</li>
        <li>Normalized by training-set feature RMS and projected to <M t="d = 144" />.</li>
        <li>Join cross-frame attention in Stage 2 at their exact timestamp; cleanly omitted when absent.</li>
      </ul>
    </div>
  </div>

  <div v-click class="psfr-takeaway">
  <strong>Exiting Stage 1:</strong> Uniform token tensor <M t="X \in \mathbb{R}^{100 \times 804 \times 144}" /> now crosses the wire into Stage 2.
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Darcet, Oquab, Mairal &amp; Bojanowski (ICLR 2024, Vision Transformers Need Registers) · Marambio-Jimenez et al. (SPIE 2026)
</div>

<!--
[15:00–16:00] Block B3 highlighted: completes Stage 1 and hands X into Stage 2.
-->

---

# You are here — Stage 2 (`B4–B8`): alternating Encoder maps <M t="X \to M" />

<ModelBlockDiagram
  mode="full"
  :highlight="['B4', 'B5', 'B6', 'B7', 'B8']"
  caption="<strong>Entering Stage 2 (Blocks B4–B8):</strong> 12 alternating Frame-local (B4–B5) and Cross-frame Global/$\Omega$ (B6–B7) pairs fuse space and time, exiting through symmetric $\mathrm{RMSNorm}(144)$ (B8) into shared memory $M$."
/>

<!--
[16:00–16:30] Stage 2 full-diagram checkpoint: highlight B4–B8 so everyone sees the exact internal structure of the 12-pair encoder loop and exit RMSNorm before diving in.
-->

---
clicks: 2
---

<ModelBlockDiagram mode="strip" :highlight="['B4', 'B7']" />

# Stage 2 intuition (`B4, B7`): self-attention as a dynamic reconstructor

<FigureSpotlight
  src="./figures/fig03_attention_as_reconstructor.png"
  alt="SPECULA calibrated reconstructor vs dynamic attention"
  :steps="[
    {
      x: 1.8, y: 12.5, w: 46.0, h: 81.0, color: '#193d51',
      label: '1 · SPECULA Calibrated Reconstructor $R$',
      detail: 'Actual $[100 \\times 1{,}364]$ closed-loop reconstructor mapping $682$ $x$-slopes and $682$ $y$-slopes to $100$ orthonormal modes.',
      bullets: ['Optimal under stationary, linear, single-frame Gaussian assumptions', 'Weights $R_{mk}$ stay frozen regardless of spot truncation or wind shear'],
    },
    {
      x: 52.0, y: 12.5, w: 46.5, h: 81.0, color: '#48b0da',
      label: '2 · Encoder Self-Attention on $X$',
      detail: 'Projects $Q, K, V$ from token matrix $X$ and recomputes mixing weights $\\alpha_{ij}(Q_i, K_j)$ from live telemetry on every exposure.',
      bullets: ['Couples subapertures globally across spiders in 1 hop', 'Fuses spots, DM modes, and multi-frame wind history jointly'],
    },
  ]"
>
  <strong>AO intuition for Self-Attention:</strong> Instead of static reconstructor weights <M t="R_{mk}" />, every token in <M t="X" /> computes input-adaptive coupling weights <M t="\alpha_{ij}" /> across the aperture and exposure.
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Vaswani et al. (NeurIPS 2017, Attention Is All You Need) · Rossi et al. (JATIS 2026, SPECULA) · Marambio-Jimenez et al. (SPIE 2026)
</div>

<!--
[16:30–17:30] Ground self-attention (B4, B7) directly against SPECULA's calibrated closed-loop matrix R.
-->

---

<ModelBlockDiagram mode="strip" :highlight="['B4', 'B5']" />

# Inside `B4–B5`: self-attention on <M t="X" />, 6 parallel heads, and <M t="4\times" /> MLP

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card-spot">
      <h2>1. Self-Attention + MLP Block <span class="psfr-cite">Vaswani et al., 2017</span></h2>
      <p>Given token matrix <M t="X \in \mathbb{R}^{N \times 144}" />, normalize (<M t="\hat{X} = \operatorname{RMSNorm}(X)" />) and project <M t="Q, K, V" /> from the <strong>same sequence</strong>:</p>

$$
Q = \hat{X} W_Q,\quad K = \hat{X} W_K,\quad V = \hat{X} W_V
$$

<ul>
  <li>Split width <M t="d = 144" /> into <strong>6 heads</strong> (<M t="d_h = 24" />), apply per-head <code>QK-RMSNorm</code>, and mix values via <M t="\alpha^{(h)}_{ij} = \operatorname{softmax}_j(Q_i^{(h)\top} K_j^{(h)} / \sqrt{24})" />.</li>
  <li>Concatenate heads (<M t="W_O" />), gate residual by <code>LayerScale</code> <M t="(10^{-4})" />, then apply <code>Pre-RMSNorm</code> + <M t="4\times" /> GELU MLP <M t="(144 \to 576 \to 144)" /> <span class="psfr-cite">Hendrycks &amp; Gimpel, 2016</span>.</li>
</ul>
    </div>
    <div class="psfr-card-global" v-click>
      <h2>2. Why 6 Parallel Heads? Distinct Physical Couplings</h2>
      <p>A single softmax map per block could only focus on one neighborhood at a time. Running 6 heads in parallel lets each block simultaneously:</p>
      <ul class="mt-1.5">
        <li><strong>Head group A (local slopes):</strong> integrate wavefront gradients across adjacent subapertures.</li>
        <li><strong>Head group B (spiders &amp; DM):</strong> bridge discontinuities across Subaru's four spider vanes and read the 12 applied DM tokens.</li>
        <li><strong>Head group C (frozen flow):</strong> in temporal blocks, track wind-advected phase features shifting over <M t="\Delta t" />.</li>
      </ul>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Vaswani et al. (NeurIPS 2017, Scaled dot-product &amp; Multi-Head Attention) · Hendrycks &amp; Gimpel (2016, GELU) · Marambio-Jimenez et al. (SPIE 2026)
</div>

<!--
[17:30–18:45] Walk through B4 and B5: notice Pre-RMSNorm and per-head QK-RMSNorm inside every block — let's explain RMSNorm explicitly on the next slide!
-->

---

<ModelBlockDiagram mode="strip" :highlight="['B4', 'B5', 'B7', 'B8', 'B10', 'B12', 'B13']" />

# Stabilizing 24 blocks: why `RMSNorm` and `LayerScale` are needed

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card">
      <h2>1. How <code>RMSNorm</code> Controls Scale <span class="psfr-cite">Zhang &amp; Sennrich, 2019</span></h2>
      <p>Across 48 residual additions and <M t="80{,}400" /> global keys, unnormalized activations drift in scale and large dot products <M t="q^\top k" /> collapse softmax into one-hot spikes with vanishing gradients.</p>

$$
\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{k=1}^{d} x_k^2 + \varepsilon}} \odot g
$$

<ul class="mt-1">
  <li><strong><code>Pre-RMSNorm</code> (<code>B4, B5, B7, B10, B12</code>):</strong> projects branch inputs onto the <M t="\sqrt{d}" />-sphere while keeping the residual path unblocked <span class="psfr-cite">Xiong et al., 2020</span>.</li>
  <li><strong>Per-head <code>QK-RMSNorm(24)</code> (before RoPE):</strong> bounds <M t="\|q\|_2, \|k\|_2 = \sqrt{24}" /> so attention logits stay finite <span class="psfr-cite">Dehghani et al., 2023</span>.</li>
  <li><strong>Exit &amp; Readout <code>RMSNorm(144)</code> (<code>B8, B10, B13</code>):</strong> equalizes spots, DM, and aux in <M t="M" /> and conditions linear heads.</li>
</ul>
    </div>
    <div class="psfr-card-spot" v-click>
      <h2>2. <code>LayerScale</code> <M t="(\gamma_0 = 10^{-4})" /> <span class="psfr-cite">Touvron et al., 2021</span></h2>
      <p>Even with normalized inputs, summing 48 randomly initialized Attn and MLP branches at unit gain scrambles tokens at step 0 and drowns out <code>B2</code>'s 2D pupil tag.</p>

$$
x \leftarrow x + \gamma \odot f\!\left(\operatorname{RMSNorm}(x)\right), \qquad \gamma_0 = 10^{-4}\,\mathbf{1}
$$

<ul class="mt-1">
  <li><strong>Near-identity start:</strong> gating every Attn &amp; MLP branch (<code>B4, B5, B7, B10, B12</code>) by <M t="\gamma \in \mathbb{R}^{144}" /> at <M t="10^{-4}" /> makes the 24-block stack satisfy <M t="x_L \approx x_0" /> at update 0.</li>
  <li><strong>Preserves physical tags:</strong> 2D Fourier subaperture coordinates and DM slot IDs travel cleanly into deep cross-frame blocks from the very first step.</li>
  <li><strong>Gradual specialization:</strong> each feature channel opens its own scalar valve <M t="\gamma_k" /> (via zero-weight-decay <code>AdamW</code>) only as useful wavefront couplings emerge.</li>
</ul>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Zhang &amp; Sennrich (NeurIPS 2019, RMSNorm) · Xiong et al. (ICML 2020, Pre-Norm) · Dehghani et al. (ICML 2023, ViT-22B QK-Norm) · Touvron et al. (ICCV 2021, CaiT LayerScale)
</div>

<!--
[18:45–20:00] Explain why normalization and residual gating are essential in a 24-block ViT (preventing activation drift, QK softmax saturation over 80,400 keys, and step-0 scrambling of the residual highway), then show how RMSNorm and LayerScale (gamma_0 = 1e-4) solve those complementary failure modes together.
-->

---
clicks: 2
---

<ModelBlockDiagram mode="strip" :highlight="['B4', 'B5', 'B6', 'B7']" />

# Scaling Stage 2 to 100 frames (`B4–B7`): 12 Frame ↔ Global pairs

<FigureSpotlight
  src="./figures/fig07_alternating_attention_pattern.png"
  alt="Alternating Frame and Global attention receptive field"
  :steps="[
    {
      x: 1.8, y: 13.5, w: 45.0, h: 79.0, color: '#48b0da',
      label: '1 · Half-Step a (B4–B5): Frame-Local Block',
      detail: 'Runs the block independently on each $2\\text{ ms}$ frame ($N = 804$ tokens/frame) across the pupil.',
      bullets: ['Integrates spatial slopes across Subaru spiders', 'Writes condensed frame summaries into the 4 registers'],
    },
    {
      x: 51.0, y: 13.5, w: 47.2, h: 79.0, color: '#2f5d55',
      label: '2 · Half-Step b (B6–B7): Cross-Frame Block',
      detail: 'Runs self-attention across all 100 frames ($N = 80{,}400$ tokens + optional async sensors) over the $0.2\\text{ s}$ exposure.',
      bullets: ['Tracks wind-advected turbulence translating across subapertures', 'Repeated across 12 alternating pairs (24 blocks total)'],
    },
  ]"
>
  <strong>Next inside <code>B4</code> &amp; <code>B7</code>:</strong> How does <code>B4</code> aim at a <em>relative pupil offset</em> <M t="(\Delta x, \Delta y)" />, and <code>B7</code> aim at a <em>relative wind lag</em> <M t="\Delta t" />?
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Wang et al. (CVPR 2025, VGGT alternating frame/global self-attention) · Taylor (Proc. R. Soc. A 1938, Frozen-flow advection)
</div>

<!--
[20:00–21:00] Alternating spatial (B4–B5) and temporal (B6–B7) blocks across 12 pairs.
-->

---

<ModelBlockDiagram mode="strip" :highlight="['B4', 'B7']" />

# How RoPE works (`B4 & B7`): <M t="2\times 2" /> rotation on channel pairs of <M t="q_i" /> and <M t="k_j" />

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card-spot">
      <h2>1. What <M t="q_i, k_j" />, and <M t="R(\theta)" /> Are <span class="psfr-cite">Su et al., 2024</span></h2>
      <p>In each head (<M t="d_h = 24" />), token <M t="i" /> (at coordinate <M t="x_i" />) forms query <M t="q_i \in \mathbb{R}^{24}" />, and token <M t="j" /> (at <M t="x_j" />) forms key <M t="k_j \in \mathbb{R}^{24}" /> and value <M t="v_j \in \mathbb{R}^{24}" />. Group the 24 channels into <strong>12 two-channel pairs</strong> <M t="q_i^{(m)}, k_j^{(m)} \in \mathbb{R}^2" /> and rotate each pair by <M t="R(\theta)" />:</p>

$$
R(\theta) = \begin{bmatrix}\cos\theta & -\sin\theta \\ \sin\theta & \cos\theta\end{bmatrix}, \quad \begin{aligned}\tilde{q}_i^{(m)} &= R(\omega_m x_i)\,q_i^{(m)} \\ \tilde{k}_j^{(m)} &= R(\omega_m x_j)\,k_j^{(m)}\end{aligned}
$$

<ul class="mt-1">
  <li><strong>Different frequencies <M t="\omega_m" />:</strong> slow pairs measure wide pupil/time spans; fast pairs resolve adjacent subapertures or <M t="2\text{ ms}" /> steps.</li>
  <li><strong>Why <M t="v_j" /> is NOT rotated:</strong> <M t="\tilde{q}_i, \tilde{k}_j" /> only compute the scalar routing weight <M t="\alpha_{ij}" />, while unrotated <M t="v_j" /> carries the wavefront measurement to average (<M t="\sum_j \alpha_{ij} v_j" />).</li>
</ul>
    </div>
    <div class="psfr-card-global" v-click>
      <h2>2. Why Absolute Position Cancels in <M t="\tilde{q}_i^\top \tilde{k}_j" /></h2>
      <p>Rotating two 2D vectors and taking their dot product depends <strong>only on the angle between them</strong>, since <M t="R(\theta_1)^\top R(\theta_2) = R(\theta_2 - \theta_1)" />:</p>

$$
\big(\tilde{q}_i^{(m)}\big)^\top \tilde{k}_j^{(m)} = q_i^{(m)\top}\!\underbrace{R(\omega_m x_i)^\top R(\omega_m x_j)}_{=\, R\big(\omega_m(x_j - x_i)\big)} k_j^{(m)}
$$

<ul class="mt-1">
  <li><strong>Exact shift equivariance:</strong> individual coordinates <M t="x_i, x_j" /> cancel — the score depends strictly on <strong>relative offset <M t="\Delta x = x_j - x_i" /></strong> (or lag <M t="\Delta t = t_j - t_i" />).</li>
  <li><strong>Steering to target <M t="\Delta x^*" />:</strong> <M t="W_Q, W_K" /> set a base angle <M t="-\omega_m \Delta x^*" /> between <M t="q_i^{(m)}" /> and <M t="k_j^{(m)}" />, so <M t="\tilde{q}_i^{(m)}" /> and <M t="\tilde{k}_j^{(m)}" /> align (<M t="0^\circ" />, peak dot product) at <M t="x_j - x_i = \Delta x^*" />.</li>
  <li><strong>6 frequencies <M t="\omega_1\dots\omega_6" />:</strong> summing all pairs cancels periodic <M t="2\pi" /> wrap-around aliases outside <M t="\Delta x^*" />.</li>
</ul>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Su et al. (Neurocomputing 2024, RoFormer rotary position embedding) · Heo et al. (ECCV 2024, 2D Axial Rotary Position Embedding for ViTs)
</div>

<!--
[21:00–22:00] First-principles derivation of RoPE: define q_i, k_j, the 2x2 rotation matrix R(theta) acting on 2-channel pairs, why V is unrotated, and how R(omega x_i)^T R(omega x_j) = R(omega (x_j - x_i)) cancels absolute position.
-->

---
clicks: 2
---

<ModelBlockDiagram mode="strip" :highlight="['B4', 'B7']" />

# Applying RoPE in `B4 & B7`: 2D pupil coordinates &amp; 1D frame time

<FigureSpotlight
  src="./figures/fig05_rope_2d_1d.png"
  alt="2D Spatial and 1D Temporal RoPE"
  :steps="[
    {
      x: 1.8, y: 12.5, w: 47.4, h: 81.0, color: '#48b0da',
      label: '1 · B4: 2D Spatial RoPE in Frame Blocks',
      detail: 'Splits the 24 head channels into six $x$-pairs ($\\omega_1\\dots\\omega_6$ rotated by $\\omega_m x$) and six $y$-pairs (rotated by $\\omega_m y$).',
      bullets: ['Query $i$ at $(x_i, y_i)$ and Key $j$ at $(x_j, y_j)$ interact strictly via $\\Delta x = x_j - x_i$ and $\\Delta y = y_j - y_i$', 'Summing 6 geometric frequencies $\\omega_m$ creates a localized receptive field centered at $(\\Delta x^*, \\Delta y^*)$', 'DM tokens pass $(0, 0) \\Rightarrow R(0) = I_2$ (global mirror modes have no single subaperture coordinate)'],
    },
    {
      x: 50.8, y: 12.5, w: 47.4, h: 81.0, color: '#2f5d55',
      label: '2 · B7: 1D Temporal RoPE in Cross-Frame Blocks',
      detail: 'Passes frame coordinate $(t, 0)$ so spots, DM commands, registers, and fractional-$t$ aux tokens rotate by $\\omega_m t$.',
      bullets: ['Dot product $\\tilde{q}_i^\\top \\tilde{k}_j$ depends strictly on signed frame lag $\\Delta t = t_j - t_i$ ($2\\text{ ms}$/frame)', 'A head looking $\\Delta t^* = -3$ frames ($-6\\text{ ms}$ upwind) behaves identically at $t_i = 10\\text{ ms}$ and $t_i = 180\\text{ ms}$'],
    },
  ]"
>
  <strong>Why both <code>B2</code> Fourier and <code>B4/B7</code> RoPE?</strong> Additive <M t="\Phi(x_i, y_i)" /> stamps absolute pupil identity (e.g., spider edges) onto token content; multiplicative RoPE makes <M t="\tilde{q}_i^\top \tilde{k}_j" /> routing shift-equivariant in <M t="(\Delta x, \Delta y)" /> and <M t="\Delta t" />.
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Tancik et al. (NeurIPS 2020, Fourier features) · Su et al. (Neurocomputing 2024, RoFormer) · Heo et al. (ECCV 2024, 2D ViT RoPE)
</div>

<!--
[22:00–22:45] Show how the exact same 2x2 pair-rotation mechanism operates in 2D across the 32x32 pupil in B4 and in 1D across the 100-frame timeline in B7.
-->

---

<ModelBlockDiagram mode="strip" :highlight="['B4', 'B7']" />

# Interactive RoPE explorer (`B4 & B7`): rotating <M t="\tilde{q}_i, \tilde{k}_j" /> pairs &amp; <M t="\Delta" /> alignment

<InteractiveRopeExplorer />

<!--
[22:00–23:15] Live RoPE constructive interference & shift-equivariance explorer.
-->

---
clicks: 2
---

<ModelBlockDiagram mode="strip" :highlight="['B6', 'B7', 'B8']" />

# Compressing `B6`: the <M t="\Omega" /> encoder bottlenecks 25% of global stages

<FigureSpotlight
  src="./figures/fig08_arch_omega.png"
  alt="Omega encoder architecture"
  :steps="[
    {
      x: 27.2, y: 19.0, w: 36.2, h: 34.5, color: '#9e8ac7',
      label: '1 · B6: Register-Only Cross-Frame Bottleneck',
      detail: 'All-to-all attention across $80{,}400$ tokens is quadratic. In $\\Omega$ stages, only the 4 registers/frame ($400$ tokens total) attend across frames.',
      bullets: ['Spot, DM, and auxiliary context tokens bypass untouched', 'Identical block parameter shapes — loads the exact same initial weights'],
    },
    {
      x: 27.2, y: 52.0, w: 36.2, h: 37.0, color: '#5b4685',
      label: '2 · Schedule: Stages 2, 6, and 10 → Exit B8',
      detail: 'Replaces 3 of the 12 cross-frame blocks (25%) while ending with full global stages before symmetric Exit RMSNorm (B8).',
      bullets: ['Spots & DM read updated registers in the very next frame-local block', 'Tests whether compact per-frame summaries suffice for temporal mixing'],
    },
  ]"
>
  <strong>Exiting Stage 2 via <code>B8</code>:</strong> Registers are dropped and symmetric <code>RMSNorm(144)</code> yields shared exposure memory <M t="M" />.
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Wang et al. (CVPR 2026, VGGT-Ω register-only cross-frame exchange) · Darcet et al. (ICLR 2024, ViT Registers)
</div>

<!--
[23:15–24:15] Blocks B6–B8 highlighted: Omega bottleneck and symmetric exit RMSNorm producing M.
-->

---

<ModelBlockDiagram mode="strip" :highlight="['B6', 'B7']" />

# Live explorer (`B6`): toggle `Interleaved` vs. <M t="\Omega" /> &amp; inspect any pair

<InteractiveOmegaToggle />

<div class="psfr-caption mt-1.5">
<strong>Interactive demo:</strong> Switch between <strong>Interleaved</strong> and <strong><M t="\Omega" /> Schedule</strong> above, and click stages <code>2</code>, <code>6</code>, or <code>10</code> vs. <code>1</code> or <code>12</code> to trace token routing and bypasses.
</div>

<!--
[24:15–25:15] Live Omega vs Interleaved router explorer.
-->

---

# You are here — Stage 3 (`B9–B13`): dual decoders read shared memory <M t="M" />

<ModelBlockDiagram
  mode="full"
  :highlight="['B9', 'B10', 'B11', 'B12', 'B13']"
  caption="<strong>Entering Stage 3 (Blocks B9–B13):</strong> Shared memory $M$ forks into the frame-locked On-Axis Phase Decoder (B9–B10, top) and the frame-order-invariant Wide-Field PSF Decoder (B11–B13, bottom)."
/>

<!--
[25:15–25:45] Stage 3 full-diagram checkpoint: highlight B9–B13 on the master diagram showing the exact fork from M into the top Phase branch and bottom PSF branch.
-->

---
clicks: 2
---

<ModelBlockDiagram mode="strip" :highlight="['B9', 'B10', 'B11', 'B12']" />

# Stage 3 (`B9–B12`): cross-attention queries <M t="M" /> with opposite symmetries

<FigureSpotlight
  src="./figures/fig09_dual_decoders_symmetries.png"
  alt="Phase vs PSF science decoders"
  :steps="[
    {
      x: 1.8, y: 12.5, w: 47.2, h: 81.5, color: '#48b0da',
      label: '1 · B9–B10: Phase Decoder ($L = 3$, Frame-Locked)',
      detail: 'Projects all 64 native pupil samples per $8\\times 8$ tile ($+\\,\\Phi(x, y)$) into 1,024 queries $Q_{\\text{tile}}$ that cross-attend strictly to frame $t$ spots.',
      bullets: ['2D pupil RoPE aligns tile queries with nearby spots; resolves spider edges', 'Preserves predicted piston on $\\text{pupil} > 0$; masks $\\text{pupil} = 0$ to $0$'],
    },
    {
      x: 51.0, y: 12.5, w: 47.2, h: 81.5, color: '#8a6d1b',
      label: '2 · B11–B12: PSF Decoder ($L = 1$, Order-Invariant)',
      detail: 'Maps arbitrary sky-angle queries $(x, y, \\lambda)$ across all 100 frames of spots + DM + aux in $M$ with zero frame-index inputs.',
      bullets: ['Shuffling frame order $\\pi(1\\dots T)$ leaves predicted PSF invariant', 'Evaluates 1 or 1,025 field positions without re-running Stage 1 or Stage 2'],
    },
  ]"
>
  <strong>Self- vs. Cross-Attention:</strong> Stage 2 ran <em>self-attention</em> (<M t="Q, K, V" /> all from <M t="X" />) once; Stage 3 runs <em>cross-attention</em> (<M t="Q" /> from science coordinates, <M t="K, V" /> from frozen memory <M t="M" />).
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Vaswani et al. (NeurIPS 2017, Cross-Attention) · Zhang et al. (CVPR 2026, D4RT query decoder) · Zaheer et al. (NeurIPS 2017, Deep Sets permutation invariance)
</div>

<!--
[25:45–27:00] Blocks B9–B12 highlighted: Cross-Attention and opposite physical symmetries.
-->

---

<ModelBlockDiagram mode="strip" :highlight="['B11', 'B12', 'B13']" />

# Inside `B11–B13`: cross-attention <M t="K" />-only addressing &amp; factored readout

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card-dm">
      <h2>1. Inside <code>B12</code>: Why Shift Keys (<M t="K" />) Only</h2>
      <p>PSF queries <M t="Q_{\text{field}}" /> are focal-plane sky angles <M t="(\theta_x, \theta_y, \lambda)" />, whereas memory <M t="M" /> lives in pupil × modality space:</p>

$$
\begin{aligned}
V_{\text{in}} &= \operatorname{RMSNorm}(M),\quad K_{\text{in}} = V_{\text{in}} + E_{\text{addr}} \\
Q_{\text{in}} &= \operatorname{RMSNorm}(Q_{\text{field}})
\end{aligned}
$$

<ul class="mt-1">
  <li><strong>Different coordinate spaces:</strong> 2D pupil RoPE cannot pair sky angle with subaperture <M t="(x, y)" />, so <M t="E_{\text{addr}}" /> adds 2D Fourier <M t="\Phi(x, y)" /> + modality/slot IDs (spot, DM <M t="0\dots 11" />, aux) to <strong>keys <M t="K" /> only</strong> (<M t="V" /> unshifted, no <M t="t" />).</li>
  <li><strong>Clean DM fusion toggle:</strong> <code>--no-psf-commands</code> sets <code>command_key_ids = None</code> and omits DM keys (zero unused DDP/<code>AdamW</code> params), whereas <code>--command-mode zero</code> zeroes DM values while keeping all 12 slots.</li>
</ul>
    </div>
    <div class="psfr-card-query" v-click>
      <h2>2. Inside <code>B10 &amp; B13</code>: Asymmetric Width &amp; Readout</h2>
      <p>After final <M t="\operatorname{RMSNorm}" />, each <M t="(x, y, \lambda)" /> query predicts unit-sum shape times crop flux:</p>

$$
\widehat{I}(x, y, \lambda) = \underbrace{\mathrm{softmax}_{128\times 128}(z)}_{\text{unit-sum crop shape } p} \times \underbrace{\sigma(f)}_{\text{crop flux } \hat{F} \in (0, 1)}
$$

<ul class="mt-1">
  <li>Enforces nonnegative pixels, crop flux <M t="\le 1" />, and accounts for halo energy scattered outside <M t="128\times 128" />.</li>
  <li><strong>Asymmetric <code>decoder_dim</code>:</strong> when widening encoder <M t="d = 192" /> at <code>decoder_dim = 144</code>, <code>B10</code> &amp; <code>B12</code> project <M t="192 \to 144" /> K/V per block via rectangular <code>Muon</code> weights while keeping the <M t="16{,}384" />-px head at <code>144</code>.</li>
</ul>
  </div>
</div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Vaswani et al. (NeurIPS 2017) · Zhang et al. (CVPR 2026, D4RT) · Barron, Gnanapragasam &amp; Tschannen (2026, log1p-shifted softmax)
</div>

<!--
[27:00–28:15] Blocks B11–B13 highlighted: notice how V_in = RMSNorm(M) and K_in = V_in + E_addr match psfr.py lines 702–704 identically!
-->

---

<ModelBlockDiagram mode="strip" />

# End-to-end block summary (`B1–B13`): raw telemetry to phase &amp; PSFs

<div class="psfr-body">
<table>
  <thead>
    <tr><th>Blocks</th><th>Tensor Transformation</th><th>Core Mechanisms &amp; Norms</th><th>Physical Symmetry</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><strong><code>B1–B3</code> · Tokenizer</strong></td>
      <td><M t="(I, \mathbf{c}) \to X \in \mathbb{R}^{100\times 804\times 144}" /></td>
      <td>Illuminated gather, <M t="\operatorname{asinh}" />, dyadic Fourier <M t="\Phi(x, y)" />, DM slots, registers</td>
      <td>Exact bitwise dark-pixel invariance</td>
    </tr>
    <tr>
      <td><strong><code>B4–B8</code> · Encoder</strong></td>
      <td><M t="X \to M" /> (12 pairs = 24 blocks)</td>
      <td><code>Pre-RMSNorm</code>, 6h Self-Attn, <code>QK-RMSNorm</code>, 2D/1D RoPE, <M t="\Omega" />, Exit <code>RMSNorm</code></td>
      <td>Shift-equivariant in pupil space &amp; frame lag <M t="\Delta t" /></td>
    </tr>
    <tr>
      <td><strong><code>B9–B10</code> · Phase Dec</strong></td>
      <td><M t="M_t \to \hat{\phi}_t \in \mathbb{R}^{256\times 256}" /> (<M t="L = 3" />)</td>
      <td><M t="8 \times 8" /> pupil-tile queries + <M t="\Phi(x, y)" />; <code>Pre/QK/Final RMSNorm</code> + 2D RoPE</td>
      <td><strong>Frame-locked</strong> to instant <M t="t" />; zero outside pupil</td>
    </tr>
    <tr>
      <td><strong><code>B11–B13</code> · PSF Dec</strong></td>
      <td><M t="M \to \widehat{I}(x,y,\lambda) \in \mathbb{R}^{128\times 128}" /> (<M t="L = 1" />)</td>
      <td><M t="(x, y, \lambda)" /> Cross-Attn; <M t="K" />-only <M t="\Phi" />/IDs; <code>Final RMSNorm</code> + <M t="\mathrm{softmax}\times\sigma" /></td>
      <td><strong>Exact frame-order permutation invariance</strong></td>
    </tr>
  </tbody>
</table>

<div v-click class="psfr-takeaway">
  <strong>Transition to Act 3:</strong> Now that every block <code>B1–B13</code> and wire is clear, how do we train this model — organized around four concrete failure modes?
</div>
</div>

<!--
[29:00–30:15] Recap the entire forward pass in one table before moving into Act 3 (Training).
-->

---
clicks: 2
---

# Failure mode 1: naive masking leaks via frozen flow → wind-tube MultiMAE

<FigureSpotlight
  src="./figures/fig10_multimae_wind_tubes.png"
  alt="Wind-tube MultiMAE pretraining"
  :steps="[
    {
      x: 1.8, y: 13.0, w: 45.0, h: 83.5, color: '#b86b35',
      label: '1 · Frozen-Flow Wind-Tube Masking',
      detail: 'Masks illuminated subapertures across $K = \\mathrm{round}(2d / (v_{\\max}\\,\\Delta t))$ consecutive frames so $t \\pm 2\\text{ ms}$ neighbors cannot leak.',
      bullets: ['25% symmetric Dirichlet visible token budget', '15% whole-source dropout forces cross-modal DM $\\leftrightarrow$ spot inference'],
    },
    {
      x: 48.0, y: 13.0, w: 49.5, h: 83.0, color: '#48b0da',
      label: '2 · Temporary Multimodal Decoders',
      detail: 'Shared encoder reconstructs up to 256 hidden $7\\times 7$ $\\operatorname{asinh}$ spots and RMS-normalized 702-mode DM commands.',
      bullets: ['$K$-only 2D Fourier & modality embeddings ($V$ unshifted) + 1D time RoPE', 'Equal source loss weight across spots, DM, and optional aux streams'],
    },
  ]"
>
  <strong>Why wind tubes?</strong> Under Taylor frozen flow, hiding a single <M t="2\text{ ms}" /> frame leaks trivially from <M t="t \pm 2\text{ ms}" />; tube masking forces spatiotemporal and cross-modal inference.
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Bachmann et al. (ECCV 2022, MultiMAE) · He et al. (CVPR 2022, MAE) · Tong et al. (NeurIPS 2022, VideoMAE tube masking) · Taylor (1938)
</div>

<!--
[31:15–32:45] Pop out the left wind-tube grid and right multimodal reconstruction heads.
-->

---

# Live explorer: vary wind speed (25–80 m/s) to see wind tubes resize

<InteractiveWindTubeCalc />

<!--
[32:45–34:00] Drag v_max from 25 to 80 m/s live.
-->

---

# Pretrained encoder transfer &amp; DDP-compatible decoder warmup

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card-spot">
      <h2>1. Validated Transfer (<code>--pretrained-encoder</code>) <span class="psfr-cite">Bachmann et al., 2022</span></h2>
      <ul class="mt-1.5">
        <li><span class="psfr-pill psfr-pill-spot">Kept</span> SHWFS <M t="7 \times 7" /> spot projection, unit-gain Fourier <M t="\Phi" />, DM projection, &amp; slot IDs.</li>
        <li><span class="psfr-pill psfr-pill-global">Kept</span> Shared 24-block encoder &amp; <code>TelemetryAdapter</code> (preserving fitted <code>target_scale</code> buffers bitwise; validating <code>pupil.npy</code> &amp; encoder contract while allowing <code>--frame-chunk</code> overrides).</li>
        <li><span class="psfr-pill psfr-pill-reg">Discarded</span> Temporary MultiMAE readout heads — replaced by fresh Phase (<M t="L=3" />) &amp; PSF (<M t="L=1" />) decoders.</li>
      </ul>
    </div>
    <div class="psfr-card-dm" v-click>
      <h2>2. DDP-Compatible Freeze &amp; Differential Encoder LR</h2>
      <ul class="mt-1.5">
        <li><strong>Static DDP reducer compatibility (<code>--freeze-encoder-epochs</code>):</strong> DDP builds static gradient buckets at init <span class="psfr-cite">Li et al., 2020</span>, so encoder params keep <code>requires_grad = True</code> while clearing <code>.grad = None</code> before clipping &amp; stepping — giving <strong>zero weight, momentum, or weight-decay drift</strong> during decoder warmup.</li>
        <li><strong><code>--encoder-lr-scale</code> (e.g., <M t="0.25\times" />):</strong> splits <code>Muon</code> &amp; <code>AdamW</code> into encoder (<M t="0.25\,\eta" />) vs. decoder (<M t="1.0\,\eta" />) groups after unfreeze.</li>
        <li><strong>Selection caution:</strong> MultiMAE DM/spot MSE does not guarantee better off-axis PSFs — held-out science metrics decide.</li>
      </ul>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Bachmann, Mizrahi, Atanov &amp; Zamir (ECCV 2022, MultiMAE transfer) · Li et al. (VLDB 2020, PyTorch DistributedDataParallel static buckets)
</div>

<!--
[34:00–35:00] Starts with 1 box on entry; click 1 reveals selection caution.
-->

---

# Failure mode 2 (equations): Squared Hellinger + Crop-Flux + Phase MSE

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card">
      <h2>1. Unit-Flux Shape &amp; Squared Hellinger <span class="psfr-cite">Hellinger, 1909</span></h2>
      <p>Normalize predicted and target stamps by their own crop sums (<M t="\epsilon = 10^{-12}" />):</p>

$$
p_{u,v} = \frac{\widehat{I}_{u,v}}{\max(\hat{F},\epsilon)}, \quad q_{u,v} = \frac{I_{u,v}}{\max(F,\epsilon)}
$$

$$
\mathcal{L}_{\text{Hel}}(p, q) = \frac{1}{2}\sum_{u,v}\!\left(\sqrt{p_{u,v}+\epsilon} - \sqrt{q_{u,v}+\epsilon}\right)^2
$$

<p class="mt-1 text-xs text-[#697276]">Bounded in <M t="[0, 1]" />; averaged over queries with positive target flux <M t="F \gt \epsilon" />.</p>
  </div>

  <div class="psfr-card-spot" v-click>
    <h2>2. Why <M t="\sqrt{p}" /> Balances Core &amp; Halo Gradients</h2>
    <p>Compare pixel derivatives and softmax-logit gradients (<M t="p = \operatorname{softmax}(z)" />):</p>

$$
\begin{aligned}
\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial p_{u,v}} &= 2(p_{u,v} - q_{u,v}) \\[3pt]
\frac{\partial \mathcal{L}_{\text{Hel}}}{\partial p_{u,v}} &= \frac{\sqrt{p_{u,v}+\epsilon}-\sqrt{q_{u,v}+\epsilon}}{2\sqrt{p_{u,v}+\epsilon}} \\[3pt]
\frac{\partial \mathcal{L}_{\text{Hel}}}{\partial z_{u,v}} &\propto \sqrt{p_{u,v}}\!\left(\sqrt{p_{u,v}} - \sqrt{q_{u,v}}\right)
\end{aligned}
$$

<p class="mt-1 text-xs text-[#193d51]">At halo pixels (<M t="q \sim 10^{-5}" /> vs. core <M t="10^{-1}" />), MSE suppresses gradients by <M t="\sim 10^4\times" />, whereas Hellinger scales with amplitude <M t="\sqrt{p}" />.</p>
  </div>
</div>

<div v-click class="psfr-takeaway">
<strong>3-term objective:</strong> <M class="ml-1" t="\mathcal{L} = w_\phi\,\mathrm{MSE}_{\text{pupil}}\!\left(\frac{\hat{\phi} - (\phi - \bar{\phi})}{\sigma_\phi}\right) + w_s\,\mathcal{L}_{\text{shape}}(p, q) + w_f\,(\hat{F} - F)^2" /> (<M t="\sigma_\phi" /> fitted in <code>float64</code>; <code>shape=mse</code> uses radial-free <code>float64</code> backward to isolate <M t="\hat{F}" />).
</div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Hellinger (J. Reine Angew. Math. 1909, Squared Hellinger distance) · Barron et al. (2026, log1p spatial softmax)
</div>

<!--
[35:00–36:45] Starts with 1 box (Squared Hellinger definition), then reveals derivative & logit-gradient scaling.
-->

---
clicks: 3
---

# Per-pixel loss share on a real SPECULA J-band PSF: MSE vs. Hellinger

<FigureSpotlight
  src="./figures/fig11_hellinger_vs_mse_loss.png"
  alt="Squared Hellinger vs Intensity MSE per-pixel loss share"
  :steps="[
    {
      x: 1.5, y: 13.5, w: 34.0, h: 71.0, color: '#193d51',
      label: '1 · Core vs. Halo Dynamic Range',
      detail: 'Azimuthal radial profile spans 4+ decades from the $r \\le 6\\text{ px}$ diffraction core down into the wide speckled halo.',
    },
    {
      x: 37.5, y: 13.5, w: 27.8, h: 71.5, color: '#cf7970',
      label: '2 · Per-Pixel MSE Loss Share',
      detail: 'Plots $(p_{u,v} - q_{u,v})^2 / \\mathcal{L}_{\\text{MSE}}$: $95.7\\%$ of the scalar loss sits inside $r \\le 6\\text{ px}$, leaving only $4.3\\%$ across the entire halo.',
    },
    {
      x: 66.5, y: 13.5, w: 32.5, h: 71.5, color: '#2f5d55',
      label: '3 · Per-Pixel Hellinger Share',
      detail: 'Plots $\\tfrac{1}{2}(\\sqrt{p_{u,v}} - \\sqrt{q_{u,v}})^2 / \\mathcal{L}_{\\text{Hel}}$: balances $45.9\\%$ core and $54.1\\%$ halo across the $128\\times 128$ stamp.',
    },
  ]"
>
  <strong>What the 2D maps show:</strong> Each pixel's normalized contribution <M t="\ell_{u,v} / \sum_{u,v} \ell_{u,v}" /> to the scalar shape loss (matching the <M t="\sqrt{p}" /> scaling of the softmax-logit gradient).
</FigureSpotlight>

<!--
[36:45–38:00] Pop out each of the 3 panels on the SPECULA J-band PSF loss-share comparison.
-->

---
clicks: 2
---

# Failure mode 3: naive FFT backprop corrupts phase → detached consistency

<FigureSpotlight
  src="./figures/fig12_fraunhofer_consistency.png"
  alt="Detached Fraunhofer optical consistency"
  :steps="[
    {
      x: 2.0, y: 14.0, w: 69.5, h: 37.5, color: '#48b0da',
      label: '1 · Fraunhofer Optical Forward Path (On-Axis)',
      detail: 'Scales the 100 predicted J-band phase maps by $1250 / \\lambda$, evaluates a $512\\times 512$ 2D FFT on the calibrated pupil, normalizes full-grid unit flux, crops $128\\times 128$, and averages.',
    },
    {
      x: 72.5, y: 21.5, w: 25.8, h: 65.5, color: '#cf7970',
      label: '2 · Default Stop-Gradient & .stable.pt Branching',
      detail: 'Branch from pre-cooldown WSD <code>.stable.pt</code> via <code>--branch-from --consistency-weight 0.1</code>: guides the PSF decoder while detaching gradients from phase.',
    },
  ]"
>
  <strong>Two-step rollout guard:</strong> First verify SPECULA stamps via standalone <code>psfr eval --check-gt-propagation</code>, then branch from <code>.stable.pt</code> (selecting <code>.best.pt</code> by unweighted <M t="V_{\text{ref}}" />).
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Goodman (2005, Introduction to Fourier Optics — Fraunhofer propagation) · Rossi et al. (JATIS 2026, SPECULA calc_psf)
</div>

<!--
[38:00–39:15] Wide pop-out cutout of the Fraunhofer FFT path first, then side pop-out of the Stop-Gradient gate.
-->

---

# Failure mode 4 (mechanics): why ViTs diverge on AdamW &amp; how `Muon` works

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card-dm">
      <h2>1. Why Plain AdamW Diverges on ViTs <span class="psfr-cite">Loshchilov &amp; Hutter, 2019</span></h2>
      <ul>
        <li><code>AdamW</code> scales each weight <em>elementwise</em> by its own coordinate variance (<M t="m_{ij} / \sqrt{v_{ij}}" />), ignoring matrix singular structure.</li>
        <li>In Transformer <M t="Q, K, V" /> and MLP layers, correlated token activations make the momentum matrix <M t="M_t \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}" /> <strong>spectrally skewed</strong> (<M t="\sigma_1 \gg \sigma_2 \gg \dots" />).</li>
        <li>Updates concentrate along a few dominant singular directions, spiking attention logits <span class="psfr-cite">Marambio-Jimenez et al., 2026</span>.</li>
      </ul>
    </div>
    <div class="psfr-card-spot" v-click>
      <h2>2. How <code>Muon</code> Orthogonalizes 2D Updates <span class="psfr-cite">Jordan et al., 2024</span></h2>
      <p>Accumulate Nesterov momentum <M t="M_t = \mu M_{t-1} + G_t" /> (<M t="\mu = 0.95" />) and project onto the nearest <strong>semi-orthogonal matrix</strong> (all singular values <M t="= 1" />):</p>

$$
M_t = U \Sigma V^\top \Rightarrow \mathrm{Ortho}(M_t) = U V^\top = M_t (M_t^\top M_t)^{-1/2}
$$

<ul>
  <li><strong>No SVD needed:</strong> Evaluated in <code>BF16</code> via 5 quintic <strong>Newton–Schulz</strong> matrix-multiply steps <M t="X_{k+1} = a X_k + b X_k(X_k^\top X_k) + c X_k(X_k^\top X_k)^2" />.</li>
  <li><strong>RMS-matched scaling:</strong> Rescales update RMS by <M t="0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}" /> <span class="psfr-cite">Liu et al., 2025</span> so both pools share <M t="\text{lr} = 2\times 10^{-4}" /> and <M t="\text{wd} = 0.05" />.</li>
</ul>
  </div>
</div>

<div v-click class="psfr-takeaway">
<strong>Modular duality <span class="psfr-cite">Bernstein &amp; Newhouse, 2024</span>:</strong> Orthogonalization equalizes subspace rotation rates in hidden RMS-to-RMS 2D matrices, whereas 1D norms, embeddings, and pixel heads require coordinate-wise <code>AdamW</code>.
</div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Loshchilov &amp; Hutter (ICLR 2019, AdamW) · Jordan et al. (2024, Muon) · Bernstein &amp; Newhouse (2024, Modular Duality) · Liu et al. (2025, match_rms_adamw)
</div>

<!--
[39:15–41:00] Introduce why AdamW diverges and how Muon orthogonalizes M_t via Newton-Schulz, then play with the live matrix optimization explorer on the next slide!
-->

---

# Live explorer: `Muon` vs. `AdamW` singular spectrum &amp; coupled loss canyon

<InteractiveMuonExplorer />

<!--
[41:00–42:45] Step k = 0 -> 1 -> 2 -> 3 -> 5 at top-right to watch Newton-Schulz lift all 4 singular values to 1.0! Then drag spectral skew up to 50x and click "Replay optimizer steps" to watch AdamW zig-zag across the steep mode s_1 while stalling on flat mode s_4, whereas Muon glides straight to the yellow star!
-->

---
clicks: 2
---

# Three-way `Muon + 2-group AdamW` split &amp; independent clipping

<FigureSpotlight
  src="./figures/fig13_muon_adamw_partition.png"
  alt="Three-way Muon and 2-group AdamW parameter partition"
  :steps="[
    {
      x: 2.0, y: 12.5, w: 48.5, h: 69.0, color: '#48b0da',
      label: '1 · Module-Typed Input & Encoder Split',
      detail: '24 encoder blocks route hidden 2D Linear weights ($65.5\\%$ of model) to Muon; boundary Linear/Conv2d use AdamW ($\\text{wd}=0.05$); norms, LayerScale, $g_0=1$, biases, & 3D/4D tokens use AdamW ($\\text{wd}=0.0$).',
    },
    {
      x: 50.8, y: 12.5, w: 47.4, h: 69.0, color: '#cf7970',
      label: '2 · Decoders & Independent Per-Pool Clipping',
      detail: 'Phase & PSF cross-attention/MLP 2D weights (including rectangular $192\\to 144$ K/V) use Muon; clipping Muon & AdamW norms separately at $1.0$ isolates PSF halo readout spikes from encoder momentum.',
    },
  ]"
>
  <strong>Why module-typed grouping:</strong> Dimension rules (<code>ndim &lt; 2</code>) would decay <code>[1, 4, D]</code> registers &amp; <code>[1, 1, 12, D]</code> DM key IDs — module ownership keeps all tokens, <code>QK-RMSNorm</code>, and <code>flux.bias</code> at <M t="\text{wd}=0" />.
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Bernstein &amp; Newhouse (2024) · Touvron et al. (ECCV 2022) · Dehghani et al. (ICML 2023) · Darcet et al. (ICLR 2024) · Kimi Team (2025) · Wightman (2025, timm)
</div>

<!--
[42:45–43:45] Explain the upgraded 3-way module-typed parameter split (Muon + AdamW decay + AdamW zero-decay) and why clipping Muon & AdamW Euclidean norms independently prevents PSF pixel-head spikes from stalling encoder momentum.
-->

---

# WSD schedule, `.stable.pt` branching, &amp; canonical <M t="V_{\text{ref}}" /> ruler

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card-spot">
      <h2>1. Default <code>wsd</code> Schedule <span class="psfr-cite">Hägele et al., 2024; Hu et al., 2024</span></h2>
      <p>Cosine schedules couple every step's LR to total horizon (emitting a <code>UserWarning</code>). Closed-loop training defaults to <strong>Warmup–Stable–Decay (<code>wsd</code>)</strong>:</p>

$$
\eta(t) = \begin{cases} \eta_{\max}\frac{t+1}{T_w}, & 5\%\text{ warmup} \\ \eta_{\max}, & 75\%\text{ plateau} \\ \eta_{\min} + (\eta_{\max}-\eta_{\min})(1 - \sqrt{\tau}), & 20\%\text{ cooldown} \end{cases}
$$

<ul class="mt-1">
  <li><strong>Why <M t="1 - \sqrt{\tau}" /> cooldown (<M t="\to 0.1\,\eta_{\max}" />):</strong> prevents late <code>Muon</code> deep-MLP singular concentration <span class="psfr-cite">Southworth et al., 2026</span> while keeping plateau <M t="\tau_{\text{WD}} = 1/(\eta\lambda)" /> stationary <span class="psfr-cite">Kosson et al., 2024</span>.</li>
  <li><strong>Atomic <code>.stable.pt</code>:</strong> saved right before cooldown so <code>--branch-from</code> can test <M t="0.1\times" /> consistency or longer horizons (distinct from strict preemption <code>--resume</code>).</li>
</ul>
    </div>
    <div class="psfr-card-global" v-click>
      <h2>2. Canonical Validation Ruler <M t="V_{\text{ref}}" /></h2>
      <p>Changing loss weights, <code>--psf-shape-loss mse</code>, or <code>--consistency-weight 0.1</code> alters the training scalar — so <code>.best.pt</code> always uses one fixed ruler:</p>

$$
V_{\text{ref}} = \mathcal{L}_{\text{phase}} + \mathcal{L}_{\text{Hel}} + \mathcal{L}_{\text{flux}}
$$

<ul class="mt-1">
  <li><strong>Encode-once stratified panel:</strong> validates every epoch on <code>1</code> on-axis + <code>63</code> radially stratified off-axis fields (<code>128</code> J/K queries, chunked at <code>256</code>).</li>
  <li><strong>Apples-to-apples selection:</strong> branching from <code>.stable.pt</code> into optical consistency never causes a fake jump in validation loss.</li>
</ul>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Hägele et al. (NeurIPS 2024, 1−√t WSD) · Hu et al. (2024, MiniCPM) · Kosson et al. (ICML 2024, τ_WD) · Wen et al. (ICLR 2025, River-Valley WSD) · Southworth et al. (2026)
</div>

<!--
[43:45–44:45] Highlight how WSD + .stable.pt branching and the canonical unweighted V_ref validation sum make multi-stage decoder/consistency experiments clean and comparable.
-->

---

# Data splitting, query sampling, and physical invariants

<div class="psfr-body">
  <div class="grid grid-cols-3 gap-4">
    <div class="psfr-card-spot">
      <h2>1. Realization &amp; Product Isolation</h2>
      <ul class="mt-1.5">
        <li><strong><code>meta.json["run_id"]</code> check:</strong> enforces disjoint <M t="10\text{ s}" /> (<M t="50" />-window) frozen-flow simulations across train &amp; val manifests.</li>
        <li><strong><code>long_psf</code> check:</strong> excludes 5,000-frame cubes in <code>psfr train</code>, <code>--train-manifest</code>, &amp; model <code>psfr eval</code> (avoiding global-attn OOM &amp; baseline shift), while allowing standalone <code>--check-gt-propagation</code>.</li>
      </ul>
    </div>
    <div class="psfr-card-query" v-click>
      <h2>2. Memory-Mapped Field Draws</h2>
      <ul class="mt-1.5">
        <li>Per training visit: <strong>1 on-axis</strong> (<code>field_ids == -1</code>) + <strong>15 random off-axis</strong> fields × 2 bands = 32 queries (<M t="1/16" /> on-axis weight).</li>
        <li><code>mmap_mode="r"</code> slices only those 16 rows (<M t="\sim 2\text{ MB}" /> vs. <M t="134\text{ MB}" /> cube) before GPU transfer.</li>
      </ul>
    </div>
    <div class="psfr-card-dm" v-click>
      <h2>3. Physical, Tail &amp; DDP Invariants</h2>
      <ul class="mt-1.5">
        <li><strong><M t="2\text{ ms}" /> lag check:</strong> <M t="t_{\text{WFS}} - t_{\text{DM}} = 1\text{ step}" /> verifies applied vs. controller commands.</li>
        <li><strong>PSF &amp; piston checks:</strong> enforces nonnegative unit-bounded sums (<M t="\le 1 + 10^{-4}" />); auto-demeans target piston.</li>
        <li><strong>Exact <M t="1 / k_{\text{window}}" /> tail scaling</strong> &amp; sparse-source DDP synchronization.</li>
      </ul>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Rossi et al. (JATIS 2026, SPECULA) · Shah et al. (2025, Multi-sample Muon accumulation) · Li et al. (VLDB 2020, PyTorch DDP)
</div>

<!--
[44:00–45:30] Starts with 1 box on entry; click through Cards 2 and 3.
-->

---

# Ablation philosophy: paired controls, one hypothesis at a time

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card">
      <h2>Strict Experimental Controls</h2>
      <ul class="mt-2">
        <li><strong>Matched everything except the tested factor:</strong> identical atmospheric splits, initial weights, data order, query draws, effective batch, and seeds.</li>
        <li><strong>Two lenses for cost-bearing changes:</strong> compare held-out error at <em>both</em> equal optimizer updates and equal GPU-hours.</li>
        <li><strong>Separate variance sources:</strong> atmospheric realization spread vs. training-seed variation (confirm close pairs across 3 seeds).</li>
      </ul>
    </div>
    <div class="psfr-card-global" v-click>
      <h2>What Constitutes a Promotion?</h2>
      <ul class="mt-2">
        <li>Screen major failures on short pilots, then confirm leading pairs at full budget.</li>
        <li>Beat a <strong>field-wise training-set mean PSF</strong> baseline across every band and FoV zone.</li>
        <li>Reject added complexity whose gain sits inside seed-to-seed noise.</li>
        <li>Keep the <strong>reserved test split untouched</strong> until final selection.</li>
      </ul>
    </div>
  </div>
</div>

<!--
[45:30–46:45] Starts with 1 box on entry; click 1 reveals promotion criteria.
-->

---
clicks: 3
---

# Planned ablations: `Interleaved` vs. <M t="\Omega" />, <M t="2 \times 2" /> DM × capacity, and 5-step ladder

<FigureSpotlight
  src="./figures/fig14_ablation_matrix_funnel.png"
  alt="Planned ablation roadmap"
  :steps="[
    {
      x: 1.8, y: 13.0, w: 48.0, h: 31.8, color: '#9e8ac7',
      label: '1 · Main Encoder Ablation: Interleaved vs. $\\Omega$',
      detail: 'Identical initial weights, splits, & MultiMAE masks; compare held-out phase & PSF error at BOTH equal optimizer updates and equal GPU-hours.',
    },
    {
      x: 1.8, y: 45.5, w: 48.0, h: 48.0, color: '#cf7970',
      label: '2 · Core $2 \\times 2$ Factorial (DM $\\times$ Encoder Dim)',
      detail: '{Real vs. Zeroed DM (all 12 command slots kept intact!)} $\\times$ {Encoder $d = 144$ vs. $192$, with both Decoders fixed at $144$}.',
    },
    {
      x: 50.5, y: 13.0, w: 47.8, h: 80.5, color: '#193d51',
      label: '3 · Five-Step Sequential Decision Ladder',
      detail: '1. Telemetry → 2. Direct DM keys in PSF head → 3. Encoder dim → 4. Loss/Activation/Depth → 5. Top-1 Switch MoE.',
    },
  ]"
>
  <strong>Why zero DM coefficients while keeping the 12 slots?</strong> Removing slots changes token count and FLOPs; zeroing values isolates pure DM measurement information.
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Wang et al. (CVPR 2026, VGGT-Ω) · Zhang et al. (CVPR 2026, D4RT) · Box, Hunter &amp; Hunter (2005, Two-level factorial design) · Fedus et al. (JMLR 2022, Switch MoE)
</div>

<!--
[46:45–48:30] Step through the 3 pop-out cutouts of the ablation roadmap.
-->

---

# Five-step sequential ablation ladder: questions and promotion rules

<div class="psfr-body">
<table>
  <thead>
    <tr><th>Step</th><th>Paired Comparison</th><th>Core Question Answered</th><th>Promotion Criterion</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>1</strong></td>
      <td><strong>Telemetry (<M t="d = 144" />):</strong> <code>--command-mode {real, zero}</code> (all 12 slots intact)</td>
      <td>Do applied DM commands improve phase RMS, J/K wing <code>dex</code> / zone Hellinger / MTF, or both?</td>
      <td>Retain streams that beat multi-seed noise on independent <code>run_id</code>s</td>
    </tr>
    <tr>
      <td><strong>2</strong></td>
      <td><strong>PSF Fusion (<M t="d = 144" />):</strong> Default vs. <code>--no-psf-commands</code> (drops <M t="1{,}200" /> DM keys)</td>
      <td>Does direct PSF access to 12 DM keys/frame earn its cost beyond spot-fused memory?</td>
      <td>Keep direct DM keys only if held-out PSF wing/FoV gains justify cost</td>
    </tr>
    <tr>
      <td><strong>3</strong></td>
      <td><strong>Early Capacity Check:</strong> Repeat top pair at <code>--dim 192 --decoder-dim 144</code></td>
      <td>Does richer shared telemetry memory alter the DM telemetry conclusion?</td>
      <td>Promote <M t="192" /> only if gains justify GPU-hours; carry both if interaction flips</td>
    </tr>
    <tr>
      <td><strong>4</strong></td>
      <td><strong>Loss, Activation &amp; Depth:</strong> <code>--psf-shape-loss {hellinger, mse}</code> · GELU/SiLU · <M t="L \in \{1, 2\}" /></td>
      <td>Which objective and readout depth optimize physical 3-regime PSF metrics?</td>
      <td>Select via canonical <M t="V_{\text{ref}}" /> &amp; physical wing/MTF metrics</td>
    </tr>
    <tr>
      <td><strong>5</strong></td>
      <td><strong>Sparse Experts (MoE):</strong> Top-1 Switch MoE encoder FFN <span class="psfr-cite">Fedus et al., 2022</span></td>
      <td>Can sparse capacity beat the dense baseline at matched active compute?</td>
      <td>Require wins at matched active compute + balanced expert routing</td>
    </tr>
  </tbody>
</table>

<div v-click class="psfr-takeaway">
  <strong>Two-factor efficiency:</strong> Completing the <M t="\{\text{Real}, \text{Zero DM}\} \times \{144, 192\}" /> matrix requires only two additional runs once Step 1 is trained.
</div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Box, Hunter &amp; Hunter (2005, Factorial design) · Elfwing et al. (2018, SiLU) · Fedus, Zoph &amp; Shazeer (JMLR 2022, Switch Transformers)
</div>

<!--
[48:30–50:00] Five-step decision table.
-->

---

# Live explorer: inspect SPECULA J &amp; K PSFs across the <M t="21^{\prime\prime}" /> FoV

<InteractiveFovExplorer />

<div class="psfr-caption mt-1.5">
<strong>Interactive demo:</strong> Click field points on the <M t="21^{\prime\prime} \times 21^{\prime\prime}" /> map and toggle <strong>J (1250 nm)</strong> vs. <strong>K (2200 nm)</strong> — motivating separate reporting across <code>on_axis</code>, <code>inner_field</code> (<M t="\le 7.5^{\prime\prime}" />), and <code>outer_field</code> (<M t="\gt 7.5^{\prime\prime}" />).
</div>

<!--
[50:00–52:00] Live 21-arcsec FoV PSF explorer.
-->

---
clicks: 2
---

# Regional evaluation across all 1,025 fields (`2,050` J &amp; K queries)

<FigureSpotlight
  src="./figures/fig15_fov_evaluation_regions.png"
  alt="Wide-field evaluation across 21-arcsec FoV"
  :steps="[
    {
      x: 1.5, y: 12.5, w: 41.5, h: 83.5, color: '#8a6d1b',
      label: '1 · Disaggregated FoV Zones & Chunked Eval',
      detail: '<code>psfr eval</code> encodes each exposure once, decodes phase once, and chunk-decodes all $2{,}050$ J/K queries (<code>--query-chunk 256</code>) across <code>on_axis</code>, <code>inner_field</code> ($\\le 7.5^{\\prime\\prime}$), <code>outer_field</code> ($> 7.5^{\\prime\\prime}$), and per-<code>run_id</code> dispersion.',
    },
    {
      x: 44.0, y: 12.5, w: 54.0, h: 83.5, color: '#cf7970',
      label: '2 · 3-Regime Wing & Super-Nyquist Suite',
      detail: 'Omits core-dominated encircled energy in favor of <code>core</code> ($\\le 2.44\\,\\lambda/D$), <code>ao_control</code> ($\\le 16\\,\\lambda/D$), and <code>super_nyquist_wings</code> ($> 16\\,\\lambda/D$) radial <code>dex</code>, 2D zone Hellinger, inscribed wing $(e_1, e_2, R^2)$, and radial MTF.',
    },
  ]"
>
  <strong>Selection benchmark:</strong> Score every checkpoint alongside the streamed <code>--train-manifest</code> field-wise mean-PSF baseline (<code>float64</code>), holding <code>test.csv</code> untouched until final selection.
</FigureSpotlight>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Beltramo-Martin et al. (SPIE 2020, Wide-field PSF-R metrics) · Jolissaint (JEOS-RP 2010, AO PSF spatial-frequency regimes)
</div>

<!--
[51:30–52:45] Regional evaluation protocol across all 1,025 J and K fields (2,050 queries).
-->

---

# Why encircled energy is omitted: 3-regime wing &amp; super-Nyquist PSF suite

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card-spot">
      <h2>1. Spatial-Frequency Regimes <span class="psfr-cite">Jolissaint, 2010</span></h2>
      <p>Cumulative encircled energy is core-dominated and hides fitting-error wings. On Subaru (<M t="32\times 32" /> SHWFS, <M t="0.5\,\lambda/D\text{/px}" />), SHWFS Nyquist <M t="1/(2d) = 16/D" /> maps to <strong><M t="r = 16\,\lambda/D" /> (<M t="32\text{ px}" />)</strong> in both J &amp; K:</p>
      <ul class="mt-1">
        <li><strong><code>core</code> (<M t="\le 2.44\,\lambda/D" />) · <code>ao_control</code> (<M t="2.44\text{–}16\,\lambda/D" />) · <code>super_nyquist_wings</code> (<M t="\gt 16\,\lambda/D" />):</strong> scored via 1D annular <M t="|\Delta\log_{10}\bar{I}(r_k)|" /> (<code>dex</code>).</li>
        <li><strong>2D zone Hellinger (<M t="H_{\text{core}}^2 + H_{\text{ao}}^2 + H_{\text{wings}}^2 = H^2" />):</strong> catches spider spikes, wind butterflies, &amp; anisoplanatism canceled by azimuthal means.</li>
        <li><strong>Radial MTF (<M t="\tilde{u} \in (0, 1]" />):</strong> passband relative error + <M t="\tilde{u} \gt 1" /> cutoff check (vs. <M t="\sim 10^{-4}" /> <code>512 → 128</code> crop-edge floor).</li>
      </ul>
    </div>
    <div class="psfr-card-dm" v-click>
      <h2>2. Unbiased Quadrupoles: Inscribed Wing <M t="(e_1, e_2, R^2)" /></h2>
      <p>Measuring outer-wing elongation on a finite <M t="128\times 128" /> square stamp requires avoiding three geometric biases:</p>
      <ul class="mt-1">
        <li><strong>Square <M t="45^\circ" /> corners &amp; <M t="-64" /> Nyquist border</strong> inject artificial axis-aligned quadrupole moments into unwindowed <M t="r \gt 2.44\,\lambda/D" /> masks.</li>
        <li><strong>Border truncation &amp; centroid offsets</strong> shift unweighted centroids and alter outer aperture radius <M t="R_{\text{wing}}^2" /> between prediction and truth.</li>
        <li><strong>Windowed estimator <span class="psfr-cite">Bernstein &amp; Jarvis, 2002; Hirata &amp; Seljak, 2003</span>:</strong> iteratively refines core-Gaussian centroids (<M t="\sigma = 2.44\,\lambda/D" />) and evaluates wing <M t="(e_1, e_2, R^2)" /> inside a <strong>shared per-pair symmetric inscribed circle</strong> (<M t="2.44 \lt r_{\lambda/D} \lt r_{\max,\text{inscribed}}" />).</li>
      </ul>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Jolissaint (JEOS-RP 2010, Analytical AO PSF control/halo cutoff) · Bernstein &amp; Jarvis (AJ 2002) · Hirata &amp; Seljak (MNRAS 2003, Adaptive Gaussian &amp; circular moments)
</div>

<!--
[52:45–54:00] Explain the physics of the 32x32 SHWFS Nyquist boundary at 16 lambda/D = 32 px and the adaptive-centroid inscribed-circle wing quadrupole estimator.
-->

---

# Summary &amp; open discussion for the AO team

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card-spot">
      <h2>Three Core Takeaways</h2>
      <ul class="mt-2">
        <li><strong>Physics-aligned architecture:</strong> encode one 0.2 s closed-loop exposure once; decode frame-locked phase and frame-order-invariant wide-field PSFs.</li>
        <li><strong>Physics-conditioned training:</strong> wind-tube MultiMAE + DDP-compatible transfer; Hellinger + crop-flux + WSD <code>.stable.pt</code> Fraunhofer branching; 3-way <code>Muon + 2-group AdamW</code> with independent clipping &amp; canonical <M t="V_{\text{ref}}" />.</li>
        <li><strong>Controlled ablations &amp; 3-regime eval:</strong> paired runs scored across core, AO-control (<M t="\le 16\,\lambda/D" />), and super-Nyquist seeing wings (<M t="\gt 16\,\lambda/D" />).</li>
      </ul>
    </div>
    <div class="psfr-card-query" v-click>
      <h2>Questions for the Team</h2>
      <ul class="mt-2">
        <li><strong>Auxiliary telemetry:</strong> Which extra instrument streams (focal-plane tip/tilt, vibration, or profiling telemetry) should we test first via <code>TelemetryAdapter</code>?</li>
        <li><strong>Operating regimes:</strong> Which seeing, guide-star magnitude, wind profiles, or outer-field corners matter most for science readiness?</li>
        <li><strong>Physical stress tests:</strong> What non-idealities (NCPA, pupil misregistration, wind-speed mismatch) should enter held-out validation splits?</li>
      </ul>
    </div>
  </div>

  <div class="psfr-caption text-right">
  Quantitative compute scaling, block internals, numerical precision, Fraunhofer invariants, optimizer schedule, cluster sizing, &amp; full bibliography follow in <strong>Backup Slides B1–B8</strong>.
  </div>
</div>

<!--
[53:30–60:00] Open floor discussion; jump to Backup Slides B1–B8 for quantitative engineering deep-dives and references.
-->

---
layout: section
---

# Backup Slides (B1–B8)

<p class="text-base text-[#193d51] mt-2">
Quantitative Compute Scaling · Block Internals · Numerical Precision · Optical Invariants · Optimizer Schedule · Cluster Sizing · Selected References
</p>

---

# B1 · Attention compute and memory scaling (`Interleaved` vs. <M t="\Omega" /> &amp; <M t="d = 144" /> vs. <M t="192" />)

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card">
      <h2>100-Frame Exposure Token Wall</h2>
      <ul>
        <li>Per supervised frame: <M t="A + 16" /> encoder tokens (<M t="A = 788" /> on Subaru <M t="256\times 256" /> pupil → <code>804</code> tokens/frame; all-illuminated upper bound <code>1,040</code>).</li>
        <li>Full-exposure upper bound: <strong>104,000 global tokens</strong> → <strong>10.816 billion</strong> query–key pairs per head per global block.</li>
        <li>Explicit <code>BF16</code> score array (6 heads) would need <strong>~121 GiB</strong> before gradients — <strong>fused SDPA</strong> avoids materializing it, though arithmetic stays quadratic.</li>
        <li>In <M t="\Omega" /> stages (<code>2, 6, 10</code>): only <strong>400 register tokens</strong> attend across 100 frames (peak memory is still governed by the 9 full global blocks).</li>
      </ul>
    </div>
    <div class="psfr-card-spot" v-click>
      <h2>Encoder Capacity Check (<M t="d = 144 \to 192" />)</h2>
      <table>
        <thead>
          <tr><th>Variant</th><th>Enc / Dec</th><th>Memory &amp; Compute</th></tr>
        </thead>
        <tbody>
          <tr>
            <td>Baseline</td>
            <td><code>144 / 144</code></td>
            <td><M t="1.00\times" /> features · <M t="1.00\times" /> dense MACs</td>
          </tr>
          <tr>
            <td>Encoder widening</td>
            <td><code>192 / 144</code></td>
            <td><M t="+33\%" /> stored features · <M t="\approx 1.78\times" /> dense MACs in encoder; decoders stay <code>144</code></td>
          </tr>
          <tr>
            <td>Uniform widening</td>
            <td><code>192 / 192</code></td>
            <td>Also widens linear readout mapping to all <code>16,384</code> PSF pixel logits</td>
          </tr>
        </tbody>
      </table>
      <p class="psfr-caption mt-2"><code>192 / 144</code> uses rectangular <code>[144, 192]</code> <code>Muon</code> K/V in <code>AsymmetricPhaseCrossBlock</code> &amp; <code>PSFCrossAttention</code>; <code>psfr eval</code> chunks <code>2,050</code> queries by <code>--query-chunk 256</code>.</p>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Dao et al. (NeurIPS 2022, FlashAttention IO-aware fused SDPA) · Marambio-Jimenez et al. (SPIE 2026) · Zhang et al. (CVPR 2026, D4RT)
</div>

---

# B2 · Inside a Dense ViT block &amp; uniform initialization invariants

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card">
      <h2>Block Architecture (Encoder &amp; Both Decoders)</h2>
      <ul>
        <li><strong>Pre-normalization:</strong> <code>Pre-RMSNorm</code> on queries and memory keys/values before attention and before the <M t="4\times" /> GELU MLP.</li>
        <li><strong>Attention stabilization:</strong> Per-head <code>QK-RMSNorm</code> prior to rotary embedding / scaled dot-product attention.</li>
        <li><strong>Residual gating:</strong> <code>LayerScale</code> initialized uniformly to <M t="10^{-4}" /> across all <M t="2 \times 12 = 24" /> encoder blocks and decoder blocks (no mid-stack normalization between pairs 6 and 7).</li>
        <li><strong>Symmetric exit norm:</strong> Final <M t="\mathrm{RMSNorm}(d)" /> applied symmetrically to subaperture, DM command, and auxiliary context tokens under both <code>Interleaved</code> and <M t="\Omega" /> schedules.</li>
      </ul>
    </div>
    <div class="psfr-card-global" v-click>
      <h2>Step-0 Conditioning &amp; Weight Init</h2>
      <ul>
        <li><strong>Linear layers:</strong> Truncated normal (<M t="\sigma = 0.02" />) weights with exact zero biases (<M t="\text{atol} = 0" />) across projections, blocks, and heads.</li>
        <li><strong>Unit spatial Fourier gain:</strong> Initial gain <M t="g_0 = 1.0" /> on encoder spots, pupil-tile queries, PSF key embeddings, and MultiMAE spot queries — ensuring <M t="\mathcal{O}(1)" /> spatial identity into time-only cross-frame stages from update 0.</li>
        <li><strong>Modality &amp; slot IDs:</strong> Spot, DM slot, and auxiliary modality embeddings initialized from truncated normal (<M t="\sigma = 0.02" />).</li>
        <li><strong>Identical state dict:</strong> <code>Interleaved</code> and <M t="\Omega" /> load the exact same initial weights.</li>
      </ul>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Zhang &amp; Sennrich (NeurIPS 2019) · Dehghani et al. (ICML 2023) · Touvron et al. (ICCV 2021, LayerScale) · Tancik et al. (NeurIPS 2020)
</div>

---

# B3 · Mixed precision &amp; `log1p`-safe FP32 PSF softmax stability

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card">
      <h2>Mixed-Precision Allocation</h2>
      <table>
        <thead>
          <tr><th>Computation</th><th>Precision</th></tr>
        </thead>
        <tbody>
          <tr><td>Master weights &amp; optimizer states</td><td><code>FP32</code></td></tr>
          <tr><td>Forward / backward transformer matmuls</td><td><code>BF16</code> autocast (CUDA &amp; validated MPS)</td></tr>
          <tr><td>Spatial PSF softmax &amp; all loss reductions</td><td><M t="\ge\text{FP32}" /> (<code>float64</code> eval &amp; unit-sum MSE bwd)</td></tr>
          <tr><td>On-axis Fraunhofer <M t="512 \times 512" /> 2D FFT</td><td><code>complex64</code> (<code>FP32</code>)</td></tr>
        </tbody>
      </table>
      <p class="psfr-caption mt-2"><code>_UnitSumNormalize</code> uses radial-free <code>float64</code> backward so <code>shape_loss="mse"</code> leaks zero gradient into <code>flux_logit</code>.</p>
    </div>
    <div class="psfr-card-dm" v-click>
      <h2>Fixing Peak-Pixel Gradient Underflow</h2>
      <p class="mb-1.5">At diffraction-limited Strehl, one pixel holds a large share of flux; standard softmax can round <M t="p_{\max} \to 1" /> in <code>FP32</code> and zero out its own gradient.</p>

$$
\begin{aligned}
\log Z &= \mathrm{log1p}\!\left(\sum_{j \ne j^*} e^{\,z_j - z_{j^*}}\right) \\
p_i &= \exp\!\big((z_i - z_{j^*}) - \log Z\big)
\end{aligned}
$$

<ul class="mt-1.5">
  <li>Exact same distribution in real arithmetic, evaluated in <M t="\ge\text{FP32}" />.</li>
  <li>Verified against <code>float64</code> derivatives at contrast <M t="[0, -20]" /> (<M t="\sim 2 \times 10^{-9}" />) within <M t="\text{rtol} = 10^{-5}" />.</li>
</ul>
  </div>
</div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Barron, Gnanapragasam &amp; Tschannen (2026, A Fix for Softmax and Cross-Entropy, arXiv:2610.31642)
</div>

---

# B4 · Fraunhofer on-axis propagation verification invariants

<div class="psfr-body">
  <p>Before branching <code>--consistency-weight 0.1</code> from <code>.stable.pt</code>, run standalone <code>psfr eval val.csv --check-gt-propagation</code>; the optical propagator (<M t="512 \times 512" /> FFT, <code>fftshift</code>, full-grid unit-flux normalization, central <code>[192:320, 192:320]</code> crop, <M t="T" />-frame mean) passes six analytical tests:</p>

  <div class="grid grid-cols-2 gap-3">
    <div class="psfr-card">
      <ul>
        <li><strong>Parseval pinhole conservation:</strong> single illuminated pixel yields uniform intensity <M t="1 / 512^2" /> everywhere and crop flux <M t="128^2 / 512^2 = 1/16" /> (<M t="\text{atol} = 10^{-7}" />).</li>
        <li><strong>Piston &amp; wavelength scaling:</strong> arbitrary per-frame constant piston leaves intensity invariant; <M t="(\phi_J, 2200\text{ nm})" /> matches <M t="(\phi_J \cdot \tfrac{1250}{2200}, 1250\text{ nm})" /> within <M t="\text{atol} = 10^{-6}" />.</li>
        <li><strong>Fail-fast pupil validation:</strong> rejects non-2D, non-finite, negative, or all-zero pupils before FFT normalization.</li>
      </ul>
    </div>
    <div class="psfr-card-spot" v-click>
      <ul>
        <li><strong>Flat circular / annular Airy limit:</strong> peak at center <M t="(64, 64)" /> equals <M t="(\sum A)^2 / (512^2 \sum A^2)" /> (<M t="\text{rtol} = 10^{-6}" />) with first dark ring at <M t="r \approx 2.44\text{ px}" />.</li>
        <li><strong>Signed tip/tilt displacement:</strong> <M t="+4" /> cycles across <M t="x" /> or <M t="y" /> shifts peak by <M t="+8.0\text{ px}" /> at <M t="1250\text{ nm}" /> and <M t="+4.545\text{ px}" /> at <M t="2200\text{ nm}" /> without sign flip or transpose.</li>
        <li><strong>Maréchal Strehl check:</strong> zero-mean RMS <M t="\sigma_\phi = 0.15\text{ rad}" /> matches <M t="\exp(-\sigma_\phi^2) \approx 0.97775" /> within <M t="\text{atol} = 2\times 10^{-3}" />.</li>
      </ul>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Goodman (2005, Introduction to Fourier Optics) · Maréchal (Rev. Opt. 1947, Coherent Strehl ratio approximation)
</div>

---

# B5 · 3-way `Muon + AdamW`, `wsd` schedule, &amp; DDP batch accounting

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card">
      <h2>Optimizer Split, Schedule &amp; Clipping</h2>
      <table>
        <thead>
          <tr><th>Setting</th><th>Current Implementation</th></tr>
        </thead>
        <tbody>
          <tr><td><code>Muon</code> (<M t="65.5\%" />)</td><td>Hidden 2D <code>Linear</code> weights in encoder, phase, PSF, &amp; MultiMAE cross blocks; <M t="\text{lr} = 2\times 10^{-4}" />, <M t="\mu = 0.95" /> (Nesterov), <M t="\text{wd} = 0.05" />, <code>match_rms_adamw</code></td></tr>
          <tr><td><code>AdamW</code> (2 groups)</td><td><M t="\beta = (0.9, 0.95)" />: <strong>decay</strong> (<M t="\text{wd} = 0.05" />) on boundary <code>Linear/Conv2d</code>; <strong>no_decay</strong> (<M t="\text{wd} = 0" />) on <code>RMSNorm</code>, <code>LayerScale</code>, <code>pos_gain</code>, biases, &amp; 3D/4D tokens</td></tr>
          <tr><td>Default <code>wsd</code></td><td><M t="5\%" /> warmup → <M t="75\%" /> plateau → <M t="20\%" /> <M t="(1 - \sqrt{\tau})" /> cooldown to <M t="2\times 10^{-5}" /> + <code>.stable.pt</code> (<code>cosine</code> warns)</td></tr>
          <tr><td>Per-pool clip</td><td><code>clip_psfr_grad_norms(1.0)</code> clips <code>Muon</code> &amp; <code>AdamW</code> <strong>independently</strong> (<code>error_if_nonfinite=True</code>)</td></tr>
        </tbody>
      </table>
    </div>
    <div class="psfr-card-omega" v-click>
      <h2>Effective Batch, Transfer &amp; Branching</h2>
      <ul>
        <li><strong>Effective batch = 16 exposures/update:</strong> <code>--grad-accum ceil(16 / world_size)</code> with exact <M t="1 / k_{\text{window}}" /> scaling on partial epoch tails &amp; <code>no_sync()</code> on intermediate microsteps.</li>
        <li><strong>Transfer &amp; DDP freeze:</strong> <code>--pretrained-encoder</code> supports <code>--encoder-lr-scale</code> (e.g. <M t="0.25\times" />) and DDP-compatible <code>--freeze-encoder-epochs</code> (clearing encoder <code>.grad = None</code>).</li>
        <li><strong>Pilot → Long horizon via WSD:</strong> cool a <code>2,500</code>-update pilot while branching its pre-cooldown <code>.stable.pt</code> snapshot cleanly to up to <code>60</code> passes (retaining <code>.best.pt</code> via <M t="V_{\text{ref}}" />).</li>
      </ul>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Jordan et al. (2024) · Loshchilov &amp; Hutter (2019) · Liu et al. (2025) · Shah et al. (2025) · Hägele et al. (2024) · Southworth et al. (2026)
</div>

---

# B6 · Unified `psfr` CLI, `--frame-chunk` sweep, &amp; epoch checkpoints

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card">
      <h2>Unified CLI &amp; <code>--frame-chunk</code> Sweep</h2>
      <p class="mb-1">Profile &amp; train via <code>python -m ultimate_project psfr {profile, pretrain, train, eval}</code>:</p>
      <ul>
        <li><strong>What <code>--frame-chunk</code> batches:</strong> all 12 frame-local encoder blocks, <code>OnAxisPhaseDecoder</code> (<M t="L=3" />), and <M t="512\times 512" /> Fraunhofer FFTs (global &amp; PSF attention always span full exposure).</li>
        <li><strong>Sweep divisors of 100 (<code>4, 10, 20, 25, 50, 100</code>):</strong> default <code>4</code> launches 300 tiny chunks/exposure; larger chunks fuse GEMMs/SDPA/cuFFT (<code>pretrain</code> admits <code>50–100</code> with ~25% spots &amp; no phase head; keep <code>15–20%</code> VRAM headroom).</li>
        <li><strong>Cross-stage freedom:</strong> <code>frame_chunk</code> is ignored in mismatch checks across <code>--pretrained-encoder</code>, <code>--branch-from</code>, <code>--resume</code>, &amp; <code>psfr eval</code>:</li>
      </ul>

$$
\text{GPU-hours} \approx \frac{N_{\text{exp}} \cdot E_{\text{passes}}}{3600 \cdot \text{exposures/sec}} + t_{\text{val}} + t_{\text{ckpt}}
$$

</div>
  <div class="psfr-card-spot" v-click>
      <h2>Partition Guide &amp; Epoch Checkpoints</h2>
      <table>
        <thead>
          <tr><th>Partition</th><th>Intended Role</th></tr>
        </thead>
        <tbody>
          <tr><td><code>any-1gpu</code> (≤ 2 d)</td><td><code>--frame-chunk</code> sweep &amp; 40 GB 1-GPU runs</td></tr>
          <tr><td><code>ga40/ga80-1gpu</code> (≤ 7 d)</td><td>Longer pilots or first 80 GB comparisons</td></tr>
          <tr><td><code>ga40/ga80-2gpu/4gpu</code></td><td>Measured DDP scaling after 1-GPU fit</td></tr>
          <tr><td><code>dgx-full</code> (8 GPUs, 1 d)</td><td>Production DDP runs (size epochs to fit 1 d)</td></tr>
        </tbody>
      </table>
      <p class="psfr-caption mt-2">Atomic checkpoints save at <strong>epoch boundaries</strong> (plus pre-cooldown <code>.stable.pt</code> and <code>.best.pt</code>): <code>--resume</code> enforces strict in-place recovery; <code>--branch-from</code> forks new horizons or losses.</p>
    </div>
  </div>
</div>

<div class="psfr-foot-refs">
  <strong>Refs:</strong> Dao et al. (NeurIPS 2022, Fused SDPA) · Li et al. (VLDB 2020, PyTorch DistributedDataParallel)
</div>

---

# B7 · Selected references (1/2): AO physics &amp; Transformer architecture

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card">
      <h2>Adaptive Optics, PSF-R &amp; Evaluation</h2>
      <ul class="psfr-ref-list">
        <li><strong>Taylor (1938)</strong>, <em>Proc. R. Soc. A</em> 164 — Frozen-flow turbulence advection.</li>
        <li><strong>Maréchal (1947)</strong>, <em>Rev. Opt.</em> 26; <strong>Goodman (2005)</strong> — Coherent Strehl &amp; Fraunhofer optics.</li>
        <li><strong>Fried (1982)</strong>, <em>JOSA</em> 72; <strong>Britton (2006)</strong>, <em>PASP</em> 118 — Angular anisoplanatism &amp; off-axis AO PSFs.</li>
        <li><strong>Véran, Rigaut, Maître &amp; Rouan (1997)</strong>, <em>JOSA A</em> 14 — Control-loop telemetry PSF-R.</li>
        <li><strong>Lupton, Gunn &amp; Szalay (1999)</strong>, <em>AJ</em> 118 — Inverse hyperbolic sine (<code>asinh</code>) flux scaling.</li>
        <li><strong>Bernstein &amp; Jarvis (2002)</strong>, <em>AJ</em> 123; <strong>Hirata &amp; Seljak (2003)</strong>, <em>MNRAS</em> 343 — Adaptive Gaussian &amp; circular-aperture quadrupole moments.</li>
        <li><strong>Jolissaint (2010)</strong>, <em>JEOS-RP</em> 5 — Analytical AO control vs. super-Nyquist seeing wings.</li>
        <li><strong>Beltramo-Martin et al. (2020)</strong>, <em>SPIE</em> 11448 — Review of AO PSF-R &amp; post-processing.</li>
        <li><strong>Rossi, Puglisi &amp; Agapito (2026)</strong>, <em>JATIS</em> 12, 019001 — SPECULA end-to-end AO simulator.</li>
        <li><strong>Marambio-Jimenez et al. (SPIE 2026)</strong>, <code>arXiv:2611.29991</code> — Single-frame SHWFS <code>denseViT5</code>.</li>
      </ul>
    </div>
    <div class="psfr-card-spot">
      <h2>Transformers, Conditioning &amp; Decoders</h2>
      <ul class="psfr-ref-list">
        <li><strong>Vaswani et al. (NeurIPS 2017)</strong> — Self-, cross-, and multi-head scaled dot-product attention.</li>
        <li><strong>Hendrycks &amp; Gimpel (2016)</strong>; <strong>Elfwing et al. (2018)</strong> — GELU &amp; SiLU FFN activations.</li>
        <li><strong>Zaheer et al. (NeurIPS 2017)</strong> — Deep Sets &amp; permutation-invariant aggregation.</li>
        <li><strong>Zhang &amp; Sennrich (NeurIPS 2019)</strong>; <strong>Xiong et al. (ICML 2020)</strong> — <code>RMSNorm</code> &amp; Pre-Norm.</li>
        <li><strong>Tancik et al. (NeurIPS 2020)</strong> — Fourier feature coordinate lifting &amp; spectral bias.</li>
        <li><strong>Dosovitskiy et al. (ICLR 2021)</strong> — Vision Transformer (ViT) patch tokenization.</li>
        <li><strong>Touvron et al. (ICCV 2021; ECCV 2022)</strong> — CaiT <code>LayerScale</code> &amp; DeiT III <code>no_weight_decay</code>.</li>
        <li><strong>Dao et al. (NeurIPS 2022)</strong> — FlashAttention IO-aware fused SDPA.</li>
        <li><strong>Dehghani et al. (ICML 2023)</strong> — ViT-22B per-head <code>QK-Norm</code> conditioning.</li>
        <li><strong>Darcet et al. (ICLR 2024)</strong> — Vision Transformers Need Registers.</li>
        <li><strong>Su et al. (2024)</strong>, RoFormer; <strong>Heo et al. (ECCV 2024)</strong> — 1D &amp; 2D axial RoPE.</li>
        <li><strong>Wang et al. (CVPR 2025; CVPR 2026)</strong> — VGGT &amp; VGGT-<M t="\Omega" /> register exchange.</li>
        <li><strong>Zhang et al. (CVPR 2026)</strong>, <code>arXiv:2512.08924</code> — D4RT encode-once query decoder.</li>
      </ul>
    </div>
  </div>
</div>

---

# B8 · Selected references (2/2): pretraining, losses, `Muon + AdamW` &amp; WSD

<div class="psfr-body">
  <div class="grid grid-cols-2 gap-4">
    <div class="psfr-card-global">
      <h2>Pretraining, Objectives, Precision &amp; Ablations</h2>
      <ul class="psfr-ref-list">
        <li><strong>Hellinger (1909)</strong>, <em>J. Reine Angew. Math.</em> 136 — Squared Hellinger distance.</li>
        <li><strong>Box, Hunter &amp; Hunter (2005)</strong> — Statistics for Experimenters (<M t="2\times 2" /> factorial design).</li>
        <li><strong>Li et al. (VLDB 2020)</strong>, <code>arXiv:2006.15704</code> — PyTorch DistributedDataParallel reducer buckets.</li>
        <li><strong>He et al. (CVPR 2022)</strong>, MAE; <strong>Tong et al. (NeurIPS 2022)</strong>, VideoMAE spatiotemporal tubes.</li>
        <li><strong>Bachmann, Mizrahi, Atanov &amp; Zamir (ECCV 2022)</strong>, <code>arXiv:2204.01678</code> — MultiMAE Dirichlet multimodal masked pretraining.</li>
        <li><strong>Fedus, Zoph &amp; Shazeer (JMLR 2022)</strong> — Switch Transformers (Top-1 sparse MoE).</li>
        <li><strong>Barron, Gnanapragasam &amp; Tschannen (2026)</strong>, <code>arXiv:2610.31642</code> — <code>log1p</code>-shifted softmax gradient preservation at high contrast.</li>
      </ul>
    </div>
    <div class="psfr-card-dm">
      <h2>Hybrid Optimization &amp; WSD Ledger (<code>[R1–R14]</code>)</h2>
      <ul class="psfr-ref-list">
        <li><strong>Loshchilov &amp; Hutter (ICLR 2019)</strong> <code>[R6]</code> — Decoupled weight decay in <code>AdamW</code>.</li>
        <li><strong>Wightman (2019–2025)</strong> <code>[R10]</code> — <code>timm</code> ViT <code>decay</code> / <code>no_decay</code> parameter grouping.</li>
        <li><strong>Jordan et al. (2024)</strong> <code>[R1]</code> — <code>Muon</code> Nesterov + 5-step quintic Newton–Schulz on 2D layers.</li>
        <li><strong>Bernstein &amp; Newhouse (2024)</strong> <code>[R2]</code>, <code>arXiv:2409.20325, 2410.21265</code> — Operator-norm &amp; modular duality.</li>
        <li><strong>Kosson, Messmer &amp; Jaggi (ICML 2024)</strong> <code>[R11]</code> — Rotational equilibrium &amp; <M t="\tau_{\text{WD}} = 1/(\eta\lambda)" />.</li>
        <li><strong>Hägele et al. (NeurIPS 2024)</strong>; <strong>Hu et al. (2024, MiniCPM)</strong> <code>[R12]</code> — WSD, <M t="(1 - \sqrt{\tau})" /> cooldown &amp; <code>.stable.pt</code> branching.</li>
        <li><strong>Liu et al. (2025)</strong> <code>[R4]</code>, <code>arXiv:2502.16982</code> — Decoupled WD &amp; <code>match_rms_adamw</code> scaling.</li>
        <li><strong>Shah et al. (2025)</strong> <code>[R3]</code>, <code>arXiv:2505.02222</code> — Critical batch scaling &amp; <M t="\beta_2 = 0.95" />.</li>
        <li><strong>Wen et al. (ICLR 2025)</strong> <code>[R13]</code>, <code>arXiv:2410.05192</code> — River-valley WSD landscape analysis.</li>
        <li><strong>Kimi Team (2025)</strong> <code>[R5]</code>, <code>arXiv:2507.20534</code> — Attention-logit drift &amp; zero-decay <code>QK-RMSNorm</code>.</li>
        <li><strong>Southworth et al. (2026)</strong> <code>[R14]</code>, <code>arXiv:2605.24770</code> — ViT-<code>Muon</code> gradient spectra &amp; decay.</li>
      </ul>
    </div>
  </div>
</div>
