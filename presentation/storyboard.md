# 60-Minute AO Team Seminar Storyboard — PSF-Reconstruction Transformer

- **Audience:** Technical AO team (familiar with linear/MAP AO control, Fourier optics, and basic MLPs/CNNs/U-Nets; seeking first-principles intuition for Transformers, RoPE, alternating/`Ω` attention, wind-tube MultiMAE, Hellinger/Fraunhofer losses, and Muon+AdamW).
- **Duration:** 60 minutes (27 main slides ≈ 52 min + 8 min live discussion; 6 backup slides for quantitative & cluster Q&A).
- **Model Naming:** Always **PSF-Reconstruction Transformer**. **SPECULA** is strictly the end-to-end AO simulator generating the closed-loop telemetry and PSF training/validation data.
- **Format:** Slidev (light editorial scientific theme, gentle `v-click` progressive reveals, clean PDF export) + reproducible 300 DPI PNG (+ vector PDF) figures under `presentation/figures/` using synthetic physical insets from `../SPECULA` (`main` branch).

---

## Main Flow (27 Slides — Purely Conceptual, Physical, & Strategic)

### Act 1 — The Closed-Loop AO Problem & Mental Model (Slides 1–4 · ~8 min)
1. **Title Slide:** *PSF-Reconstruction Transformer: Architecture, Training Techniques, and Ablation Roadmap* (clean title, 1-line subtitle, subtle pupil/PSF visual accent).
2. **One-Sentence Mental Model:** *Encode one 0.2 s closed-loop exposure once — query it for any phase frame or any `(x, y, λ)` PSF.* → **Fig 01 (`fig01_exposure_io.png`)** showing real SPECULA `100 × 224×224` SHWFS frames + `100 × 702` applied DM commands → `100 × 256×256` on-axis J-band phase maps + `1,025 × 128×128` J/K PSFs over `21″` FoV.
3. **Why Closed-Loop Wide-Field PSF Reconstruction Is Hard:** Three physical facts: (a) SHWFS sees *residual* wavefront after DM correction; (b) 1-step loop delay (`2 ms`) separates applied `dm_commands` from newly emitted `controller_commands`; (c) off-axis anisoplanatism depends on full 3D spatiotemporal turbulence evolution over the exposure. → **Fig 02 (`fig02_closedloop_delay_fov.png`)**.
4. **Roadmap for Today's Seminar:** Four-act map (First-Principles DL → Full Exposure Architecture → Training as Failure-Mode Fixes → Planned Ablation Ladder). *(Native Slidev layout)*

### Act 2 — First-Principles Deep Learning for AO Engineers (Slides 5–9 · ~12 min)
5. **From Static Interaction Matrices to Attention:** Why fixed CNNs/MAP reconstructors struggle with global pupil coupling & variable illumination, and how attention `softmax(QK^T / sqrt(d)) V` acts as a *data-dependent reconstructor matrix*. → **Fig 03 (`fig03_attention_as_reconstructor.png`)**.
6. **Self-Attention vs. Cross-Attention:** Self-attention lets telemetry tokens exchange context (building a shared exposure memory); cross-attention lets arbitrary *physical queries* (pupil tiles or `(x, y, λ)` field points) read from that memory on demand. *(Native Slidev visual/KaTeX + `v-click`)*
7. **Tokens & Registers — Turning Sensor Streams Into Vectors:** What a "token" is physically: `7×7` illuminated subaperture spot (`asinh`-compressed electrons), grouped DM modal chunks (`702 modes → 12 tokens`), and `4` learned register tokens per frame acting as global scratchpads. → **Fig 04 (`fig04_tokenization_pupil_mask.png`)** highlighting bitwise dark-subaperture exclusion.
8. **Rotary Positional Embeddings (2D Spatial & 1D Temporal RoPE):** Why absolute pixel/frame indices break translation symmetry; how rotating `Q` and `K` by angle `θ(x, y)` or `θ(t)` makes attention depend strictly on *relative* pupil displacement and *relative* frame lag `Δt`. → **Fig 05 (`fig05_rope_2d_1d.png`)**.
9. **Multi-Head Attention in Physical Terms:** Six parallel heads let the model simultaneously track local slope continuity, cross-pupil spider/island modes, DM-to-WFS lag, and wind-advected spatiotemporal correlations. *(Native Slidev layout with concise visual callouts)*

### Act 3 — The PSF-Reconstruction Transformer Architecture (Slides 10–16 · ~15 min)
10. **Architecture Overview (The 3-Column Canvas):** Full end-to-end progressive reveal (`Telemetry → Alternating Encoder → Dual Science Decoders`) establishing the fixed visual grammar. → **Fig 06 (`fig06_arch_interleaved.png`)** (regenerated at 300 DPI with SPECULA insets).
11. **Left Column Deep-Dive — Pupil-Selective Telemetry & Extensibility:** `A < 1,024` illuminated spots + `12` applied DM tokens + `4` registers per frame, plus plug-in asynchronous auxiliary telemetry streams at *fractional* frame timestamps via `TelemetryAdapter`. *(Zoom/overlay + native Slidev table)*
12. **Center Column Deep-Dive — Alternating `Frame ↔ Global` Encoder (`12` pairs):** Frame blocks mix spatially within `t` (2D-RoPE); Global blocks mix across all `100` frames (1D time-RoPE). Why alternating beats factored-only encoders for wind & closed-loop dynamics. → **Fig 07 (`fig07_alternating_attention_pattern.png`)**.
13. **The `Ω` Bottleneck — Beating All-to-All Exposure Scaling:** Conceptual scaling wall of full global attention across `100` frames → replacing 25% of cross-frame stages (`2, 6, 10`) with **register-only exchange** (`400` registers talk globally while spot & DM tokens bypass and read updates in the next frame block). → **Fig 08 (`fig08_arch_omega.png`)** (regenerated at 300 DPI with SPECULA insets).
14. **Right Column Deep-Dive (Part 1) — On-Axis Phase Decoder (`depth=3`):** `32×32` pupil-tile queries (`8×8` amplitude patches) decode `8×8` unwrapped J-band phase pixels per tile, preserving sub-subaperture spider geometry and zeroing outside `pupil > 0`. → **Fig 09 (`fig09_dual_decoders_symmetries.png`)** *(left panel focus)*.
15. **Right Column Deep-Dive (Part 2) — Wide-Field PSF Decoder (`depth=1`):** Continuous `(x, y, λ)` field queries attend across *all* frames with **exact frame-order permutation symmetry** (time-averaged intensity cannot depend on frame ordering) and `K`-only spatial/modality addressing (`V` unshifted), separating unit-flux shape from crop flux. → **Fig 09 (`fig09_dual_decoders_symmetries.png`)** *(right panel focus)*.
16. **Architecture Summary — One Memory, Two Symmetries:** Clean side-by-side comparison table of Encoder (`Interleaved` vs. `Ω`) and Decoders (`Phase` vs. `PSF`) so the whole blueprint clicks together before training. *(Native Slidev comparison table)*

### Act 4 — Training Techniques Framed as 4 Solved Failure Modes (Slides 17–22 · ~11 min)
17. **Failure Mode 1 — Naive Masked Pretraining Leaks via Frozen Flow:** Why hiding random single-frame spots fails under `2 ms` Taylor frozen flow, and how **MultiMAE wind-tube masking** (`K ≈ 2d / (v_max Δt)`) + Dirichlet cross-modal budgeting + `15%` whole-source dropout forces genuine AO physics learning. → **Fig 10 (`fig10_multimae_wind_tubes.png`)** (regenerated at 300 DPI with SPECULA spot & DM mode insets).
18. **Pretraining → Fine-Tuning Transfer:** What survives from MultiMAE pretraining (input projections + shared encoder) vs. temporary reconstruction heads, and why good DM prediction alone does *not* guarantee better wide-field PSFs. *(Native Slidev diagram/table)*
19. **Failure Mode 2 — Intensity MSE Lets the Bright Core Hide the Halo:** Why squared **Hellinger distance** on unit-flux PSF stamps weights core and faint halo evenly, paired with **crop-flux MSE** (capturing energy scattered outside `128×128`) and **dimensionless phase MSE** (auto-demeans target piston, still penalizes predicted piston). → **Fig 11 (`fig11_hellinger_vs_mse_loss.png`)** showing real SPECULA PSF core/halo residuals under MSE vs. Hellinger.
20. **Failure Mode 3 — Naive Optical FFT Backprop Can Corrupt Phase:** Optional on-axis **Fraunhofer propagation consistency** (`0.1×`): propagate predicted J-band phase (`512×512` FFT, scaled by `1250 / λ`) into an on-axis PSF target with `detach_propagated=True` so physics guides the PSF head without leaking high-frequency PSF residuals back into phase. → **Fig 12 (`fig12_fraunhofer_consistency.png`)**.
21. **Failure Mode 4 — Plain AdamW Diverges on ViTs → Hybrid `Muon + AdamW`:** Intuitive contrast between per-coordinate adaptive scaling (`AdamW`) and orthogonalized matrix updates (`Muon`), plus the exact disjoint parameter partition across encoder and decoders. → **Fig 13 (`fig13_muon_adamw_partition.png`)**.
22. **Data & Sampling Discipline:** Realization-level `80/10/10` splits (zero shared phase screens/windows), `1` on-axis + `15` random off-axis fields × `2` bands (`32` queries/visit), and timestamp enforcement (`time_ticks - dm_command_time_ticks == 2 ms`) to catch controller-vs-applied command bugs before training. *(Native Slidev checklist)*

### Act 5 — Planned Ablations & Evaluation Hygiene (Slides 23–27 · ~6 min)
23. **Ablation Philosophy — Matched Controls, One Axis at a Time:** Same atmospheric splits, initial weights, query draws, effective batch, and seeds; paired controls rather than confounded swaps. *(Native Slidev principles)*
24. **Main Architecture Ablation (`Interleaved` vs. `Ω`) & `2×2` Telemetry × Capacity Matrix:**
    - `Interleaved` vs. `Ω` evaluated at *both* equal updates and equal compute.
    - The `2×2` core scientific test: `{Real DM vs. Zeroed DM (slots kept intact!)}` × `{Enc 144 vs. Enc 192 (Dec fixed at 144)}` — isolating telemetry information value from slot compute. → **Fig 14 (`fig14_ablation_matrix_funnel.png`)**.
25. **Five-Step Planned Ablation Ladder:**
    1. Telemetry at `144` (Real vs. Zeroed DM) → 2. Fusion (Direct DM keys in PSF decoder vs. fused spots only) → 3. Early dimension check (`144` vs. `192` encoder) → 4. Loss & activation (`Hellinger` vs. `MSE`, `GELU` vs. `SiLU`, `psf_depth` `1` vs. `2`) → 5. Sparse Top-1 MoE FFN. *(Native Slidev table)*
26. **Evaluation Hygiene — Why Field Averages Lie:** Evaluate all `1,025` fields (`J` & `K`), reporting **on-axis, off-axis, and outer-field** separately (phase RMS & signed piston drift; PSF stamp flux, encircled energy, centroid error in mas, core/halo residuals) against a field-wise mean-PSF baseline. → **Fig 15 (`fig15_fov_evaluation_regions.png`)** using real SPECULA on-axis vs. off-axis vs. corner PSFs across `21″`.
27. **Summary & Discussion Questions for the AO Team:** Three crisp takeaways + concrete feedback prompts for the team (additional telemetry streams to plug in, priority FoV/band regimes, physical edge cases to stress-test).

---

## Backup Slides (Slides B1–B6 — Quantitative, Numerical, & Cluster Engineering)

- **B1 — Attention Compute & Memory Scaling:** Exact token counts (`100 × (A + 16) ≤ 104,000` tokens, `10.816B` QK pairs/head, ~121 GiB naive BF16 score matrix vs. fused SDPA) and `dim=144 → 192` (`+33%` memory, `1.78×` dense MACs).
- **B2 — Inside a Dense ViT Block & Initialization:** `Pre-RMSNorm`, `QK-RMSNorm`, `LayerScale(1e-4)`, `trunc_normal(std=0.02)`, zero biases, unit `1.0` Fourier `pos_gain` at step 0, symmetric exit `RMSNorm` across all memory streams.
- **B3 — Numerical Stability & Mixed Precision:** `FP32` parameters & optimizer states, `BF16` autocast, `FP32` loss reductions, `complex64` Fraunhofer FFT, and `log1p`-safe `FP32` spatial PSF softmax at extreme diffraction peak contrasts (`10^-9`).
- **B4 — Fraunhofer Optical Verification Invariants:** Parseval unit-flux pinhole test (`1/512^2`), piston invariance, `1250/2200` wavelength scaling, first Airy dark ring (`2.44 px`), signed tip/tilt displacement, and Maréchal Strehl limit.
- **B5 — Optimizer Hyperparameters & Schedule:** Exact `Muon` (`lr=2e-4`, `momentum=0.95`, `wd=0.05`, `match_rms_adamw`) + `AdamW` (`betas=(0.9, 0.95)`, `wd=0.05`), `5%` linear warmup + cosine decay to `2e-5`, global grad clip `1.0`, effective batch `16` exposures via DDP microstep accumulation.
- **B6 — Cluster Profiling & Partition Sizing:** `scripts/profile_specula_exposure.py` workflow (`any-1gpu`, `ga40/ga80`, `dgx-full`), atomic resumable checkpoints every 15–30 min, and walltime sizing formula `NE / (3600 · exp/s)`.

---

## Regenerated PNG Figure Manifest (`presentation/figures/`)

All figures rendered at **300 DPI `.png`** + matching vector **`.pdf`** using `presentation/data/specula_insets.npz` (exported from `../SPECULA`, `main` branch):

| File | Slide(s) | Description & SPECULA Insets |
| :--- | :--- | :--- |
| `fig01_exposure_io.png` | 2 | End-to-end 0.2 s exposure I/O with real SHWFS stack, DM modal trace, J-band phase map, and J/K PSF stamps |
| `fig02_closedloop_delay_fov.png` | 3 | Closed-loop residual sensing, 1-step (`2 ms`) DM delay timeline, and on-axis vs. corner anisoplanatism |
| `fig03_attention_as_reconstructor.png` | 5 | Visual analogy: static MAP matrix vs. data-dependent `QK^T` attention weights over pupil subapertures |
| `fig04_tokenization_pupil_mask.png` | 7 | `256×256` pupil & `224×224` SHWFS showing illuminated (`A`) vs. excluded dark subapertures + DM & register tokens |
| `fig05_rope_2d_1d.png` | 8 | 2D spatial pupil-plane RoPE + 1D temporal frame-lag RoPE intuition |
| `fig06_arch_interleaved.png` | 10 | Regenerated 3-column `Interleaved` encoder architecture (300 DPI, real SPECULA insets, locked palette) |
| `fig07_alternating_attention_pattern.png` | 12 | Space-time attention receptive field over 1 pair (`Frame` → `Global`) across `t-1, t, t+1` |
| `fig08_arch_omega.png` | 13 | Regenerated 3-column `Ω` encoder architecture highlighting register-only stages `2, 6, 10` |
| `fig09_dual_decoders_symmetries.png` | 14–15 | Side-by-side Phase Decoder (`8×8` pupil tiles, frame-locked) vs. PSF Decoder (`(x, y, λ)`, frame-order invariant, `K`-only addressing) |
| `fig10_multimae_wind_tubes.png` | 17 | Regenerated MultiMAE wind-tube masking (`K ≈ 2d/(v_max Δt)`) + Dirichlet DM masking + dual reconstruction heads |
| `fig11_hellinger_vs_mse_loss.png` | 19 | Real SPECULA PSF radial profile & 2D error weighting: intensity MSE (core-dominated) vs. squared Hellinger (core + halo balanced) |
| `fig12_fraunhofer_consistency.png` | 20 | On-axis phase → `512×512` Fraunhofer FFT → `128×128` crop → stop-gradient (`detach_propagated=True`) target for PSF decoder |
| `fig13_muon_adamw_partition.png` | 21 | Two-color parameter ownership map (`Muon` 2D hidden block weights vs. `AdamW` embeddings/norms/LayerScale/registers/readouts) |
| `fig14_ablation_matrix_funnel.png` | 24 | `Interleaved` vs. `Ω` + `2×2` Telemetry (Real vs. Zeroed DM slots) × Capacity (`144` vs. `192` encoder) design |
| `fig15_fov_evaluation_regions.png` | 26 | `21″ × 21″` `32×32` FoV grid with real SPECULA on-axis, mid-field, and outer-corner J/K PSF stamps |
