# Design

## Context

See `proposal.md` for motivation. Three codebase and cluster constraints shape the technical design:

1. **In-flight baseline Slurm allocations (`slurm/02_lr_range.slurm`, `slurm/05_train.slurm`)**: Baseline Stage-2 `pixel_softmax` jobs (`[S1]` `interleaved`, `[S2]` `omega`, plus their `--dependency=afterany` continuation jobs) have already started on CfCA and bind-mount `${REPO_ROOT}:/src` (`PYTHONPATH=/src/src`) live without passing `--psf-head`. Keeping `ExposureConfig.psf_head` defaulted to `"pixel_softmax"` guarantees `git pull` never disrupts in-flight `[S1]`/`[S2]` inline Sobol workers, `--resume` continuations, or post-train `psfr eval`, while `PSF_HEAD=veran_otf` (`--psf-head veran_otf`) runs as a clean, collision-free ablation (`sweeps/supervised_${ATTN_MODE}_veran_otf`, `runs/supervised_${ATTN_MODE}_${COMMAND_MODE}_veran_otf.pt`).
2. **Short-exposure (`0.2 s`, `T = 100` frames at `2 ms`) Subaru AO physics (`D = 7.92223 m`)**: Over `0.2 s`, wind-advected ripples across `0..32 cycles/D` remain partially coherent (`~56%` monochromatic `J` outer-wing speckle contrast at `18..24 lambda/D`), whereas sub-subaperture WFS noise and out-of-cone upper-layer turbulence off-axis (`±10.5"`) introduce genuine posterior phase uncertainty. Furthermore, `psf_j.npy` (`1250 nm`, `16.27 mas/px`) and `psf_k.npy` (`2200 nm`, `28.64 mas/px`) sit on different `0.5 * lambda / D` angular grids, whereas a polychromatic filter query (`Throughput vs lambda`) projects all wavelengths onto one shared detector scale (`mas/px`).
3. **6-decade PSF dynamic range on A100 Tensor Cores**: `InterleavedExposureEncoder`, `OnAxisPhaseDecoder`, and `PSFQueryBlock` run under `bfloat16` SDPA autocast, whereas outer seeing wings (`> 16 lambda/D`) drop to `10^-6` relative intensity—below both `bfloat16` (`~8e-3`) and A100 `TF32` (`~1e-3`) mantissa precision.

## Goals / Non-Goals

**Goals:**
- Provide a 100% CNN-free, frame-order-permutation-invariant wide-field PSF decoder grounded in `T`-frame Bayesian pupil-lag OTF factorization and IEEE `float32` separable Matrix DTFT, trainable strictly on SPECULA `J` (`1250 nm`) and `K` (`2200 nm`) stamps under `V_ref = L_phase + L_hellinger + L_flux`.
- Answer arbitrary filter-throughput queries (`Throughput vs lambda`, shared `[N]` or per-star `[B, Q, N]`, verbatim slices by default) on a common `mas/px` grid while keeping `[B, Q, 3]` monochromatic call sites drop-in compatible and `2x` faster on paired `J/K` queries.
- Stay within A100-40GB VRAM (`< 300 MB` optical overhead even at `--query-chunk 256`) and route parameters cleanly through existing `partition_exposure_parameters` (`Muon` on transformer block 2D matrices, `AdamW` decay/no-decay on linear optical readouts and norms/biases).
- Benchmark zero-shot broadband `J / H / Ks` filters automatically in `psfr eval` and deliver `fig08_polychromatic_filter_otf` across `psfr probes`, `psfr render-paper`, and `paper_companion`.

**Non-Goals:**
- Re-training or altering `InterleavedExposureEncoder` (`pretrain_{interleaved,omega}.best.pt` weights and `command_scale` buffers transfer bitwise unchanged) or `OnAxisPhaseDecoder`.
- Generating new multi-band off-axis SPECULA simulations or leaking synthetic `H`-band supervision into `psfr train`.
- Modeling refractive instrument chromatic Zernikes or atmospheric differential refraction inside trained weights in v1 (SPECULA telemetry and targets are strictly achromatic OPD).

## Decisions

### 1. Per-Frame `(m_t, v_t)` Cross-Attention With Centered Two-Pass `float32` Dispersion
- **Choice**: Query `(x_arcsec, y_arcsec)` (`[B, Q_f, 2]` normalized by `cfg.field_radius_arcsec`) attends per frame `t = 1..T` over frame `t`'s `A + 12` tokens (`subapertures[:, t]`, `commands[:, t]`, plus broadcast `context` if present), keeping `K`-only `[-1, 1]^2` Fourier and modality/slot embeddings (`V` unshifted). At the final `PSFQueryBlock`, `PSFCrossAttention` computes both the coherent mean $m_t = \sum_i A_{t,i} V_{t,i}$ and the centered `float32` value dispersion:
  $$v_t = \sum_{i} A_{t,i}\,\big(V_{t,i} - m_t\big)^2 \ge 0$$
- **Rationale**: `100` frames x (`Q_f` x `800` keys) equals `80,000 * Q_f` dot products—identical FLOPs to `1` flattened query over `80,000` keys (`2x` fewer FLOPs than `32` `J+K` queries!) while preserving all `T = 100` frame states for short-exposure speckles and remaining bitwise invariant to any frame permutation $\pi$. Computing centered residuals in `float32` (`[B*T, H, Q_f, ~800]` is `~4 MB` per chunk) avoids catastrophic `E[V^2] - E[V]^2` cancellation at sharp `[0.0, -20.0]` attention peaks.
- **Alternatives considered**:
  - *Flattened `80,000`-token query -> 1 vector `z(x, y)`*: Crushes `0.2 s` temporal speckle evolution into `192` floats.
  - *One-pass `E[V^2] - E[V]^2` via stacked SDPA*: Cancels to negative `float32` noise at high peak contrast.

### 2. Bandlimited `K_max = 32 cycles/D` Pupil Fourier `irfft2` Coherent Branch (`R_coh`)
- **Choice**: Project `m_t` via `nn.Linear(dec_dim, N_fourier)` (`trunc_normal(std=0.02)`, zero bias) onto all non-DC real/imaginary 2D Fourier modes inside $0 < |\boldsymbol{\kappa}| \le K_{\max}$ where $K_{\max} = \min(\text{cfg.coherent\_fourier\_max\_cycles}, \min(H_p, W_p)//2 - 1)$ (`32 cycles/D` on `256 x 256` Subaru, `15 cycles/D` on `32 x 32` miniature fixtures), preconditioned by scale-free Kolmogorov $|\boldsymbol{\kappa}|^{-11/6}$ (mean-normalized to `O(1)` RMS). Scatter into `[H_p, W_p//2 + 1]` `complex64`, evaluate `torch.fft.irfft2(..., s=(H_p, W_p))`, subtract per-frame spatial mean over `pupil > 0`, and zero outside `pupil > 0`. Chunking across `(Q_f, T)`, form $U_{t,m} = P \exp(+i (1250/\lambda_m) \hat{\phi}_t)$, accumulate $\frac{1}{T E_{\text{pupil}}}\sum_{t=1}^T |\text{fft2}(U_{t,m}, s=(N_{\text{fft}}, N_{\text{fft}}))|^2$, and take one `fftshift(ifft2(...))` sliced to `[2*H_p - 1, 2*W_p - 1]` (`[511, 511]`, centered at `(H_p - 1, W_p - 1)`).
- **Rationale**: Reaches the full `±32 lambda/D` angular extent of the `128 x 128` stamp (`0.5 * lambda / D`), requires zero CNNs, zero `r0`/`L0` assumptions, zero `scipy` eigendecomposition startup latency, and zero `[M, H_p, W_p]` basis tensor in VRAM, while `trunc_normal(0.02)` breaks the $\phi \equiv 0$ centrosymmetric even-mode gradient saddle point from step 0.
- **Alternatives considered**:
  - *Resize-Conv CNN upsamplers*: Foreign to the ViT design and bottlenecked through `192` floats.
  - *`256`-mode KL basis*: Cuts off at `~9 cycles/D`, dropping `100`-frame `J`-band outer-wing speckle contrast from `0.563` to `0.340` on `specula_insets.npz`.

### 3. Overlapping `30`-Mode Polar-Fourier Posterior Uncertainty PSD (`R_uncert`)
- **Choice**: Concatenate `[mean_t(m_t), std_t(m_t), mean_t(v_t)]` in `float32` (with centered temporal variance), normalize via `RMSNorm(3 * dec_dim)`, and project via `nn.Linear(3 * dec_dim, 5 * R)` (`R = 6` log-spaced Gaussian radial rings across $0 < |\boldsymbol{\kappa}| \le N_{\text{fft}}/2$ times `5` analytically even angular harmonics $\{1, \cos 2\varphi, \sin 2\varphi, \cos 4\varphi, \sin 4\varphi\}$, **no high-pass cutoff wall**). Multiply the mean-normalized $|\boldsymbol{\kappa}|^{-11/3}$ baseline (`DC = 0`) by `F.softplus(logits.float() + (-3.0))`:
  $$B_{\sigma^2} = \text{fftshift}\big(\text{ifft2}(\Phi_{\sigma^2}).\text{real}\big), \qquad D_{\sigma^2}[\boldsymbol{\ell}] = 2\big(B_{\sigma^2}[\mathbf{0}] - B_{\sigma^2}[\boldsymbol{\ell}]\big).\text{clamp\_min}(0.0)$$
  Pin $D_{\sigma^2}[\mathbf{0}] = 0.0$ and clamp $\tau_m[\boldsymbol{\ell}] = \min\!\big(0.5\,(1250/\lambda_m)^2 D_{\sigma^2}[\boldsymbol{\ell}],\, 40.0\big)$ before $R_{\text{uncert}} = \exp(-\tau_m)$.
- **Rationale**: By the Law of Total Expectation ($\phi_t = \hat{\phi}_t + \epsilon_t$), $R_{\text{total}} = R_{\text{coh}} \cdot R_{\text{uncert}}$ lets cross-attention dispersion dynamically allocate predictable speckles to $\hat{\phi}_t$ and unobservable variance (e.g., off-axis upper-layer decorrelation at `5–8 cycles/D` or sub-subaperture WFS noise) to $D_{\sigma^2}$. Even angular harmonics guarantee $\Phi_{\sigma^2}(-\boldsymbol{\kappa}) = \Phi_{\sigma^2}(\boldsymbol{\kappa})$ (Bochner positivity) analytically; initializing the `softplus` offset to `-3.0` sets step-0 $R_{\text{uncert}} \approx 0.97$ so $R_{\text{coh}}$ gradients are never shielded early in training.
- **Alternatives considered**:
  - *Hard spatial-frequency wall `kappa > kappa_cut`*: Cannot express off-axis mid-frequency tomographic decorrelation.
  - *Unbounded `D_sigma2`*: Outlier steps `> 180 rad^2` could underflow `float32` `exp(-90) -> 0.0`.

### 4. IEEE `FP32` Separable Matrix DTFT & Verbatim `SpectralFilter` Integration
- **Choice**: Inside `torch.amp.autocast(device_type, enabled=False)` and a scoped `allow_tf32=False` matmul guard on CUDA, project $R_{\text{total}}(\lambda_m) = A_m + i B_m$ onto `m in {-S//2, ..., S//2 - 1}` (`S = cfg.stamp`) at zoom $\gamma_m = \Delta\theta_{\text{out}} / (0.5\,\lambda_m / D)$ via four `float32` GEMMs:
  $$I_m = \frac{\gamma_m^2}{N_{\text{fft}}^2} \Big[ (\mathbf{C}_m A_m + \mathbf{S}_m B_m)\mathbf{C}_m^T + (\mathbf{C}_m B_m - \mathbf{S}_m A_m)\mathbf{S}_m^T \Big].\text{clamp\_min}(0.0)$$
  (caching `C(1.0), S(1.0)` buffers for native monochromatic training/eval), and accumulate $\sum_{m=1}^M w_m I_m$ using verbatim non-zero trapezoidal throughput weights $w_m \propto T_m \Delta\lambda_m$.
- **Rationale**: Avoids `TF32`'s `10^-4` outer-wing quantization floor on A100 (`4.3 GFLOPs` takes `< 0.3 ms` in full IEEE `FP32`), avoids `complex64` GEMM gaps on Apple `mps`, projects all filter wavelengths onto one physical `mas/px` grid without `grid_sample` blur, and prevents `-1e-9` roundoff from producing `NaN` in Hellinger `sqrt(p + 1e-12)`.
- **Alternatives considered**:
  - *Padded `512 x 512` `fft2` + bilinear `grid_sample`*: Introduces resampling blur on sharp Airy cores and diffraction spikes across wavelengths.

### 5. Non-Disruptive Ablation Activation, Zero-Shot Broadband `psfr eval`, and 8-Figure Paper Suite
- **Choice**: Default `ExposureConfig.psf_head` and CLI `--psf-head` to `"pixel_softmax"` (also falling back to `"pixel_softmax"` when `saved["settings"]` omits `"psf_head"`), expose `"veran_otf"` as a first-class ablation flag (`--psf-head veran_otf`, `PSF_HEAD=veran_otf` in `slurm/` with `_veran_otf` sweep/checkpoint suffixes), deduplicate paired `(x, y)` coordinates inside `[B, Q, 3]` `veran_otf` calls, compute zero-shot on-axis broadband `J` (`1170..1330 nm`), `H` (`1490..1780 nm`), and `Ks` (`1990..2310 nm`) metrics (`11` verbatim uniform slices each) in `psfr eval` against `integrated_polychromatic_on_axis_psf(residual_phase)` for both `pixel_softmax` and `veran_otf` checkpoints, and add `fig08_polychromatic_filter_otf` (plus optional `--veran-otf-checkpoint` on `psfr probes`) across `psfr probes`, `psfr render-paper`, and `paper_companion`.
- **Rationale**: Protects already-running `[S1]`/`[S2]` `pixel_softmax` jobs and their `afterany` continuations upon `git pull`, keeps `H`-band 100% held out during `psfr train`, and enables a direct head-to-head paper ablation between unconstrained `pixel_softmax` and physics-informed `veran_otf` across monochromatic `J/K` and zero-shot broadband `J/H/Ks` filters.

## Risks / Trade-offs

- **[VRAM spike at `--query-chunk 256` during periodic validation / `psfr eval`]** -> Micro-batch optical synthesis inside `VeranFieldPSFDecoder` across fields (`field_chunk <= 16`) and frames (`cfg.frame_chunk`), keeping transient `512 x 512` `complex64` FFT buffers under `~250 MB` regardless of `query_chunk` or filter slice count `M`.
- **[Coexistence with running `pixel_softmax` Slurm jobs]** -> Defaulting `--psf-head` to `"pixel_softmax"` and defaulting checkpoints without `"psf_head"` in `saved["settings"]` to `"pixel_softmax"` guarantees zero interference with running `[S1]`/`[S2]` and their `afterany` continuations, while `PSF_HEAD=veran_otf` isolates sweep directories (`supervised_${ATTN_MODE}_veran_otf`), checkpoints (`supervised_${ATTN_MODE}_${COMMAND_MODE}_veran_otf.pt`), and TensorBoard logs.
- **[`probe_bundle/` `< 100 MB` budget with `fig08` added]** -> Store `fig08_polychromatic.npz` in compact `float16`/`float32` slices (`<= 2 MB`), keeping total `8`-figure `probe_bundle/` well below `100 MB` with zero unread keys.

## Migration Plan

1. Implement and verify all modules and unit tests locally (`pytest` across `cpu`/`mps` and `openspec validate --strict`).
2. Commit and push to `feat/psfr-transformer`, `git pull origin feat/psfr-transformer` + `rsync slurm/` onto CfCA while `[S1]`/`[S2]` continue running `pixel_softmax` undisturbed, and submit the `PSF_HEAD=veran_otf` Stage-2 LR-range + `05_train.slurm` ablation reusing the existing `pretrain_{interleaved,omega}.best.pt` Stage-1 encoders.
3. Evaluate both `pixel_softmax` and `veran_otf` `.best.pt` checkpoints with `psfr eval` (including zero-shot broadband `J / H / Ks`) and pass `--veran-otf-checkpoint` to `psfr probes` (`06_eval.slurm`) for head-to-head rendering in `fig08_polychromatic_filter_otf`.
