# Design

## Context

See `proposal.md` for motivation and scope. After `upgrade-psfr-optimizer-and-pretrain`, `ultimate_project` provides `PSFReconstructionTransformer`, `supervised_losses`, hybrid `Muon` + 2-group `AdamW` (`build_exposure_optimizers` + `clip_psfr_grad_norms`), WSD scheduling (`psfr_schedule_lr` with pre-cooldown `.stable.pt` snapshots), and `psfr pretrain` / `psfr profile`. Three gaps remain before running the Subaru/ULTIMATE SPECULA campaign:
1. `PSFReconstructionTransformer` hardcodes a single shared `dim` across encoder and decoders and unconditionally feeds per-frame DM command tokens into `FieldPSFDecoder`, preventing the `encoder=192, decoder=144` and `psf_use_commands=False` ablations while single-frame `densevit.py` must remain untouched.
2. No production supervised exposure runner (`psfr train`) connects SPECULA `residual_phase.npy` + `psf_{j,k}.npy` targets to pretrained encoder transfer, `.stable.pt` consistency/horizon branching, and realization-disjoint validation.
3. No wide-field evaluator (`psfr eval`) measures PSF reconstruction accuracy in the seeing wings and super-Nyquist pupil spatial frequencies ($f_{\text{pupil}} > \frac{1}{2d} = \frac{16}{D}$) where cumulative encircled energy is insensitive.

## Goals / Non-Goals

**Goals:**
- Implement `--command-mode {real,zero}`, `--no-psf-commands` (`psf_use_commands`), and `--decoder-dim` (`decoder_dim`) strictly inside `ultimate_project.models.psfr` + runners while preserving bitwise `state_dict` parity with `dev.py` at default `ExposureConfig()` and zero edits to `densevit.py`.
- Implement `psfr train` with `cpu` / `mps` BF16 / `cuda` DDP + `--grad-accum`, WSD scheduling, `.stable.pt` / `.best.pt` snapshots, `--pretrained-encoder` transfer (`--encoder-lr-scale`, `--freeze-encoder-epochs`), and `--branch-from` optical-consistency / horizon branching.
- Implement `psfr eval` with encode-once chunked `2,050`-query inference, wing- and spatial-frequency-sensitive metrics (`dex` radial profile, 2D zone Hellinger + core/wing quadrupole ellipticity, radial MTF), band/field/`run_id` stratification, optional `--train-manifest` mean-PSF baseline, and standalone/paired `--check-gt-propagation`.

**Non-Goals:**
- Modifying any single-frame SPIE 2026 reconstructor module (`densevit.py`, `unet.py`, `trainer.py`, `lr_search.py`, `evaluation/runners.py`, or `MODEL_CHOICES`).
- Exposing `--no-consistency-detach` on the CLI (`on_axis_consistency` stays fixed at `detach_propagated=True` in `psfr train`).
- Computing cumulative encircled energy in `psfr eval` (superseded by log-radial profile, 2D zone Hellinger + ellipticity, and MTF diagnostics).
- Adding Sparse Mixture-of-Experts blocks or `SiLU` feed-forward ablations (deferred until dense baselines complete).

## Decisions

### 1. Asymmetric `decoder_dim` and `psf_use_commands` Inside `psfr.py` Only
- **Choice**: Add `decoder_dim: int | None = None` and `psf_use_commands: bool = True` to `ExposureConfig` (with `effective_decoder_dim` returning `dim` when `decoder_dim is None`, validated divisible by `4 * heads`).
  - In `FieldPSFDecoder`, keep encoder-side key positional tables (`spot_pos_embed`, `spot_type`, optional `command_key_ids`, optional `context_type`) and `PSFQueryBlock.norm_kv` at `cfg.dim`, set `PSFCrossAttention` K/V projections to `nn.Linear(cfg.dim, dec_dim, bias=False)`, and run queries, MLPs, and `image`/`flux` heads at `dec_dim`. When `psf_use_commands=False`, set `self.command_key_ids = None` and skip appending `memory.commands` in `_build_memory_and_key_pos` so DDP and `AdamW` have zero unused parameters.
  - In `OnAxisPhaseDecoder`, instantiate existing `ViT5Block(cfg.dim, cfg.heads, decoder=True)` whenever `dec_dim == cfg.dim`, and instantiate a local `AsymmetricPhaseCrossBlock(dec_dim, cfg.dim, cfg.heads)` in `psfr.py` (matching `ViT5Block`'s `norm_kv`, `norm1`, `attn.{q_proj,k_proj,v_proj,q_norm,k_norm,proj,patch_rope_*,reg_rope_*}`, `ls1`, `norm2`, `mlp`, `ls2` layout with `k_proj`/`v_proj` shaped `(dec_dim, cfg.dim)`) when `dec_dim != cfg.dim`.
- **Rationale**: Rectangular 2D `k_proj`/`v_proj` matrices inside decoder blocks are handled natively by `torch.optim.Muon(..., adjust_lr_fn="match_rms_adamw")` via $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$, default `ExposureConfig()` remains 100% bitwise identical to `dev.py`, and single-frame `densevit.py` stays untouched.
- **Alternative Considered**: Adding a single shared linear adapter `nn.Linear(cfg.dim, dec_dim)` before decoding. Rejected because `docs/specula-training-recipe.md` specifies per-layer cross-attention projection from `192`-D encoder memory into `144`-D keys and values without bottlenecking the memory sequence ahead of attention.

### 2. DDP-Safe Encoder LR Scaling and Freezing for Pretrained Transfer
- **Choice**:
  - `--pretrained-encoder PATH` validates `registered_pupil` and `encoder_training_settings` (ignoring decoder-only `phase_depth`, `psf_depth`, `decoder_dim`, and `psf_use_commands`), copies `saved["encoder"]` into `model.encoder`, and retains the checkpoint's fitted `TelemetryAdapter.target_scale` buffers.
  - `build_exposure_optimizers(..., encoder_lr_scale=1.0)` preserves the exact 1-group `Muon` + 2-group `AdamW` structure when `encoder_lr_scale == 1.0`. When `encoder_lr_scale != 1.0`, it constructs 2 `Muon` groups (`encoder` with `"lr_scale": encoder_lr_scale`, `decoder` with `"lr_scale": 1.0`) and 4 `AdamW` groups (`enc_decay`, `enc_no_decay`, `dec_decay`, `dec_no_decay`), with `set_lr` applying `pg["lr"] = lr * pg.get("lr_scale", 1.0)`.
  - For `epoch < freeze_encoder_epochs`, `model.encoder` parameters retain `requires_grad=True` so `DDP` static reducer buckets stay valid; immediately before stepping optimizers, encoder group LRs are set to `0.0` and encoder `.grad` tensors are cleared (`None`) so neither Nesterov/AdamW moments nor decoupled weight decay (`1 - 0 * wd = 1`) mutate pretrained encoder weights during frozen warmup epochs.
- **Alternative Considered**: Toggling `p.requires_grad = False` for `K` epochs and flipping `True` at epoch `K`. Rejected because mutating `requires_grad` after `DistributedDataParallel` initialization corrupts DDP gradient reducer buckets.

### 3. Checkpoint Branching (`--branch-from`), Loss Controls, and Canonical `.best.pt` Ruler
- **Choice**:
  - Separate strict preemption `--resume` (in-place continuation requiring identical `settings`) from `--branch-from PATH` (loads model weights, `Muon`/`AdamW` states, `epoch`, `global_step`, and `phase_rms` into a distinct `--checkpoint` path while allowing `--consistency-weight` and `--epochs` to change and recomputing WSD `cooldown_start` for the new `total_updates`).
  - Support `--phase-weight`, `--shape-weight`, `--flux-weight` (`1.0` default) and `--psf-shape-loss {hellinger,mse}` (`hellinger` default, where `"mse"` computes $\sum_{y,x}(p_{yx} - q_{yx})^2$ in `float32` over unit-sum shapes $p, q$ with positive target flux, preserving `float32`-roundoff gradient isolation from `self.flux`, $|\partial L / \partial \text{flux\_logit}| \le 10^{-6} \max |\partial L / \partial \text{image\_logits}|$, and exact `atol=0` on dyadic fractions).
  - Always select `<stem>.best.pt` using the unweighted reference validation sum $V_{\text{ref}} = L_{\text{phase}} + L_{\text{hellinger}} + L_{\text{flux}}$ (excluding `L_cons`), evaluated in `float32` via `encode` once + chunked query decoding over a deterministic stratified fixed query panel (`1` on-axis + `63` off-axis fields radially stratified across `(0, 14.85"]`, or `all` `1,025` fields).
- **Rationale**: Keeping $V_{\text{ref}}$ invariant to `--consistency-weight`, term weights, and `--psf-shape-loss` avoids upward validation jumps when branching from `<stem>.stable.pt` into `--consistency-weight 0.1` and keeps `best_val_loss` comparable across loss ablations.

### 4. Optical Anatomy & Precision Conditioning of Wing / Spatial-Frequency Metrics (`psfr_eval.py`)
- **Physical Motivation**: On the Subaru primary ($D = 7.92223\text{ m}$, $32 \times 32$ SHWFS pitch $d = D/32 = 0.24757\text{ m}$) with a `256`-pixel pupil embedded in a `512`-pixel FFT (`0.5 * lambda / D` per pixel: `16.27 mas/px` at `1250 nm` J-band, `28.64 mas/px` at `2200 nm` K-band), Fraunhofer diffraction maps pupil spatial frequency $f_{\text{pupil}}$ (cycles across $D$) to focal radius $r_{\lambda/D} = f_{\text{pupil}}$. Thus the $32 \times 32$ SHWFS Nyquist limit $f_{\text{Nyq}} = \frac{1}{2d} = \frac{16}{D}$ lies at **exactly $r_{\lambda/D} = 16.0$ (`32.0 px` from stamp center `(64, 64)`) in both bands**, while the `128 x 128` stamp extends to $32\,\lambda/D$ (`64 px`) along axes and $45.25\,\lambda/D$ (`90.5 px`) into the corners:

```text
  r_lam_D:  0 -------- 2.44 ---------------- 16.0 ------------------- 32..45
  pixels :  0 -------- 4.88 ---------------- 32.0 ------------------- 64..90
            [   core   ][    ao_control      ][  super_nyquist_wings  ]
                        (f_pupil <= 1/(2d))    (f_pupil > 1/(2d))
```

- **Numerical Definitions (`float64` accumulation, `eps = 1e-12` guards)**:
  1. **1D Log-Radial Profile (`dex` error)**: Using discrete pixel radii $r_{\lambda/D}(y,x) = \sqrt{(x - S/2)^2 + (y - S/2)^2} \cdot \frac{D_{\text{pupil,px}}}{N_{\text{FFT}}}$ binned in uniform `1.0 lambda/D` annuli $B_k$, compute annular mean intensity $\bar{I}(r_k)$ on physical step-mean stamps and $\Delta_{\text{dex}}(r_k) = |\log_{10}((\bar{I}_{\text{pred}}(r_k)+\epsilon)/(\bar{I}_{\text{true}}(r_k)+\epsilon))|$, summarized over `core` ($r_{\lambda/D} \le 2.44$), `ao_control` ($2.44 < r_{\lambda/D} \le \text{patch\_grid}/2$), and `super_nyquist_wings` ($r_{\lambda/D} > \text{patch\_grid}/2$).
  2. **2D Zone-Partitioned Hellinger & Core/Wing Quadrupole Ellipticity**: Partition pixelwise Hellinger density $h_{yx} = \frac{1}{2}(\sqrt{p_{yx}+\epsilon}-\sqrt{q_{yx}+\epsilon})^2$ ($p = I_{\text{pred}}/F_{\text{pred}}$, $q = I_{\text{true}}/F_{\text{true}}$) across the 3 zones ($H_{\text{core}}^2 + H_{\text{ao}}^2 + H_{\text{wings}}^2 = H^2$) to capture non-axisymmetric spider spikes, wind butterflies, and off-axis anisoplanatism. Compute centroid-centered quadrupole moments $(Q_{xx}, Q_{yy}, Q_{xy}) \to (e_1, e_2, R^2)$ under both a **core Gaussian window** ($\sigma = 2.44\,\lambda/D$) and an **outer-wing annular window** ($r_{\lambda/D} > 2.44$).
  3. **Radial MTF Relative Error**: Compute $\text{MTF}(\mathbf{u}) = |\text{fftshift}(\text{fft2}(p))|$ on the `[S, S]` stamp, map Fourier radius $k_r$ (`cycles/stamp`) to normalized optical cutoff $\tilde{u} = u / (D/\lambda) = k_r \cdot \frac{N_{\text{FFT}}}{S \cdot D_{\text{pupil,px}}} \in (0, 1]$, azimuthally average in uniform $\tilde{u}$ bins, and evaluate $|\overline{\text{MTF}}_{\text{pred}} - \overline{\text{MTF}}_{\text{true}}| / (\overline{\text{MTF}}_{\text{true}} + 10^{-6})$.
  4. **Stratification, Mean-PSF Baseline, & GT Propagation Check**: Aggregate across bands (`J`, `K`), field zones (`on_axis` `field_ids == -1`, `off_axis` $r > 0$, `inner_field` $0 < r \le 7.5\text{"}$, `outer_field` $r > 7.5\text{"}$), and per-`run_id` mean/std. When `--train-manifest` is given, stream `[1025, 2, S, S]` mean stamps in `float64` and score the baseline with the identical pipeline. `--check-gt-propagation` propagates `residual_phase.npy` via `integrated_on_axis_psf` and scores it against `psf_j[on_axis]` and `psf_k[on_axis]`, working with or without `--checkpoint`.

## Risks / Trade-offs

- **[Risk] Cluster filesystem I/O bottleneck reading full `[1025, 128, 128]` PSF cubes (`134 MB`/exposure) every epoch** -> Mitigation: Memory-map `psf_j.npy`/`psf_k.npy` (`mmap_mode="r"`) and slice only the `16` training fields (`~2 MB`) or `64` stratified validation fields (`~8 MB`) before host-to-device transfer; reserve full `1,025`-field reads for `psfr eval` (or explicit `--val-queries all`).
- **[Risk] GPU OOM if `2,050` PSF queries are decoded in one cross-attention call on 100-frame memory** -> Mitigation: Encode exposure once, decode `[1, T, 256, 256]` phase once, and chunk PSF queries by `--query-chunk` (default `256`) under `torch.inference_mode()`.
- **[Risk] Noise floor amplification in $\Delta_{\text{dex}}(r_k)$ if a synthetic miniature test stamp has identically zero outer wings** -> Mitigation: Guard annular ratios with $\epsilon = 10^{-12}$ and weight/mask bins where $\bar{I}_{\text{true}}(r_k) \le 10^{-11}$ in summary means while still recording raw curves in `metrics.npz`.
- **[Risk] Multi-gigabyte disk bloat during evaluation sweeps** -> Mitigation: Write compact `summary.json` + `metrics.npz` (`< 5 MB`) by default and gate raw predicted cube exports behind `--save-predictions`.
