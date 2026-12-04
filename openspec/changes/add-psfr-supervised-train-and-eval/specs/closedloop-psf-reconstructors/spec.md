# closedloop-psf-reconstructors Spec Delta

## MODIFIED Requirements

### Requirement: Hybrid Muon and AdamW optimizer partitioning
Closed-loop optimizer setup SHALL route hidden 2D linear weights inside encoder, phase, PSF, and MultiMAE cross-attention blocks to `Muon` (`match_rms_adamw`), split remaining parameters into `AdamW` decay (non-block linear/conv weights) and zero-decay (norms, `LayerScale`, positional gains, biases, register/slot/type/query tokens) groups without overlap or omission, support per-pool `encoder_lr_scale` scaling, clip `Muon` and `AdamW` gradient norms independently, and persist states.

#### Scenario: Disjoint and complete parameter partitioning across encoder and both decoders
- **GIVEN** a closed-loop exposure transformer (`[B, T, 224, 224]` SHWFS frames in `electrons` at `700 nm`, `[B, T, 702]` DM commands, `[B, Q, 3]` queries in `arcsec, arcsec, nm`) with optional auxiliary telemetry streams
- **WHEN** exposure optimizer parameter groups are constructed with learning rate `lr` (`2e-4` default), weight decay `wd` (`0.05` default), and default `encoder_lr_scale = 1.0`
- **THEN** hidden 2D linear weights inside all encoder, phase-decoder, and PSF-decoder transformer blocks belong to `Muon` (`lr=lr, momentum=0.95, nesterov=True, weight_decay=wd, adjust_lr_fn="match_rms_adamw"`), non-block `2D` linear and `4D` `7 x 7` patch-convolution weights belong to `AdamW` group `0` (`lr=lr, betas=(0.9, 0.95), weight_decay=wd`), all `RMSNorm` gains, `LayerScale` gates, `0D` spatial positional gains (`1.0`), biases, and `3D`/`4D` broadcast register/slot/modality tokens belong to `AdamW` group `1` (`lr=lr, betas=(0.9, 0.95), weight_decay=0.0`), and the three sets partition all trainable parameters with zero overlap or omission

#### Scenario: Independent per-pool gradient norm clipping isolates readout spikes from encoder momentum
- **GIVEN** finite gradients on both `Muon` block matrices and `AdamW` readout parameters where `AdamW` readout gradients have Euclidean norm `50.0` and `Muon` block gradients have Euclidean norm `0.5`
- **WHEN** closed-loop gradient norm clipping executes with maximum norm `1.0` (`error_if_nonfinite=True`)
- **THEN** `AdamW` gradients are scaled to Euclidean norm `1.0` (`atol=1e-5`), `Muon` gradients remain un-attenuated at Euclidean norm `0.5` (`rtol=1e-6, atol=1e-6`), both pre-clip norms `(0.5, 50.0)` are returned, and any `NaN`/`Inf` gradient in either pool raises `RuntimeError` before stepping

#### Scenario: Disjoint and complete hybrid optimizer partitioning and resume state in MultiMAE pretraining
- **GIVEN** a MultiMAE pretrainer (including `702`-mode DM and optional auxiliary source heads) saved at an epoch boundary and resumed via `--resume`
- **WHEN** `--resume` loads a valid `2`-group `AdamW` + `Muon` checkpoint versus a legacy `1`-group `AdamW` checkpoint
- **THEN** valid checkpoints restore `Muon` and both `AdamW` (`decay` and `no_decay`) states cleanly with bitwise-continuous updates (`rtol=0, atol=0`), whereas checkpoints with missing hybrid keys or a `1`-group `AdamW` state raise `ValueError` before training starts

#### Scenario: Encoder learning-rate scaling and DDP-safe encoder freezing during transfer
- **GIVEN** an exposure transformer constructed with `encoder_lr_scale = 0.25` and `freeze_encoder_epochs = 1`
- **WHEN** epoch `0` executes a full forward/backward/step cycle under non-zero weight decay `wd = 0.05` and epoch `1` resumes scheduled updates at base rate `lr = 2e-4`
- **THEN** during epoch `0` all encoder parameters and momentum states remain bitwise unchanged (`rtol=0, atol=0`, including zero weight-decay shrinkage) while phase and PSF decoder parameters update, and during epoch `1` encoder `Muon` and `AdamW` groups step at `0.25 * lr = 5e-5` while decoder groups step at `2e-4` (`atol=1e-12`)

### Requirement: Supervised phase/PSF loss guards and detached on-axis consistency
Supervised loss evaluation SHALL run in `float32`, demean `target_phase` over `pupil > 0` per frame while penalizing predicted piston, compute unit-flux PSF shape loss (squared Hellinger with `eps=1e-12` by default, or pixel MSE) and crop-flux MSE with configurable term weights while raising `ValueError` if any `target_stamp` has pixel `< 0` or sum `> 1.0 + 1e-4`, and evaluate `(0, 0)` consistency (`atol=1e-6`) via Hellinger + crop-flux MSE with `propagated` detached by default.

#### Scenario: Target piston invariance alongside active predicted piston penalty
- **GIVEN** predicted `phase_j_rad` and ground-truth `target_phase` in `rad` at `1250 nm` over `pupil > 0`
- **WHEN** an arbitrary per-frame constant piston `delta_c` (`rad`) is added to `target_phase` on `pupil > 0`
- **THEN** the supervised phase MSE is unchanged within `atol=1e-6`, whereas adding `delta_c != 0` to predicted `phase_j_rad` against zero-mean `target_phase` strictly increases the phase loss by `(delta_c / phase_rms)^2` within `atol=1e-6`

#### Scenario: Fail-fast rejection of un-normalized n_frames-summed PSF targets
- **WHEN** `supervised_losses` receives a `target_stamp` whose `128 x 128` sum exceeds `1.0 + 1e-4` (such as an un-divided `100`-frame SPECULA PSF sum) or contains negative intensities
- **THEN** it raises a `ValueError` before computing shape or flux losses

#### Scenario: Detached default versus optical-backprop mode in on-axis consistency
- **GIVEN** a batch of queries containing on-axis coordinates within `|x|, |y| <= 1e-6 arcsec`
- **WHEN** `on_axis_consistency` is called with default `detach_propagated=True` versus `detach_propagated=False` and backpropagated alone
- **THEN** both modes return non-negative Hellinger shape plus crop-flux MSE, `detach_propagated=True` leaves `phase_decoder` parameter gradients None/zero while updating `psf_decoder`, and `detach_propagated=False` produces finite non-zero gradients in both `phase_decoder` and `psf_decoder`

#### Scenario: Unit-flux pixel MSE shape option preserves zero-gradient isolation from crop-flux head
- **GIVEN** finite `[B, Q, 128, 128]` predicted PSFs generated by `psf_spatial_softmax(image_logits) * sigmoid(flux_logit)` and valid step-mean target stamps (`0 < sum <= 1.0`)
- **WHEN** `shape_loss="mse"` is evaluated and backpropagated through the shape term alone (excluding `flux` MSE)
- **THEN** the shape term equals `mean_valid(sum_{y,x} (p_{yx} - q_{yx})^2)` in `float32` (`rtol=1e-6, atol=1e-7`) over unit-normalized distributions `p, q`, `image_logits` receives finite non-zero gradients, and `flux_logit` gradient is isolated to `float32` roundoff (`|dL/d(flux_logit)| <= 1e-6 * max|dL/d(image_logits)|`, and `atol=0` for exact dyadic fractions)

## ADDED Requirements

### Requirement: Closed-loop architecture and telemetry ablation controls
The exposure model SHALL support asymmetric decoder width `decoder_dim` (projecting `dim` encoder memory to `decoder_dim` K/V per cross-attention block without modifying single-frame `denseViT5`), optional omission of direct DM command keys in PSF decoding (`psf_use_commands=False` with zero unused parameters), and zeroed-command telemetry control (`--command-mode zero` retaining all `12` command slots), while matching default `dev.py` `state_dict` bitwise when defaults are used.

#### Scenario: Asymmetric encoder-to-decoder cross-attention width and default bitwise parity
- **GIVEN** an exposure configuration with `dim=24, decoder_dim=16, heads=2` versus default `decoder_dim=None` on miniature `[B, T, 28, 28]` SHWFS frames (`electrons`), `[B, T, M]` DM commands, `[32, 32]` pupil, and `[B, Q, 3]` `1250/2200 nm` queries
- **WHEN** forward and backward passes execute and `partition_exposure_parameters` inspects trainable weights
- **THEN** `decoder_dim=16` produces `[B, T, 24]` encoder tokens, `[16, 24]` cross-attention `k_proj`/`v_proj` weights routed to `Muon` with finite gradients across all parameters, whereas `decoder_dim=None` matches `dev.py` `state_dict` keys and outputs bitwise (`rtol=0, atol=0`)

#### Scenario: Direct PSF command-key exclusion leaves zero unused parameters and preserves command-mode zero slots
- **GIVEN** an exposure model with `psf_use_commands=False` alongside a model run under `--command-mode zero` (`psf_use_commands=True`)
- **WHEN** a supervised loss is backpropagated on `psf_use_commands=False`, and `encode` runs under `--command-mode zero`
- **THEN** `psf_use_commands=False` omits `command_key_ids` from `state_dict()` so every trainable parameter receives a non-None gradient, while `--command-mode zero` feeds zeroed DM coefficients yet retains `[B, T, 12, dim]` command tokens and learned slot identities in both encoder and PSF decoder

### Requirement: Supervised exposure training, pretrained transfer, and checkpoint branching
Supervised `psfr train` SHALL fit and checkpoint training-set piston-free `phase_rms` (`1250 nm` `rad`), reject `sample_kind=='long_psf'` and shared train/val `exposure_dir` or `run_id`, draw `1` on-axis + `15` off-axis J/K pairs (`32` queries) per training visit, support `--pretrained-encoder` and `--branch-from` under WSD/DDP/`grad-accum`, and select `.best.pt` by canonical unweighted reference validation (`L_phase + L_hellinger + L_flux`) on a stratified panel.

#### Scenario: End-to-end supervised training with pretrained encoder transfer and .stable.pt consistency branching
- **GIVEN** miniature SPECULA train/val exposure directories (`2 ms` cadence, `1`-step DM lag, `residual_phase.npy` in `1250 nm` `rad`, `n_frames`-summed `psf_j.npy`/`psf_k.npy`, and `probe.npz` auxiliary telemetry) and a `psfr pretrain` checkpoint
- **WHEN** `psfr train` runs with `--pretrained-encoder` (preserving pretrained `TelemetryAdapter` `target_scale`) under `--schedule wsd` to produce `<stem>.stable.pt` and `<stem>.best.pt`, and a second run invokes `--branch-from <stem>.stable.pt` with `--consistency-weight 0.1` into a new `--checkpoint`
- **THEN** both runs complete with finite losses, bitwise-preserved pretrained `target_scale` buffers, valid resumed `Muon` + 2-group `AdamW` states, detached on-axis consistency updates in the branched run, and `<stem>.best.pt` selected strictly by unweighted `L_phase + L_hellinger + L_flux`

#### Scenario: Fail-fast rejection of long_psf exposures and shared run_id splits in supervised training
- **GIVEN** a manifest containing an exposure with `meta.json` `sample_kind == "long_psf"` (`5,000` frames) or a `--val-manifest` sharing `meta.json` `run_id` with `train.csv`
- **WHEN** `psfr train` initializes
- **THEN** startup raises `ValueError` naming the offending `sample_kind` or shared `run_id` before allocating optimizer updates, while manifests omitting `max_wind_mps` load cleanly

### Requirement: Wing and super-Nyquist spatial-frequency wide-field PSF evaluation
Closed-loop `psfr eval` SHALL encode each exposure once, decode phase once, and chunk-decode all `1,025` J/K fields (`1250/2200 nm`) to report piston-free phase RMS and signed piston (`rad`), flux error, centroid error (`mas`), 1D radial `dex` error across core (`<=2.44 lam/D`), AO-control (`<=16 lam/D`), and super-Nyquist (`>16 lam/D`) wings, 2D zone Hellinger + core/wing ellipticity `(e1, e2, R^2)`, radial MTF error, mean-PSF baseline, and GT propagation checks.

#### Scenario: Analytical sensitivity to super-Nyquist wing perturbations, radial MTF cutoff, and 2D wing ellipticity
- **GIVEN** synthetic step-mean J (`1250 nm`) and K (`2200 nm`) stamps on a `128 x 128` (`0.5 * lambda / D`, `D = 7.92223 m`) grid where candidate A perturbs only outer seeing wings at `r > 16 lambda/D` (`> 32 px`) by `+25%` (`0.0969 dex`) or stretches outer wings along `+x` (`e1 > 0`), and candidate B matches ground truth
- **WHEN** wing and spatial-frequency evaluation metrics are computed
- **THEN** candidate A's `super_nyquist_wings` radial `dex` error matches `log10(1.25)` (`atol=1e-4`) while `core` (`<=2.44 lam/D`) and `ao_control` (`2.44..16 lam/D`) radial `dex` errors remain `0.0` (`atol=1e-7`), anisotropic `+x` wing stretching strictly increases wing `e1` (`> 0`) and 2D `super_nyquist_wings` Hellinger error even if azimuthally rescaled, and radial MTF vanishes beyond `u = D / lambda` (`atol=1e-6`)

#### Scenario: Standalone ground-truth Fraunhofer propagation audit and stratified summary/NPZ output
- **GIVEN** miniature SPECULA exposures whose on-axis (`field_ids == -1`) J and K stamps equal `n_frames * integrated_on_axis_psf(residual_phase)` alongside off-axis stamps across `[-10.5", +10.5"]^2` and distinct `meta.json` `run_id`s
- **WHEN** `psfr eval` runs both standalone with `--check-gt-propagation` (without `--checkpoint`) and with a trained `--checkpoint` plus `--train-manifest`
- **THEN** standalone `--check-gt-propagation` exits `0` with near-zero on-axis propagation Hellinger/flux discrepancy (`atol=1e-6`), model evaluation writes `summary.json` and `metrics.npz` stratified by band (`J`, `K`), zone (`on_axis`, `off_axis`, `inner_field <= 7.5"`, `outer_field > 7.5"`), and `run_id` alongside the training-mean PSF baseline, and omits raw prediction cubes unless `--save-predictions` is passed
