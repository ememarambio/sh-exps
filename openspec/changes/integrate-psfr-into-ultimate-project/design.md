# Design

## Context

See `proposal.md` for motivation and the delta specs under `specs/` for behavioral contracts.

`src/ultimate_project/` currently houses the SPIE 2026 single-frame open-loop SHWFS wavefront reconstruction benchmark (`vit`, `unet`, `map_twcog`, `map_crlb` operating on `[B, 1, 8*N_subap, 8*N_subap]` standardized counts at `658 nm` -> `[B, 1, 320, 320]` OPD in `um` from WebDataset `.tar` shards), while the closed-loop multi-frame Subaru/ULTIMATE PSF-reconstruction transformer (`PSFReconstructionTransformer`), MultiMAE pretrainer (`TubeMaskPretrainer`), Fraunhofer propagator (`integrated_on_axis_psf`), and supervised losses (`supervised_losses`) live inside the root Marimo notebook `dev.py`, driven by `scripts/{pretrain_specula,profile_specula_exposure,check_exposure_notebook}.py`.

The two optical regimes differ fundamentally in physical units, sampling geometry, and data interfaces:
- **Subaru/ULTIMATE closed-loop exposure regime**: Telescope aperture $D = 7.92223\text{ m}$ sampled on a `256 x 256` static amplitude pupil (`32 x 32` tiles of `8 x 8` samples, projected subaperture pitch $d = D / 32 = 0.24757\text{ m}$); `T = 100` consecutive `224 x 224` SHWFS detector frames in `electrons` (`7 x 7` pixels per subaperture at $\lambda_{\text{WFS}} = 700\text{ nm}$, $\Delta t = 2\text{ ms}$) paired with `1`-step delayed applied `702`-mode DM commands; outputs `[B, T, 256, 256]` unwrapped on-axis residual phase in `rad` at `1250 nm` (J-band) and `[B, Q, 128, 128]` step-mean focal-plane PSF stamps across $\pm 10.5''$ at `1250/2200 nm` cropped symmetrically from `512 x 512` ($0.5\lambda / D$) Fraunhofer grids, plus frozen-flow MultiMAE wind tubes of duration $\mathrm{clamp}(\lfloor 2d / (v_{\max} \Delta t) + 0.5 \rfloor, 1, T)$.
- **SPIE 2026 single-frame benchmark regime**: `320 x 320` Subaru `AO188+IRCS` pupil, `658 nm` OPD in `um`, and a strictly four-model registry (`MODEL_CHOICES == ("vit", "unet", "map_twcog", "map_crlb")`).

Both regimes share PyTorch transformer primitives (`ViT5encoder`, `ViT5Block`, `FourierPosEmbed`, `LayerScale`, `MLP`, `RotaryEmbedding`, `rotate_half`) and hybrid `Muon + AdamW` infrastructure, so the closed-loop stack belongs natively inside `src/ultimate_project/` without conflating the two data/factory contracts.

## Goals / Non-Goals

**Goals:**
- Distribute `dev.py` and `scripts/*` cleanly across existing `src/ultimate_project/{optics,models,data,training}/` subpackages with a strictly acyclic import graph and zero runtime `marimo` dependency.
- Preserve 100% `state_dict` key/shape compatibility and bitwise numerical parity (`rtol=0, atol=0`) with `dev.py` for both `PSFReconstructionTransformer` and `TubeMaskPretrainer`.
- Provide unified nested CLI subcommands `ultimate-project psfr pretrain` and `ultimate-project psfr profile` while removing `scripts/` and keeping `dev.py` as a thin Marimo walkthrough notebook importing directly from `ultimate_project`.
- Keep all PyTorch layers accelerated (fused SDPA kernels, native `nn.RMSNorm`, vectorized `torch.fft.fft2`) and all numerical/precision guards intact across `cpu`, `mps`, and `cuda`.

**Non-Goals:**
- Introducing separate encoder vs. decoder hidden dimensions (`decoder_dim` ablation noted in `docs/specula-training-recipe.md`); `ExposureConfig` remains single-`dim` (`dim=144` baseline) so this extraction stays a pure refactor.
- Building a production supervised SPECULA exposure training or held-out wide-field evaluation driver (`ultimate-project psfr train` / `psfr eval`); those belong in a dedicated follow-up change.
- Modifying `MODEL_CHOICES`, `build_model()`, `denseViT5`, `DensePhaseUNet`, MAP linear reconstructors, or SPIE 2026 `.pt` checkpoint formats.

## Decisions

### 1. Acyclic Subpackage Layout and Circular-Import Prevention
- **Decision**: Extract components into existing `src/ultimate_project/` subpackages with a strict DAG:

```text
  optics/propagation.py (leaf: torch)
          ^
          |
  models/densevit.py <-- models/psfr.py <-- models/psfr_pretrain.py
                              |  (lazy import inside on_axis_consistency)
                              v
  data/specula.py        training/psfr_losses.py (leaf: math, torch)
          ^                       ^
          |                       |
          +---- training/psfr_runners.py ----> training/optimizers.py
                         ^
                         |
                      cli.py  (psfr {pretrain, profile})
```

  - `src/ultimate_project/optics/propagation.py`: `calibrated_amplitude`, `integrated_on_axis_psf` (re-exported in `ultimate_project.optics`).
  - `src/ultimate_project/models/psfr.py`: `ExposureConfig`, `ExposureMemory`, `FrameGroup`, `CommandFrameEncoder`, `TelemetryAdapter`, `InterleavedExposureEncoder`, `PupilPatchQueries`, `OnAxisPhaseDecoder`, `PSFCrossAttention`, `PSFQueryBlock`, `FieldPSFDecoder`, `psf_spatial_softmax`, `PSFReconstructionTransformer`, plus helpers (`illuminated_subapertures`, `detector_spots`, `omega_register_stages`, `exchange_registers`, `apply_frame_block`, `exchange_global`, `telemetry_times`, `select_rows`, `validate_readings`).
  - `src/ultimate_project/models/psfr_pretrain.py`: `WindTubeMask`, `sample_wind_tubes`, `sample_modality_counts`, `partition_readings`, `KeyPosRotaryCrossAttention`, `KeyPosRotaryCrossBlock`, `TelemetryReadout`, `TubeMaskPretrainer`.
  - `src/ultimate_project/models/__init__.py`: Re-export `PSFReconstructionTransformer`, `ExposureConfig`, `ExposureMemory`, `TelemetryAdapter`, and `TubeMaskPretrainer` while leaving `MODEL_CHOICES` and `build_model()` unchanged.
  - `src/ultimate_project/data/specula.py`: `read_exposures`, `exposure_frames`, `validate_command_timestamps`, `exposure_readings`, `training_scales`, `batch_tensor` (re-exported in `ultimate_project.data`).
  - `src/ultimate_project/training/psfr_losses.py`: `normalize_psf_stamps`, `psf_hellinger_flux_losses`, `supervised_losses` (re-exported in `ultimate_project.training`).
  - `src/ultimate_project/training/optimizers.py`: Add `partition_exposure_parameters`, `build_exposure_optimizers`, `partition_pretrainer_parameters`, and `build_pretrainer_optimizers` alongside single-frame `split_muon_adamw_params` / `build_optimizers`.
  - `src/ultimate_project/training/psfr_runners.py`: `encoder_training_settings`, `check_mps_bf16`, `run_psfr_pretrain`, `run_psfr_profile` (re-exported in `ultimate_project.training`).
- **Circular-Import Mitigation**: `ultimate_project/training/__init__.py` eagerly imports `trainer.py`, which imports `from ultimate_project.models import build_model`. If `models/psfr.py` imported `ultimate_project.training.psfr_losses` at module top level, importing `ultimate_project.models` first would immediately trigger a circular import. Therefore `PSFReconstructionTransformer.on_axis_consistency()` imports `psf_hellinger_flux_losses` lazily inside the method body (called at most once per step when on-axis optical consistency is requested), guaranteeing that importing `ultimate_project.models` and `ultimate_project.training` succeeds in either order.
- **Alternatives considered**:
  - Consolidating all closed-loop classes, propagation, and losses into one 750-line `models/psfr.py` or a separate `src/ultimate_project/psfr/` subpackage (rejected in favor of matching existing domain boundaries across `optics/`, `models/`, `data/`, and `training/`).
  - Adding `"psfr"` to `MODEL_CHOICES` / `build_model()` (rejected: breaks the four-model single-frame contract in `wavefront-reconstructors` and `tests/test_models.py`, and conflates incompatible single-frame vs. multi-frame tensor signatures).

### 2. Two-Regime Hybrid `Muon + AdamW` Parameter Partitioning
- **Decision**: Keep single-frame `split_muon_adamw_params` untouched in `training/optimizers.py` and add dedicated block-scoped partitioners and builders for closed-loop models:
  - `partition_exposure_parameters(model)` and `build_exposure_optimizers(model, ...)`: assign hidden 2D `nn.Linear` weight matrices inside `encoder.attention_schedule()`, `phase_decoder.blocks`, and `psf_decoder.blocks` to `torch.optim.Muon(lr=2e-4, momentum=0.95, weight_decay=0.05, adjust_lr_fn="match_rms_adamw")`, and all remaining trainable parameters to `torch.optim.AdamW(lr=2e-4, betas=(0.9, 0.95), weight_decay=0.05)`.
  - `partition_pretrainer_parameters(trainer)` and `build_pretrainer_optimizers(trainer, ...)`: assign hidden 2D `nn.Linear` weight matrices inside `encoder.frame_blocks`, `encoder.exchange_blocks`, `trainer.cross`, and `trainer.source_heads[*].cross` to `Muon` and all remaining trainable parameters to `AdamW` with identical hyperparameters and disjoint 100% parameter coverage.
- **Physical & Conditioning Rationale**: Single-frame `split_muon_adamw_params` routes *every* 2D `nn.Linear` weight to `Muon`. Applying that rule to `PSFReconstructionTransformer` or `TubeMaskPretrainer` would send input/key/query embeddings (`command_proj`, `TelemetryAdapter.projection`, `PupilPatchQueries.projection`, `FourierPosEmbed.proj`, `FieldPSFDecoder.embed`) and degenerate/rectangular readout heads (`phase_head`, `psf_decoder.image` `[16384, dim]`, `psf_decoder.flux` `[1, dim]`, `readout`, `source_heads[*].output`) through Newton-Schulz orthogonalization, distorting physical flux/phase readouts and violating the `closedloop-psf-reconstructors` optimizer specification.
- **Alternatives considered**: Replacing `split_muon_adamw_params` with a unified heuristic (rejected: risks changing single-frame SPIE 2026 training dynamics and existing `test_training.py` assertions).

### 3. PyTorch Acceleration, Precision Strategy, and Physical Invariants
- **Decision**: Preserve all PyTorch accelerated primitives and mixed-precision guards verbatim during extraction:
  - **Attention & Normalization**: Use fused `F.scaled_dot_product_attention` (wrapped in `sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION])` on CUDA in `run_psfr_pretrain` and `run_psfr_profile` so ~104,000-token global attention never materializes a 121 GiB dense score matrix), native `nn.RMSNorm` (`Pre-RMSNorm`, per-head `QK-RMSNorm`, symmetric exit `RMSNorm`), `LayerScale(1e-4)`, `trunc_normal_(std=0.02)` / zero-bias linear init, and unit `pos_gain = 1.0` on spatial `FourierPosEmbed` tables.
  - **Precision & Stability Guards**: Keep parameters and optimizer states in `float32` under `bfloat16` autocast (`cuda` / `mps`); promote `psf_spatial_softmax` logits to `>= float32` with peak-zeroed `torch.log1p` normalization to prevent peak gradient underflow at diffraction-limited contrast; evaluate `supervised_losses` and `psf_hellinger_flux_losses` strictly in `float32` with `eps=1e-12` squared Hellinger shape distance, per-frame target-piston demeaning over `pupil > 0`, and fail-fast `ValueError` checks on negative or `sum > 1.0 + 1e-4` PSF stamps; evaluate `integrated_on_axis_psf` in `float32` (preserving `float64` when requested) using `torch.complex` `512 x 512` `torch.fft.fft2` + `fftshift`, full-grid unit-flux normalization before `[192:320, 192:320]` cropping, and fail-fast pupil validation.
- **Physical Grounding**: All invariants tie directly to Subaru/ULTIMATE closed-loop optics—exact Parseval unit-flux conservation, Airy ring radius on circular/annular apertures, signed tip/tilt focal displacement and `1250 / 2200` wavelength scaling, Maréchal Strehl regime $\exp(-\sigma_\phi^2)$, dark-subaperture exclusion, frame-order permutation symmetry of time-integrated PSFs, `1`-step (`2 ms`) DM command lag verification, and frozen-flow crossing-time wind-tube masking without hidden-target leakage.

### 4. Unified `ultimate-project psfr {pretrain, profile}` CLI and `scripts/` Removal
- **Decision**: Extend `src/ultimate_project/cli.py` with a nested `psfr` subparser (`dest="psfr_command"`, `required=True`) exposing:
  - `ultimate-project psfr pretrain`: preserves every argument from `scripts/pretrain_specula.py` (`manifest`, `--checkpoint`, `--encoder-attention`, `--max-wind-mps`, `--subaperture-pitch-m`, `--cadence-s`, `--command-delay-steps`, `--mask-fraction`, `--source-dropout`, `--telemetry-source`, `--max-targets`, `--dim`, `--heads`, `--encoder-pairs`, `--epochs`, `--seed`, `--device` defaulting to `"auto"` via `resolve_device` while accepting explicit `"cuda"`/`"mps"`/`"cpu"`, `--resume`).
  - `ultimate-project psfr profile`: preserves every argument from `scripts/profile_specula_exposure.py` (`--dim`, `--heads`, `--encoder-pairs`, `--encoder-attention`, `--profile-frames`, `--phase-depth`, `--psf-depth`, `--frame-chunk`, `--steps`, `--consistency`, and mutually exclusive `--cpu-smoke` | `--cluster-profile` | `--mps-bf16`).
  - Delete `scripts/pretrain_specula.py`, `scripts/profile_specula_exposure.py`, and `scripts/check_exposure_notebook.py` (removing the empty `scripts/` directory). Fold `check_exposure_notebook.py`'s `1, 3, 12`-pair `interleaved`/`omega` schedule trace and `dev.py` smoke checks into `tests/test_closedloop_psf.py`.
- **Alternatives considered**:
  - Flat `psfr-pretrain` / `psfr-profile` subcommands (rejected: nested `psfr` groups future `psfr train` and `psfr eval` cleanly alongside single-frame `train` and `eval`).
  - Keeping thin wrapper scripts under `scripts/` (rejected: eliminates duplicated entry points and aligns all SLURM and local workflows onto `ultimate-project` / `python -m ultimate_project`).

### 5. Thin `dev.py` Marimo Notebook and Optional Dependency Hygiene
- **Decision**:
  - Retain root `dev.py` as a concise Marimo notebook keeping all explanatory prose cells and the four interactive smoke-check cells (`smoke_check`, `interleaved_check`, `omega_check`, `pretraining_check`), replacing all inline model/optics/loss/pretraining definitions and the `spec_from_file_location` hack with direct imports from `ultimate_project.{models.densevit, models.psfr, models.psfr_pretrain, optics.propagation, training.psfr_losses}`.
  - Add `notebook = ["marimo"]` under `[project.optional-dependencies]` in `pyproject.toml`, keeping `dev = ["pytest"]` lightweight for cluster and CI installs.
  - Rewire `tests/test_closedloop_psf.py` to import all classes and functions directly from `ultimate_project.*`; isolate the lightweight Marimo cell runner strictly to a dedicated `dev.py` parity/smoke test so `pytest` verifies `dev.py` even when `marimo` is not installed.

## Risks / Trade-offs

- [Circular import between `ultimate_project.models` and `ultimate_project.training`] → Mitigated by keeping `optics/propagation.py`, `data/specula.py`, and `training/psfr_losses.py` leaf modules, lazily importing `psf_hellinger_flux_losses` inside `PSFReconstructionTransformer.on_axis_consistency`, and testing both import orders (`models` then `training`, and `training` then `models`) in `pytest`.
- [Breaking existing SLURM job scripts or docs invoking `python -m scripts.*`] → Mitigated by updating every CLI command in `README.md`, `docs/specula-training-recipe.md`, `docs/specula-simulation.md`, and `docs/exposure-notebook-audit.md` in the same change and documenting the migration explicitly in `proposal.md`.
- [Subtle `state_dict` or initialization drift during extraction from `dev.py`] → Mitigated by keeping class names, attribute names, buffer names, and initialization order identical and verifying exact `state_dict` keys/shapes and bitwise outputs (`rtol=0, atol=0`) across `ultimate_project` and thin `dev.py`.
- [Cluster environments without `marimo` installed] → Mitigated by declaring `notebook = ["marimo"]` separately from `dev = ["pytest"]` and adding a unit test asserting `ultimate_project.*` imports cleanly with `sys.modules["marimo"] = None`.

## Migration Plan

1. Extract leaf modules (`optics/propagation.py`, `training/psfr_losses.py`, `data/specula.py`) and verify analytical physics and timestamp guards under `pytest`.
2. Extract `models/psfr.py`, `models/psfr_pretrain.py`, `models/__init__.py` re-exports, and `training/optimizers.py` block-scoped hybrid partitioners; verify acyclic imports, zero-`marimo` isolation, and all model/pretraining invariants.
3. Add `training/psfr_runners.py` and nested `ultimate-project psfr {pretrain, profile}` CLI subcommands in `cli.py`; add `notebook = ["marimo"]` in `pyproject.toml`; slim `dev.py` to thin `ultimate_project` imports; remove `scripts/`; rewire `tests/test_closedloop_psf.py` and `tests/test_cli.py`.
4. Synchronize `README.md` and `docs/*`, then run `openspec validate integrate-psfr-into-ultimate-project --type change --strict` and the full `pytest -v` test suite.
