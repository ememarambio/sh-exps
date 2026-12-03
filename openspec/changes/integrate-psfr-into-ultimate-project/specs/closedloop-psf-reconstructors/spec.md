# Spec Delta

## ADDED Requirements

### Requirement: Native ultimate_project package integration and state_dict parity
The closed-loop exposure transformer (`[B, T, 224, 224]` `electrons` at `700 nm`, `[B, T, 702]` DM commands, `[B, Q, 3]` `±10.5 arcsec` `1250/2200 nm` queries -> `[B, Q, 128, 128]` PSFs and `[B, T, 256, 256]` `1250 nm` `rad` phase), MultiMAE pretrainer, propagator, losses, SPECULA readers, and block-scoped `Muon + AdamW` partitioners SHALL import directly from `ultimate_project` without `marimo`, matching `dev.py` bitwise (`rtol=0, atol=0`) and keeping single-frame `MODEL_CHOICES` intact.

#### Scenario: Acyclic zero-marimo package imports and single-frame registry preservation
- **GIVEN** a Python process with `marimo` unavailable (`sys.modules["marimo"] = None`)
- **WHEN** `ultimate_project.models`, `ultimate_project.optics`, `ultimate_project.training`, and `ultimate_project.data` are imported in any order (`models` before `training` and `training` before `models`)
- **THEN** all imports succeed without circular or `marimo` import errors, `ultimate_project.models` exposes `PSFReconstructionTransformer`, `ExposureConfig`, `ExposureMemory`, `TelemetryAdapter`, and `TubeMaskPretrainer`, and single-frame `MODEL_CHOICES` remains `("vit", "unet", "map_twcog", "map_crlb")`

#### Scenario: Exact state_dict and bitwise numerical parity with thin dev.py notebook
- **GIVEN** a fixed RNG seed and synthetic `[B, T, 28, 28]` `electrons`, `[B, T, M]` applied DM commands, `[32, 32]` calibrated pupil amplitude, and `[B, Q, 3]` `1250/2200 nm` field queries
- **WHEN** `PSFReconstructionTransformer` and `TubeMaskPretrainer` are instantiated via `ultimate_project.models` versus via the thin root `dev.py` notebook and evaluated on identical inputs
- **THEN** `state_dict()` key sets and tensor shapes match exactly, encoded memories, `phase_j_rad`, `psf` stamps, `512 x 512` Fraunhofer propagation outputs (preserving Parseval unit-flux conservation and piston invariance), and supervised/pretraining losses match bitwise (`rtol=0, atol=0`), and all four `dev.py` smoke checks plus `1, 3, 12`-pair `interleaved` and `omega` attention schedule traces pass under `pytest`

## MODIFIED Requirements

### Requirement: Frozen-flow wind-tube MultiMAE pretraining and DM delay verification
Pretraining SHALL mask subapertures in `clamp(floor(2 * pitch_m / (cadence_s * v_max_mps) + 0.5), 1, T)` tubes with Dirichlet-budgeted DM/auxiliary masking (`source_dropout` in `[0, 1]`) and zero leakage, inject `K`-only `[-1, 1]^2` Fourier (`pos_gain=1.0`) and modality/slot key embeddings (`V` unshifted) while preserving 1D time RoPE (`t_q` vs `t_k`) and unit query `pos_gain`, and verify `time_ticks - dm_command_time_ticks == delay_steps * step_ticks` (`2 ms` default).

#### Scenario: Frozen-flow crossing-time tube scaling and zero hidden-target leakage
- **GIVEN** subaperture pitch `pitch_m > 0`, cadence `cadence_s > 0`, and maximum wind speed `v_max_mps >= 0`
- **WHEN** hidden spot pixels (`+100 electrons`) and hidden DM/auxiliary readings (`+100` units) are perturbed on the masked targets
- **THEN** tube length equals `T` for `v_max_mps == 0` and `clamp(floor(2 * pitch_m / (cadence_s * v_max_mps) + 0.5), 1, T)` for `v_max_mps > 0`, predictions on hidden targets remain bitwise identical (`rtol=0, atol=0`), and reconstruction losses strictly increase

#### Scenario: Rejection of zero-delay controller commands via command timestamps
- **GIVEN** an exposure directory containing `time_ticks.npy` at `2,000,000 ns` (`2 ms`) cadence and `dm_command_time_ticks.npy`
- **WHEN** `dm_command_time_ticks.npy` equals `time_ticks.npy` (`0`-step delay, matching `controller_commands.npy` instead of `1`-step delayed `dm_commands.npy`) or disagrees with the configured delay
- **THEN** exposure loading raises a `ValueError` before training starts

#### Scenario: K-only spatial and modality key conditioning with unshifted values and preserved 1D time RoPE
- **GIVEN** a MultiMAE pretrainer with visible subaperture, DM command, and optional auxiliary context keys alongside hidden spot and telemetry queries
- **WHEN** cross-attention key spatial/modality embeddings (`spot_type`, `command_key_ids`, `context_type`, and 2D pupil `FourierPosEmbed` indexed by `mask.visible` with `pos_gain == 1.0`, plus `query_position.pos_gain == 1.0`) are perturbed under normal weights versus with `q_proj.weight == 0` (uniform attention weights over all visible keys), or when key/query frame timestamps are shifted identically by a constant offset
- **THEN** perturbing key spatial/modality embeddings changes pretrainer predictions under normal weights (`max abs diff > 0`) while leaving cross-attention outputs invariant (`atol=1e-6`) when `q_proj.weight == 0` (proving values `V` remain unshifted), and shifting all query and key frame timestamps by a common integer offset leaves predictions invariant within `float32` tolerance (`atol=1e-5`)

#### Scenario: End-to-end miniature CPU CLI smoke execution of pretraining, profiling, and notebook checks
- **GIVEN** synthetic miniature SPECULA exposure directories on disk with valid `shwfs_frames.npy` (`electrons`), `dm_commands.npy`, `pupil.npy`, `time_ticks.npy` (`2,000,000 ns` cadence), and `1`-step delayed `dm_command_time_ticks.npy`
- **WHEN** `ultimate-project psfr pretrain` executes a 1-epoch CPU run followed by a `--resume` 2-epoch run, `ultimate-project psfr profile --cpu-smoke --steps 1 --consistency` executes, and `pytest` runs the `dev.py` notebook and `1, 3, 12`-pair schedule verification tests
- **THEN** every CLI and test exits cleanly (`0`) with finite losses, valid saved/resumed hybrid `Muon + AdamW` checkpoint artifacts (`optimizers={"muon", "adamw"}`), valid JSON profiler telemetry, passing physical smoke assertions, and no standalone `scripts/` directory remaining in the repository
