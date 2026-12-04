# Spec Delta

## MODIFIED Requirements

### Requirement: Native ultimate_project package integration and state_dict parity
The closed-loop exposure transformer (`[B, T, 224, 224]` `electrons` at `700 nm`, `[B, T, 702]` DM commands, `[B, Q, 3]` `±10.5 arcsec` `1250/2200 nm` queries -> `[B, Q, 128, 128]` PSFs and `[B, T, 256, 256]` `1250 nm` `rad` phase), MultiMAE pretrainer, propagator, losses, SPECULA readers, and `Muon + AdamW` partitioners SHALL import from `ultimate_project` without `marimo`, matching `dev.py` bitwise (`rtol=0, atol=0`) with single-frame `MODEL_CHOICES == ("vit", "unet")`.

#### Scenario: Acyclic zero-marimo package imports and single-frame registry preservation
- **GIVEN** a Python process with `marimo` unavailable (`sys.modules["marimo"] = None`)
- **WHEN** `ultimate_project.models`, `ultimate_project.optics`, `ultimate_project.training`, and `ultimate_project.data` are imported in any order (`models` before `training` and `training` before `models`)
- **THEN** all imports succeed without circular or `marimo` import errors, `ultimate_project.models` exposes `PSFReconstructionTransformer`, `ExposureConfig`, `ExposureMemory`, `TelemetryAdapter`, and `TubeMaskPretrainer`, and single-frame `MODEL_CHOICES` equals `("vit", "unet")`

#### Scenario: Exact state_dict and bitwise numerical parity with thin dev.py notebook
- **GIVEN** a fixed RNG seed and synthetic `[B, T, 28, 28]` `electrons`, `[B, T, M]` applied DM commands, `[32, 32]` calibrated pupil amplitude, and `[B, Q, 3]` `1250/2200 nm` field queries
- **WHEN** `PSFReconstructionTransformer` and `TubeMaskPretrainer` are instantiated via `ultimate_project.models` versus via the thin root `dev.py` notebook and evaluated on identical inputs
- **THEN** `state_dict()` key sets and tensor shapes match exactly, encoded memories, `phase_j_rad`, `psf` stamps, `512 x 512` Fraunhofer propagation outputs (preserving Parseval unit-flux conservation and piston invariance), and supervised/pretraining losses match bitwise (`rtol=0, atol=0`), and all four `dev.py` smoke checks plus `1, 3, 12`-pair `interleaved` and `omega` attention schedule traces pass under `pytest`
