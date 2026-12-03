# Spec Delta

## RENAMED Requirements

- FROM: `### Requirement: Unified four-model selection and removal of legacy sparse prototype`
- TO: `### Requirement: Deep-learning single-frame model registry`

## MODIFIED Requirements

### Requirement: Deep-learning single-frame model registry
The single-frame model registry SHALL expose strictly the two neural reconstructor identifiers `("vit", "unet")` mapping `[B, 1, 8*N_subap, 8*N_subap]` standardized SHWFS frames (`N_subap` in `{8, 16, 20, 32}`) to `[B, 1, 320, 320]` OPD maps in `um` at `lambda_WFS = 0.658 um`, and MUST reject linear (`map_twcog`, `map_crlb`), legacy (`shvit`), or unused `subap_mask` arguments.

#### Scenario: Constructing each supported reconstructor by identifier
- **GIVEN** a `320 x 320` Subaru pupil amplitude map (`D = 7.92223 m`) and standardized input frames `[B, 1, 8*N_subap, 8*N_subap]`
- **WHEN** a caller requests a model in `("vit", "unet")` versus a removed identifier in `("map_twcog", "map_crlb", "shvit")` or passes `subap_mask`
- **THEN** `"vit"` and `"unet"` return finite `[B, 1, 320, 320]` OPD predictions in `um` masked to `0.0` outside the pupil (`atol=0`), while removed model names raise `ValueError` and `subap_mask` raises `TypeError`

## REMOVED Requirements

### Requirement: Thresholded weighted center-of-gravity slope estimation
**Reason**: Linear slope-based Shack-Hartmann centroiding (`sigma_RON = 1.6 e-/pix` TWCoG) is retired from active neural-reconstructor development and preserved on the `spie2026-refactor` branch.
**Migration**: Checkout `spie2026-refactor` (`3ae6c85`) for TWCoG slope estimation (`SHWFSWeightedCentroid`), or use `vit`, `unet`, or closed-loop `PSFReconstructionTransformer` on active branches.

### Requirement: Modal MAP linear reconstruction with TWCoG and CRLB covariances
**Reason**: Modal MAP linear baselines (`map_twcog`, `map_crlb`) and interaction-matrix WLS calibration are retired from the active package and archived on `spie2026-refactor`.
**Migration**: Checkout `spie2026-refactor` (`3ae6c85`) to calibrate or evaluate `map_twcog` and `map_crlb`, or evaluate `vit` and `unet` on active branches.
