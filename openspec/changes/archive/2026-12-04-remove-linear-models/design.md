# Design

## Context

See `proposal.md` for motivation and scope. Currently, `ultimate_project` combines two optical regimes:
1. The SPIE 2026 single-frame open-loop Subaru `AO188+IRCS` Shack-Hartmann benchmark (`lambda_WFS = 0.658 um`, `D = 7.92223 m`, `320 x 320` pupil), which mixes PyTorch neural reconstructors (`vit` / `denseViT5` and `unet` / `DensePhaseUNet`) with slope-based TWCoG + modal MAP linear baselines (`map_twcog`, `map_crlb`), unstandardized WebDataset loaders, and 3-field (`frame.npy`, `signal_frame.npy`, `phase.npy`) `noisetest` noise-decomposition pairing.
2. The closed-loop multi-frame `PSFReconstructionTransformer` and `TubeMaskPretrainer` (`lambda_WFS = 700 nm`, `1250/2200 nm` wide-field PSFs, SPECULA exposure telemetry).

Notably, commit `0bf373a` after `main` (`3ae6c85`) updated `FourierPosEmbed` in `densevit.py` to eliminate Nyquist aliasing for new models while scoping historical SPIE 2026 checkpoint loading to `DensePhaseUNet`. Consequently, `main` (`3ae6c85`) is the exact commit where the refactored SPIE 2026 benchmark—including MAP linear reconstructors, `noisetest`, and historical SPIE 2026 `denseViT5` checkpoints—is complete and self-contained.

## Goals / Non-Goals

**Goals:**
- Snapshot `main` (`3ae6c85`) onto `spie2026-refactor` (and `origin/spie2026-refactor`) while leaving `spie2026` (`1dadd48`) untouched.
- Remove `models/linear.py`, `data/decoding.py`, linear WebDataset loaders, `evaluate_noisetest`, and all MAP-only CLI/model/runner surface area cleanly without altering any `vit`, `unet`, or `psfr` `state_dict` keys or numerical behavior.
- Retain piston-free von Kármán Karhunen-Loève modal synthesis (`optics/kl_modes.py`: `r0 = 0.118 m` at `500 nm`, `L0 = 20 m`, up to `2,500` orthonormal modes) and `eval --eval-mode klvariance` for modal error analysis of neural wavefront predictions.

**Non-Goals:**
- Retiring single-frame neural `train`, `lr-range`, `sobol-sweep`, or `eval --eval-mode {rmse, klvariance}` workflows.
- Modifying closed-loop `PSFReconstructionTransformer`, `TubeMaskPretrainer`, Fraunhofer propagation, or SPECULA data readers (`data/specula.py`).
- Modifying `openspec/config.yaml` during planning (handled if needed outside explore capture).

## Decisions

1. **Cut `spie2026-refactor` at `main` (`3ae6c85`) and push to `origin`**
   - *Rationale*: `3ae6c85` is the archived head of `restructure-spie2026-codebase` before `0bf373a` changed `FourierPosEmbed` frequency bands and before closed-loop `psfr` modules landed. Pushing `origin/spie2026-refactor` guarantees the refactored linear baselines (`map_twcog`, `map_crlb`), `noisetest`, and SPIE 2026 ViT/U-Net checkpoint compatibility remain permanently reproducible after `feat/psfr-transformer` merges into `main`.
   - *Alternatives considered*: Relying solely on `spie2026` (`1dadd48`), which lacks the bug fixes and `src/` packaging from the restructure; or branching from `HEAD` (`f4b7438`), which mixes `psfr` and breaks historical SPIE 2026 `vit` checkpoints.

2. **Inline 2-field `(frame.npy, phase.npy)` decoding into `data/loaders.py` and delete `data/decoding.py`**
   - *Rationale*: Once `decode_triplet` (`signal_frame.npy`) and unstandardized `build_linear_*_loader` functions are removed, all single-frame WebDataset pipelines consume standardized `float32` 2-tuples `(frame, phase)` where `frame` is normalized via `(frame - mean) / std` and `phase` is scaled from `rad` at `0.658 um` to `OPD_um = phase_rad * (0.658 / (2 * pi))` in `float32`. Moving the ~20-line `.npy` byte decoder into `loaders.py` (while ignoring extra tar keys so existing 3-field `.tar` shards on disk still work seamlessly for `rmse` and `klvariance`) eliminates a redundant module and restricts `TupleTransform` strictly to 2-tuples.
   - *Alternatives considered*: Keeping `data/decoding.py` purely for `decode_pair` (unnecessary indirection with zero external callers in the repository) or removing WebDataset loaders altogether (would break single-frame `vit`/`unet` training and sweeps).

3. **Unify `MODEL_CHOICES = ("vit", "unet")`, drop dead `subap_mask`, and require `--stats-path` + `--weights-path` on CLI `eval`**
   - *Rationale*: Neural full-frame reconstructors (`denseViT5` using `8 x 8` patch projections over the `8*N_subap` detector and `DensePhaseUNet` masking outputs against the `320 x 320` pupil) do not perform subaperture slope thresholding (`T_k = 3 * sigma_RON + 0.05 * max(I_sub)`). `denseViT5.subap_mask` was registered with `persistent=False` and never read in `forward()`, so removing `subap_mask` from `denseViT5.__init__` and `build_model()` leaves `state_dict()` bitwise identical while removing the last conceptual tie to `compute_subap_mask` in `linear.py`. On `ultimate-project eval`, making both `--stats-path` and `--weights-path` `required=True` prevents silently evaluating random uninitialized weights when architecture override flags (e.g., `--encoder-depth`, `--base-ch`) are supplied, while `run_evaluation(..., model=...)` in Python continues to accept pre-instantiated `nn.Module` objects for fast unit tests.
   - *Alternatives considered*: Leaving `--weights-path` optional on CLI `eval` (error-prone now that weightless MAP models are gone).

4. **Preserve `float32` conditioning in retained `rmse` and `klvariance` evaluation**
   - *Rationale*: Under `bf16`/`fp16` `torch.autocast` on CUDA or MPS, forward passes of `vit` and `unet` run in reduced precision, whereas piston-removed pupil variance (`sigma^2 = mean(opl^2) - mean(opl)^2` over `pupil > 0`, `eps`-free two-moment reduction in `float32`), Maréchal Strehl (`exp(-sigma^2 * (2*pi / 0.658)^2)`), and batched least-squares projection (`_safe_lstsq` in `float32` with CPU fallback for MPS) onto the `float64`-eigendecomposed / `float32`-QR-orthonormalized von Kármán KL basis remain strictly `float32` to prevent catastrophic cancellation on sub-`0.1 um` wavefront residuals.

## Risks / Trade-offs

- **[Risk] Existing CLI scripts invoking `--model map_twcog|map_crlb`, `--eval-mode noisetest`, or MAP cache flags fail** → Mitigation: Documented as intentional **BREAKING** changes in `proposal.md` and `README.md`, with `argparse` immediately rejecting removed choices/flags and `spie2026-refactor` preserving the exact prior CLI.
- **[Risk] Existing 3-field `.tar` shards (`frame.npy`, `signal_frame.npy`, `phase.npy`) used for `rmse` or `klvariance` could fail if extra keys are rejected** → Mitigation: The inlined 2-field decoder in `loaders.py` reads `sample["frame.npy"]` and `sample["phase.npy"]` directly and ignores extra tar keys, verified by unit tests on both 2-field and 3-field synthetic shards.
- **[Risk] Removing `subap_mask` from `denseViT5` could affect checkpoint loading** → Mitigation: `subap_mask` was `persistent=False` (never serialized into `state_dict()`), and strict `state_dict` round-trip tests verify zero missing or unexpected keys.

## Migration Plan

1. Verify `spie2026` (`1dadd48`) is untouched, create branch `spie2026-refactor` at `main` (`3ae6c85`), and push `origin/spie2026-refactor`.
2. Delete `src/ultimate_project/models/linear.py` and `src/ultimate_project/data/decoding.py`, and update `models/`, `data/`, `evaluation/`, `cli.py`, `README.md`, and `tests/`.
3. Run `pytest` and `openspec validate --strict` to confirm all physical invariants, checkpoint compatibility checks, and CLI smoke tests pass.
