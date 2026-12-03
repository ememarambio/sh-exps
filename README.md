# Ultimate Project — SHWFS Wavefront & Closed-Loop PSF Reconstruction

Codebase for **Marambio-Jimenez et al. (SPIE 2026)**, *"Performance of attention-based deep-learning models in Shack-Hartmann wavefront sensor measurements"*, together with the Subaru/ULTIMATE closed-loop multi-frame PSF-reconstruction transformer (`PSFReconstructionTransformer`) and frozen-flow MultiMAE pretrainer (`TubeMaskPretrainer`).

## Overview & Architectures

`ultimate_project` supports two optical regimes on `cpu`, `mps`, and `cuda` (including multi-GPU DDP):

### 1. SPIE 2026 Single-Frame Open-Loop SHWFS Benchmark

| `--model` | Architecture / Method | Notes |
| --- | --- | --- |
| `vit` | `denseViT5` (`ViT5encoder` + `ViT5decoder`) | Fourier + 2D RoPE attention with register tokens (`decoder_depth=3`, zeroed outside pupil); trained with hybrid Muon + AdamW |
| `unet` | `DensePhaseUNet` | Residual U-Net with GroupNorm + bilinear upsampling (`base_ch=18`), output masked to valid pupil pixels; trained with AdamW |
| `map_twcog` | `SHWFSModalMAPLiveReconstructor` (`CRLB=False`) | Thresholded WCoG (`threshold_sigma=3.0`, `threshold_fraction=0.05`) + regularized modal MAP |
| `map_crlb` | `SHWFSModalMAPLiveReconstructor` (`CRLB=True`) | Thresholded WCoG + Cramér–Rao lower bound noise-covariance modal MAP |

### 2. Subaru/ULTIMATE Closed-Loop Multi-Frame PSF Reconstruction (`psfr`)

- **`PSFReconstructionTransformer`** (`ultimate_project.models`): Encodes `T = 100` consecutive `224 × 224` SHWFS frames (`electrons` at $700\text{ nm}$, `asinh`-compressed over illuminated subapertures of the `256 × 256` pupil) paired with `1`-step delayed applied `702`-mode DM commands (`12` command tokens/frame) and optional asynchronous `TelemetryAdapter` streams via `12` alternating frame/cross-frame pairs (`interleaved` or VGGT-$\Omega$ `omega` register attention), decoding `[B, T, 256, 256]` J-band (`1250 nm`) residual phase in radians and frame-order-invariant `[B, Q, 128, 128]` wide-field ($\pm 10.5''$, `1250/2200 nm`) PSF stamps with optional `512 × 512` Fraunhofer on-axis consistency.
- **`TubeMaskPretrainer`** (`ultimate_project.models`): Frozen-flow wind-tube MultiMAE self-supervised pretraining masking subaperture tubes of duration $\mathrm{clamp}(\lfloor 2d/(v_{\max}\Delta t) + 0.5 \rfloor, 1, T)$ alongside Dirichlet-budgeted DM/auxiliary telemetry masking and block-scoped hybrid `Muon + AdamW`.
- Interactive walkthrough notebook: root [`dev.py`](dev.py) (thin Marimo notebook importing directly from `ultimate_project`). See [`docs/specula-training-recipe.md`](docs/specula-training-recipe.md) and [`docs/specula-simulation.md`](docs/specula-simulation.md) for physical conventions and cluster recipes.

## Package Layout

```text
dev.py                    # Thin Marimo walkthrough notebook for closed-loop PSFR
src/ultimate_project/
├── __init__.py
├── __main__.py           # `python -m ultimate_project` entry point
├── cli.py                # Subcommand CLI (`train`, `eval`, `lr-range`, `sobol-sweep`, `psfr {pretrain, profile}`)
├── optics/               # Subaru pupil, Nyström+QR von Kármán KL modes, Fraunhofer propagation (`propagation.py`)
├── data/                 # WebDataset decoding/loaders & SPECULA exposure/timestamp readers (`specula.py`)
├── models/               # denseViT5, DensePhaseUNet, MAP/TCoG, `PSFReconstructionTransformer` (`psfr.py`), `TubeMaskPretrainer` (`psfr_pretrain.py`)
├── training/             # Single-frame loop, block-scoped Muon+AdamW, supervised PSFR losses (`psfr_losses.py`), PSFR runners (`psfr_runners.py`)
├── evaluation/           # Pupil-masked/piston-removed metrics, RMSE, noisetest, klvariance
└── visualization/        # Training progress plots & ViT attention rollout / Q2S maps
```

## Installation

Install in editable mode from the repository root (Python `>= 3.11`; `torch.optim.Muon` in PyTorch 2.7+ is required for `vit` and closed-loop `psfr` training/profiling):

```bash
pip install -e ".[dev]"
```

To open or run the interactive Marimo walkthrough notebook [`dev.py`](dev.py), also install the optional notebook extra:

```bash
pip install -e ".[notebook]"
```

This exposes both `ultimate-project` and `python -m ultimate_project`.

## Physical Constants & Units

- **Telescope pupil**: Subaru `AO188+IRCS` analytic pupil on a `320 × 320` grid ($D = 7.92223\text{ m}$, secondary $2.59767\text{ m}$, spider offset $1.278\text{ m}$, angle $51.75^\circ$, thickness $0.224\text{ m}$), or loaded from `--pupil-path`.
- **Turbulence prior (von Kármán KL basis)**: $r_0(500\text{ nm}) = 0.118\text{ m}$, $L_0 = 20.0\text{ m}$, 2,500 piston-free orthonormal modes synthesized via CPU `float64` `64 × 64` eigendecomposition + Nyström extension + QR orthonormalization.
- **WFS wavelength & noise**: $\lambda_{\text{WFS}} = 0.658\ \mu\text{m}$, detector readout noise $\sigma_{\text{RON}} = 1.6\text{ e}^-/\text{pix}$.
- **Phase & OPD units**: Stored shard targets are radians at $0.658\ \mu\text{m}$ and converted on load to optical path difference (OPD) in $\mu\text{m}$ via $\text{OPD}_{\mu\text{m}} = \phi_{\text{rad}} \cdot \frac{0.658}{2\pi}$.
- **Metrics**:
  - Training/validation loss: pupil-masked MSE over valid pixels (`pupil > 0`) without piston removal.
  - Evaluation metrics: per-sample piston-removed pupil variance $\sigma^2$ ($\mu\text{m}^2$), $\text{RMSE} = \sqrt{\sigma^2}$ ($\mu\text{m}$), and Maréchal Strehl ratio $S = \exp\!\left(-\sigma^2 (2\pi / 0.658)^2\right)$.

## External OOPAO WebDataset Shard Contract

Shards are standard `.tar` archives generated externally with OOPAO:

- **2-field samples** (used by `train`, `lr-range`, `sobol-sweep`, and `eval --eval-mode {rmse,klvariance}`):
  - `frame.npy`: `uint16`, shape `[8 * N_subap, 8 * N_subap]` (with `N_subap` in `{8, 16, 20, 32}`)
  - `phase.npy`: `float32`, shape `[1, 320, 320]`, wavefront phase in radians at $0.658\ \mu\text{m}$
- **3-field samples** (required for `eval --eval-mode noisetest`, and tolerated by 2-field loaders):
  - `frame.npy`: noisy SHWFS detector frame (`uint16`, `[8 * N_subap, 8 * N_subap]`)
  - `signal_frame.npy`: noise-free SHWFS reference frame (`uint16`, `[8 * N_subap, 8 * N_subap]`)
  - `phase.npy`: ground-truth phase in radians (`float32`, `[1, 320, 320]`)

Deep-learning models (`vit`, `unet`) standardize input frames using `wds_stats.txt`, which must start with a single line formatted as:

```text
Mean: 123.456, Std: 78.901
```

MAP linear models (`map_twcog`, `map_crlb`) operate on unstandardized detector photon counts and do not require `--stats-path`.

## CLI Usage

### 1. Train (`vit` or `unet`)

```bash
ultimate-project train \
  --model vit \
  --n-subaps 32 \
  --shards "/data/train/shard-{000000..000099}.tar" \
  --val-shards "/data/val/shard-{000000..000009}.tar" \
  --stats-path /data/wds_stats.txt \
  --epochs 50 \
  --steps-per-epoch 2000 \
  --batch-size 32 \
  --lr 3e-4 \
  --outdir checkpoints/vit_32
```

### 2. Evaluate (`rmse`, `noisetest`, `klvariance`)

Deep-learning RMSE evaluation:

```bash
ultimate-project eval \
  --eval-mode rmse \
  --model vit \
  --n-subaps 32 \
  --test-shards "/data/test/shard-{000000..000009}.tar" \
  --stats-path /data/wds_stats.txt \
  --weights-path checkpoints/vit_32/epoch-0049.pt \
  --output-dir test_results/vit_rmse
```

MAP noise decomposition (`noisetest`) with calibration & KL disk caching (pairs noisy MAP on `frame.npy` with a `signal=True` CRLB reference on `signal_frame.npy`):

```bash
ultimate-project eval \
  --eval-mode noisetest \
  --model map_twcog \
  --n-subaps 32 \
  --test-shards "/data/noisetest/shard-{000000..000009}.tar" \
  --calib-shards "/data/calib/shard-{000000..000009}.tar" \
  --kl-cache caches/kl_2500.pt \
  --map-cache caches/map_twcog_32.pt \
  --signal-map-cache caches/map_sig_crlb_32.pt \
  --output-dir test_results/map_twcog_noisetest
```

KL modal residual variance decomposition (`klvariance`, saving `kl_<model>.npy` and optional `kl_gt.npy`):

```bash
python -m ultimate_project eval \
  --eval-mode klvariance \
  --model unet \
  --n-subaps 32 \
  --test-shards "/data/test/shard-{000000..000009}.tar" \
  --stats-path /data/wds_stats.txt \
  --weights-path checkpoints/unet_32/epoch-0049.pt \
  --kl-cache caches/kl_2500.pt \
  --save-gt \
  --output-dir test_results/unet_kl
```

### 3. LR-Range Finder & Sobol Hyperparameter Sweep

```bash
ultimate-project lr-range \
  --model unet \
  --n-subaps 32 \
  --shards "/data/train/shard-{000000..000099}.tar" \
  --val-shards "/data/val/shard-{000000..000009}.tar" \
  --stats-path /data/wds_stats.txt \
  --outdir sweeps/unet_lr

ultimate-project sobol-sweep \
  --model unet \
  --n-subaps 32 \
  --shards "/data/train/shard-{000000..000099}.tar" \
  --val-shards "/data/val/shard-{000000..000009}.tar" \
  --stats-path /data/wds_stats.txt \
  --qr-draws 25 \
  --sweep-steps 800 \
  --outdir sweeps/unet_lr
```

### 4. Closed-Loop Multi-Frame PSFR (`psfr pretrain` & `psfr profile`)

MultiMAE frozen-flow wind-tube pretraining on a SPECULA exposure CSV manifest:

```bash
ultimate-project psfr pretrain train.csv \
  --encoder-attention interleaved \
  --subaperture-pitch-m 0.24757 \
  --epochs 10 \
  --checkpoint checkpoints/psfr_interleaved.pt
```

Exposure capacity profiling (`--cpu-smoke`, `--mps-bf16`, or `--cluster-profile` on CUDA):

```bash
ultimate-project psfr profile --cpu-smoke --dim 16 --heads 2 --encoder-pairs 1 --phase-depth 1 --psf-depth 1 --steps 1 --consistency
python -m ultimate_project psfr profile --cluster-profile --encoder-attention omega --profile-frames 100
```

## Running Tests

```bash
pytest -v           # fast default suite (~21s on CPU)
pytest -v -m ""     # include @pytest.mark.slow full 320x320 CPU KL synthesis
```
