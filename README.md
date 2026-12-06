# Ultimate Project — SHWFS Wavefront & Closed-Loop PSF Reconstruction

Research codebase for the PhD project of **Matias Marambio-Jimenez** ([more info on the PhD program](https://guas-astronomy.jp/Students/index.html)) on new methods of PSF reconstruction for wide-field adaptive optics on [ULTIMATE-Subaru](https://sites.google.com/naoj.org/ultimate-subaru/home), building on **Marambio-Jimenez et al. (SPIE 2026)**, *"Performance of attention-based deep-learning models in Shack-Hartmann wavefront sensor measurements"*, together with the closed-loop multi-frame PSF-reconstruction transformer (`PSFReconstructionTransformer`) and frozen-flow MultiMAE pretrainer (`TubeMaskPretrainer`).

> **Note on SPIE 2026 linear baselines**: The modal MAP linear reconstructors, TWCoG slope estimator, and 3-field noise-decomposition benchmark from the SPIE 2026 study are preserved on the `spie2026-refactor` branch (with the original prototype on `spie2026`). Active branches focus exclusively on neural reconstructors.

## Overview & Architectures

`ultimate_project` supports two optical regimes on `cpu`, `mps`, and `cuda` (including multi-GPU DDP):

### 1. Single-Frame Open-Loop SHWFS Neural Reconstructors

| `--model` | Architecture / Method | Notes |
| --- | --- | --- |
| `vit` | `denseViT5` (`ViT5encoder` + `ViT5decoder`) | Non-aliased Fourier + 2D RoPE attention with register tokens (`decoder_depth=3`, zeroed outside pupil); trained with hybrid Muon + AdamW |
| `unet` | `DensePhaseUNet` | Residual U-Net with GroupNorm + subpixel upsampling (`base_ch=18`), output masked to valid pupil pixels; trained with AdamW |

### 2. Subaru/ULTIMATE Closed-Loop Multi-Frame PSF Reconstruction (`psfr`)

- **`PSFReconstructionTransformer`** (`ultimate_project.models`): Encodes `T = 100` consecutive `224 × 224` SHWFS frames (`electrons` at $700\text{ nm}$, `asinh`-compressed over illuminated subapertures of the `256 × 256` pupil) paired with `1`-step delayed applied `702`-mode DM commands (`12` command tokens/frame) and optional asynchronous `TelemetryAdapter` streams via `12` alternating frame/cross-frame pairs (`interleaved` or VGGT-$\Omega$ `omega` register attention), decoding `[B, T, 256, 256]` J-band (`1250 nm`) residual phase in radians and frame-order-invariant `[B, Q, 128, 128]` wide-field ($\pm 10.5''$, `1250/2200 nm`) PSF stamps with optional `512 × 512` Fraunhofer on-axis consistency.
- **`TubeMaskPretrainer`** (`ultimate_project.models`): Frozen-flow wind-tube MultiMAE self-supervised pretraining masking subaperture tubes of duration $\mathrm{clamp}(\lfloor 2d/(v_{\max}\Delta t) + 0.5 \rfloor, 1, T)$ alongside Dirichlet-budgeted DM/auxiliary telemetry masking and block-scoped hybrid `Muon + AdamW`.
- Interactive walkthrough notebook: root [`dev.py`](dev.py) (thin Marimo notebook importing directly from `ultimate_project`). See [`docs/specula-training-recipe.md`](docs/specula-training-recipe.md) and [`docs/specula-simulation.md`](docs/specula-simulation.md) for physical conventions and cluster recipes.

## Package Layout

```text
dev.py                    # Thin Marimo walkthrough notebook for closed-loop PSFR
paper_companion/          # Standalone Vite + Vue 3 interactive digital-paper companion
presentation/             # 60-minute Slidev AO seminar deck & reproducible figure scripts
src/ultimate_project/
├── __init__.py
├── __main__.py           # `python -m ultimate_project` entry point
├── cli.py                # Subcommand CLI (`train`, `eval`, `lr-range`, `sobol-sweep`, `psfr {index, pretrain, train, eval, profile, lr-range, sobol-sweep, probes, render-paper}`)
├── optics/               # Subaru pupil, Nyström+QR von Kármán KL modes, Fraunhofer propagation (`propagation.py`)
├── data/                 # Two-tuple WebDataset loaders (`loaders.py`) & SPECULA exposure/timestamp readers (`specula.py`)
├── models/               # `denseViT5`, `DensePhaseUNet`, `PSFReconstructionTransformer` (`psfr.py`), `TubeMaskPretrainer` (`psfr_pretrain.py`)
├── training/             # Single-frame loop, hybrid Muon+2-group AdamW, WSD schedules (`schedules.py`), PSFR losses/runners/telemetry
├── evaluation/           # Single-frame `rmse`/`klvariance` (`runners.py`) & closed-loop 2,050-query wing/MTF suite (`psfr_eval.py`)
└── visualization/        # ViT attention rollout, query-sliced probe bundles (`psfr_probes.py`), 7-figure PDF/PNG/MP4 renderer (`digital_paper.py`)
```

## Installation

Install in editable mode from the repository root (Python `>= 3.11`; `torch.optim.Muon` in PyTorch 2.7+ is required for `vit` and closed-loop `psfr` training/profiling):

```bash
pip install -e ".[dev]"
```

Optional extras cover the interactive Marimo walkthrough notebook [`dev.py`](dev.py) and local digital-paper `.mp4`/image rendering (`psfr render-paper`):

```bash
pip install -e ".[notebook]"   # marimo
pip install -e ".[paper]"      # pillow, imageio-ffmpeg
```

This exposes both `ultimate-project` and `python -m ultimate_project`.

## Physical Constants & Units

- **Telescope pupil**: Subaru `AO188+IRCS` analytic pupil on a `320 × 320` grid ($D = 7.92223\text{ m}$, secondary $2.59767\text{ m}$, spider offset $1.278\text{ m}$, angle $51.75^\circ$, thickness $0.224\text{ m}$), or loaded from `--pupil-path`.
- **Turbulence prior (von Kármán KL basis)**: $r_0(500\text{ nm}) = 0.118\text{ m}$, $L_0 = 20.0\text{ m}$, 2,500 piston-free orthonormal modes synthesized via CPU `float64` `64 × 64` eigendecomposition + Nyström extension + QR orthonormalization.
- **WFS wavelength**: $\lambda_{\text{WFS}} = 0.658\ \mu\text{m}$ for single-frame OOPAO shards ($700\text{ nm}$ for closed-loop SPECULA exposures).
- **Phase & OPD units**: Stored single-frame shard targets are radians at $0.658\ \mu\text{m}$ and converted on load to optical path difference (OPD) in $\mu\text{m}$ via $\text{OPD}_{\mu\text{m}} = \phi_{\text{rad}} \cdot \frac{0.658}{2\pi}$.
- **Metrics**:
  - Training/validation loss: pupil-masked MSE over valid pixels (`pupil > 0`) without piston removal.
  - Evaluation metrics: per-sample piston-removed pupil variance $\sigma^2$ ($\mu\text{m}^2$), $\text{RMSE} = \sqrt{\sigma^2}$ ($\mu\text{m}$), and Maréchal Strehl ratio $S = \exp\!\left(-\sigma^2 (2\pi / 0.658)^2\right)$.

## External OOPAO WebDataset Shard Contract

Single-frame shards are standard `.tar` archives generated externally with OOPAO containing 2-tuple samples (any extra keys in legacy shards are ignored):

- `frame.npy`: `uint16`, shape `[8 * N_subap, 8 * N_subap]` (with `N_subap` in `{8, 16, 20, 32}`)
- `phase.npy`: `float32`, shape `[1, 320, 320]`, wavefront phase in radians at $0.658\ \mu\text{m}$

Neural models (`vit`, `unet`) standardize input frames using `wds_stats.txt`, which must start with a single line formatted as:

```text
Mean: 123.456, Std: 78.901
```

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

### 2. Evaluate (`rmse`, `klvariance`)

Piston-removed RMSE and Maréchal Strehl evaluation:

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

### 4. Closed-Loop Multi-Frame PSFR (`psfr {index, pretrain, profile, lr-range, sobol-sweep, train, eval, probes, render-paper}`)

Zero-untar indexing of sharded SPECULA `.tar` observation trees into stratified `80/10/10` `train.csv`, `val.csv`, `test.csv` manifests plus `obs_stats_and_offsets.npz` byte offsets and per-observation `float64` normalization statistics:

```bash
ultimate-project psfr index "/cfca-work/${USER}/specula-psfr/observations" \
  --output-dir manifests/specula_600obs
```

Closed-loop exponential LR-range finder and Slurm-array 3D scrambled Sobol `(lr, beta1, weight_decay)` sweep (`--objective {supervised,pretrain}`, writing `psfr_lr_range.csv`, `psfr_lr_suggestion.json`, atomic per-trial `traces/trial_XXXX.csv` + `trials/trial_XXXX.json`, and ranked `psfr_sobol_summary.csv`):

```bash
ultimate-project psfr lr-range manifests/specula_600obs/train.csv \
  --val-manifest manifests/specula_600obs/val.csv \
  --objective supervised \
  --val-windows-per-obs 2 \
  --lr-test-steps 200 \
  --outdir sweeps/psfr_supervised \
  --tb-logdir runs/tb/lr_range_supervised

ultimate-project psfr sobol-sweep manifests/specula_600obs/train.csv \
  --val-manifest manifests/specula_600obs/val.csv \
  --objective supervised \
  --val-windows-per-obs 2 \
  --qr-draws 16 \
  --sweep-steps 200 \
  --trial-index "${SLURM_ARRAY_TASK_ID:-0}" \
  --outdir sweeps/psfr_supervised \
  --tb-logdir runs/tb/sobol_supervised

ultimate-project psfr sobol-sweep --aggregate-only --outdir sweeps/psfr_supervised
```

MultiMAE frozen-flow wind-tube pretraining on a SPECULA exposure CSV manifest (`wsd` schedule with optional `--max-steps`, hybrid `Muon + AdamW`, DDP / `--grad-accum`, `--save-every-steps` + `SIGUSR1` mid-epoch checkpointing, and `run_id`-disjoint validation):

```bash
ultimate-project psfr pretrain train.csv \
  --val-manifest val.csv \
  --encoder-attention interleaved \
  --subaperture-pitch-m 0.24757 \
  --frame-chunk 50 \
  --save-every-steps 250 \
  --epochs 10 \
  --checkpoint checkpoints/psfr_interleaved.pt \
  --tb-logdir runs/tb/psfr_interleaved
```

Supervised wide-field PSF and J-band residual phase training (with optional `--pretrained-encoder` transfer, `--save-every-steps` / `SIGUSR1` mid-epoch `--resume`, `--max-steps` WSD horizons, `--tb-logdir` rank-0 TensorBoard streaming, and `--branch-from <stem>.stable.pt` optical consistency branching):

```bash
ultimate-project psfr train train.csv \
  --val-manifest val.csv \
  --pretrained-encoder checkpoints/psfr_interleaved.best.pt \
  --frame-chunk 25 \
  --save-every-steps 250 \
  --epochs 20 \
  --checkpoint checkpoints/psfr_supervised.pt \
  --tb-logdir runs/tb/psfr_supervised
```

Live TensorBoard monitoring over SSH localhost port-forwarding from NAOJ CfCA `g00` (binding strictly to `127.0.0.1` with bounded `OMP_NUM_THREADS=1`, 30 s Lustre polling, `ssh -t` disconnect teardown, and a 2-hour auto-timeout—never persistent login-node daemons):

```bash
ssh -t -o ExitOnForwardFailure=yes -o ServerAliveInterval=60 \
  -L 6006:127.0.0.1:16006 "${CFCA_USER:-$USER}@g00.cfca.nao.ac.jp" \
  'OMP_NUM_THREADS=1 exec timeout 2h "/cfca-work/${USER}/.venvs/tb/bin/tensorboard" \
    --logdir "/cfca-work/${USER}/specula-psfr/runs/tb" \
    --host 127.0.0.1 --port 16006 --reload_interval 30 \
    --samples_per_plugin "images=8,scalars=1000" --load_fast=false'
```

Wide-field `2,050`-query J/K wing (`dex`), 2D zone Hellinger, quadrupole ellipticity, radial MTF, and ground-truth Fraunhofer propagation evaluation:

```bash
ultimate-project psfr eval val.csv \
  --checkpoint checkpoints/psfr_supervised.best.pt \
  --train-manifest train.csv \
  --check-gt-propagation \
  --output-dir psfr_eval_results/val
```

Exposure capacity profiling (`--cpu-smoke`, `--mps-bf16`, or `--cluster-profile` on CUDA):

```bash
ultimate-project psfr profile --cpu-smoke --dim 16 --heads 2 --encoder-pairs 1 --phase-depth 1 --psf-depth 1 --steps 1 --consistency
python -m ultimate_project psfr profile --cluster-profile --encoder-attention omega --profile-frames 100
```

Cluster-safe (`< 100 MB`, zero-FFmpeg/Node) query-sliced probe bundle export and local 7-figure journal `.pdf`/`.png`/`.mp4` + Vue 3 web companion rendering:

```bash
ultimate-project psfr probes --demo --output-dir probe_bundle
ultimate-project psfr render-paper probe_bundle \
  --output-dir paper_output/figures \
  --companion-dir paper_companion/public/bundle
```

## Companion Web App & Seminar Deck

- **Digital-Paper Web Companion ([`paper_companion/`](paper_companion))**: Standalone Vite + Vue 3 interactive article consuming `paper_companion/public/bundle` (`cd paper_companion && npm install && npm run dev`).
- **AO Team Seminar ([`presentation/`](presentation/README.md))**: 60-minute Slidev deck and reproducible 300 DPI figure scripts (`cd presentation && npm install && npm run dev`).

## Running Tests

```bash
pytest -v           # fast default suite on CPU/MPS
pytest -v -m ""     # include @pytest.mark.slow full 320x320 CPU KL synthesis
```
