# Swarm Prompt: Implement `restructure-spie2026-codebase` (Carbon Coordinator + Hydrogen Workers)

> **Usage:** Ensure the chat model selector is set to **Gemini 4 Carbon**, then paste the `/swarm` block below directly into this chat.

---

```markdown
/swarm Orchestrate the full OpenSpec `apply` implementation of change `restructure-spie2026-codebase` in `/Users/marambio/repos/sh-exps`.

### 1. Model & Role Topology (Strict)
- **Coordinator (you):** Remain on **Carbon** (do not switch your own model). Act strictly as chief architect, wave scheduler, code/spec reviewer, and sole owner of `openspec/changes/restructure-spie2026-codebase/tasks.md` checkbox updates. Do not write feature modules yourself—delegate all implementation and testing to workers.
- **Workers (all invoked agents):** Must ALL run on **Hydrogen**. Before adding any worker, call `swarm(action="models", all=True)` to resolve the exact Hydrogen model identifier, and pass `model="<hydrogen-model-id>"` on every `swarm(action="add", ...)` call. Forbid workers from spawning sub-workers on any non-Hydrogen model.
- **Workspace mode:** Use `workspace="inherit"` for all workers (because `openspec/` is in `.git/info/exclude` and `32x32_shwfs/` is gitignored, isolated worktrees would not see the OpenSpec artifacts or local reference checkpoints). Prevent edit collisions by enforcing **strictly disjoint file-ownership allowlists** per wave.

### 2. Coordinator Initialization Sequence
1. Load the `swarm_pane` and `openspec-apply-change` skills first, and read `/Users/marambio/repos/sh-exps/AGENTS.md`.
2. Run `openspec status --change "restructure-spie2026-codebase" --json` and `openspec instructions apply --change "restructure-spie2026-codebase" --json`, then read all `contextFiles` (`proposal.md`, `design.md`, `tasks.md`, and all four `specs/*/spec.md` files).
3. Call `swarm(action="models", all=True)` to get the exact Hydrogen model name, and call `swarm(action="title", title="Apply restructure-spie2026-codebase")`.
4. Locate the active Python environment containing `torch`, `numpy`, `scipy`, `webdataset`, `poppy`, and `pytest` (check conda/mamba/uv/venv paths) so you can include the exact `<PYTHON>` and `<PYTEST>` binary paths in every Hydrogen worker brief.

### 3. Non-Negotiable Guardrails (Include in Every Worker Brief)
- **Do NOT touch out-of-scope paths:** Leave untracked SPECULA and local files (`dev.py`, `__marimo__/`, `scripts/`, `docs/`, `output/`, `32x32_shwfs/`, `test.ipynb`) completely untouched (read-only access to `32x32_shwfs/` is allowed solely for checkpoint/shard compatibility tests).
- **Do NOT edit `tasks.md`:** Only the Carbon coordinator updates `openspec/changes/restructure-spie2026-codebase/tasks.md`.
- **Keep legacy `ultimate_project/` read-only until Wave 4:** Workers in Waves 1–3 read existing files under `/Users/marambio/repos/sh-exps/ultimate_project/` as reference while writing exclusively to their assigned paths under `src/ultimate_project/` and `tests/`. Root `ultimate_project/` is deleted only in Wave 4 Task 5.2.
- **Scientific & checkpoint invariants:**
  - Preserve exact `nn.Module` hierarchy and `state_dict` parameter + persistent-buffer keys (`strict=True`) for `denseViT5` and `DensePhaseUNet` (reuse existing `decoder.query_embed.pupil_map` buffer for `denseViT5` outside-pupil zero masking; do not add new persistent buffers).
  - Specify and preserve physical units ($\lambda_{\text{WFS}} = 0.658\ \mu\text{m}$, phase shards in $\text{rad} \to \text{OPD}$ in $\mu\text{m}$, $D = 7.92223\text{ m}$ on $320 \times 320$, $r_0 = 0.118\text{ m}$, $L_0 = 20\text{ m}$, $\sigma_{\text{RON}} = 1.6\text{ e}^-/\text{pix}$).
  - Ensure `cpu`, `mps`, and `cuda` portability everywhere (no hardcoded `"cuda"` strings or unguarded `torch.cuda.*` calls; run `64x64` KL eigensolve in CPU `float64` and loss/metric reductions in `float32`).
  - Never train on full production datasets; use miniature synthetic fixtures in `pytest`.

### 4. Wave Execution Plan (Hydrogen Roster)

#### Wave 1 — Scaffolding & Environment (`1` Hydrogen worker)
- **`scaffolder`** (owns **Tasks 1.1, 1.2**):
  - Allowed write paths: `.gitignore`, `pyproject.toml`, empty package `__init__.py` skeletons under `src/ultimate_project/{,optics/,data/,models/,training/,evaluation/,visualization/}`, and `tests/__init__.py` (or `tests/conftest.py`).
  - Deliverables: Fix `.gitignore` (remove `**/.*`, add explicit ignores so `.gitignore` is no longer self-ignored while `32x32_shwfs/` and `test.ipynb` remain ignored), create `pyproject.toml` (`src` layout, `ultimate-project = "ultimate_project.cli:main"`), verify `git check-ignore` and `<PYTHON> -m pip install --no-build-isolation --no-deps -e .` (or `PYTHONPATH=src <PYTEST> --collect-only`).
  - Coordinator gate: Verify Tasks 1.1 & 1.2, mark `- [x]` in `tasks.md`, rerun `openspec instructions apply`, and `kill` `scaffolder`.

#### Wave 2 — Core Domain Subpackages in Parallel (`4` Hydrogen workers, disjoint files)
Spawn all four simultaneously on Hydrogen once Wave 1 is green:
- **`optics-data`** (owns **Tasks 2.1, 2.2, 2.3**):
  - Allowed write paths: `src/ultimate_project/optics/{__init__.py,pupil.py,kl_modes.py}`, `src/ultimate_project/data/{__init__.py,stats.py,transforms.py,decoding.py,loaders.py}`, `tests/test_optics.py`, `tests/test_data.py`.
  - Spec ref: `specs/shwfs-data-and-optics/spec.md` & `design.md` §§3, 5. Implement canonical $320 \times 320$ Subaru `AO188+IRCS` `poppy` pupil + `.npy` I/O, piston-free von Kármán KL synthesis + `.pt` cache, immutable `DatasetStats` dynamic `wds_stats.txt` parsing, `PhaseRadToMicrons(0.658)` (no `PhaseMicronsToRad`), and dual-schema `decode_pair`/`decode_triplet` WebDataset loaders (`partial=True` on eval loaders). Run `<PYTEST> tests/test_optics.py tests/test_data.py`.
- **`models-dl`** (owns **Tasks 3.1, 3.2**):
  - Allowed write paths: `src/ultimate_project/models/densevit.py`, `src/ultimate_project/models/unet.py`, `tests/test_models_dl.py`.
  - Spec ref: `specs/wavefront-reconstructors/spec.md` & `design.md` §2. Migrate `densevit.py` (`decoder_depth=3` default, mask outside `self.query_embed.pupil_map > 0.0` to `0.0` with zero new buffers, inline Eq. 4 RoPE `1e-4` vs $10^4$ doc, keep `AttentionExtractor`) and `unet.py` (`base_ch=18` default, delete `build_param_matched_unet`). Test shapes & outside-pupil zeros for $N_{\text{subap}} \in \{8, 16, 20, 32\}$ and `strict=True` `state_dict` loading (including `32x32_shwfs/{vit,unet}/epoch-0011.pt` when present). Run `<PYTEST> tests/test_models_dl.py`.
- **`models-map`** (owns **Task 3.3**):
  - Allowed write paths: `src/ultimate_project/models/linear.py`, `tests/test_models_map.py` (leave `models/__init__.py` for coordinator/Wave 3 after `models-dl` finishes, or coordinate via board after `models-dl` posts completion so `models/__init__.py` cleanly registers `{vit, unet, map_twcog, map_crlb}` without `shvit.py`).
  - Spec ref: `specs/wavefront-reconstructors/spec.md` & `design.md` §4. Remove duplicate `I_ref` buffer registration, `distance_matrix`, and duplicate `reconstruct_phase`; output `[B, 1, 320, 320]` OPD in $\mu\text{m}$ with outside-pupil `0.0` on `cpu`/`mps`/`cuda`; add optional `.pt` calibration caching (`I_ref`, `subap_mask`, `D`, `variances`). Run `<PYTEST> tests/test_models_map.py`.
- **`metrics-train-core`** (owns **Tasks 4.1, 4.2**):
  - Allowed write paths: `src/ultimate_project/evaluation/metrics.py`, `src/ultimate_project/training/{distributed.py,precision.py,optimizers.py,schedules.py,checkpoints.py}`, `tests/test_metrics.py`, `tests/test_training_core.py`.
  - Spec ref: `specs/single-frame-training-and-sweeps/spec.md`, `specs/wavefront-evaluation-and-cli/spec.md`, & `design.md` §§5–6. Implement `float32` pupil-masked training MSE + vectorized `B >= 1` piston-removed pupil MSE, RMSE, and Maréchal Strehl at $0.658\ \mu\text{m}$; fix `total_updates = ceil(steps_per_epoch / grad_accum) * epochs` and `1e-12` cooldown floor; remove `flops.py`, duplicate helpers, and hardcoded CUDA calls; support legacy checkpoint keys (`cumulativeflops`, `globalstep`, single `optimizer`). Run `<PYTEST> tests/test_metrics.py tests/test_training_core.py`.
- **Coordinator gate after Wave 2:** Inspect diffs & test runs, ensure `src/ultimate_project/models/__init__.py` exports all required classes + the 4-model factory (`vit`, `unet`, `map_twcog`, `map_crlb`), mark Tasks 2.1–2.3, 3.1–3.3, 4.1–4.2 `- [x]` in `tasks.md`, rerun `openspec instructions apply`, and `kill` completed Wave 2 workers.

#### Wave 3 — Training Loop, Sweeps, Visualization, & Evaluation Runners (`2` Hydrogen workers, disjoint files)
Spawn in parallel once Wave 2 passes:
- **`trainer-viz`** (owns **Task 4.3**):
  - Allowed write paths: `src/ultimate_project/visualization/{__init__.py,training_plots.py,attention.py}`, `src/ultimate_project/training/{__init__.py,trainer.py,lr_search.py}`, `tests/test_training_loop.py`, `tests/test_attention.py`.
  - Spec ref: `specs/single-frame-training-and-sweeps/spec.md` & `specs/wavefront-evaluation-and-cli/spec.md`. Implement single/DDP trainer + validation + LR-range + 3D scrambled Sobol sweep using pupil-masked MSE across `cpu`/`mps`/`cuda` (no `SHViT`, no `flops.py`, no `evaluate_dense_rmse_subset`, no `--constant-lr`) and `plot_q2s_attention` + `compute_attention_rollout`. Run `<PYTEST> tests/test_training_loop.py tests/test_attention.py`.
- **`eval-runners`** (owns **Task 4.4**):
  - Allowed write paths: `src/ultimate_project/evaluation/{__init__.py,runners.py}`, `tests/test_evaluation.py`.
  - Spec ref: `specs/wavefront-evaluation-and-cli/spec.md` & `design.md` §§4, 6. Implement dynamic-length `rmse`, `noisetest` (valid-pupil $\sigma^2_{\text{meas}}$ and `signal=True` CRLB noise-free reference pairing for `map_twcog`/`map_crlb`), and 2,500-mode `klvariance` on `cpu`/`mps`/`cuda` with zero dropped non-500 samples. Run `<PYTEST> tests/test_evaluation.py`.
- **Coordinator gate after Wave 3:** Verify tests, mark Tasks 4.3 & 4.4 `- [x]` in `tasks.md`, rerun `openspec instructions apply`, and `kill` Wave 3 workers.

#### Wave 4 — CLI, Docs, Legacy Cleanup, & Independent Audit (`2` Hydrogen workers, sequential)
1. **`cli-cleanup`** (owns **Tasks 5.1, 5.2**):
   - Allowed write/delete paths: `src/ultimate_project/{__init__.py,__main__.py,cli.py}`, `README.md`, `tests/test_cli.py`, and deletion of obsolete root `ultimate_project/` (`shvit.py`, `flops.py`, etc.).
   - Implement `argparse` subcommands `train`, `eval` (`--eval-mode {rmse,noisetest,klvariance}`), `lr-range`, and `sobol-sweep`; write `README.md` documenting shard schemas, `wds_stats.txt`, physical units, and CLI usage; delete root `ultimate_project/`; run full `<PYTEST>` suite.
2. **`qa-auditor`** (Hydrogen read-only verifier, spawned after `cli-cleanup` finishes):
   - Audit every requirement and scenario across all four `specs/*/spec.md` files and `design.md`, run full `<PYTEST>`, run `openspec validate "restructure-spie2026-codebase" --strict`, verify `32x32_shwfs/{vit,unet}/epoch-0011.pt` `strict=True` loading if present, and verify `git status --ignored --short` confirms `dev.py`, `__marimo__/`, `scripts/`, `docs/`, `output/`, `32x32_shwfs/`, and `test.ipynb` were untouched. Report any gap back on the board for immediate fix before sign-off.

### 5. Completion Criteria
Once `qa-auditor` signs off:
- Mark Tasks 5.1 & 5.2 `- [x]` in `tasks.md` and confirm `openspec instructions apply --change "restructure-spie2026-codebase" --json` reports `12/12` tasks complete (`state: "all_done"`).
- `kill` all remaining swarm workers so no idle workers remain.
- Report a concise verification summary (tests run, inputs, observed results, limitations). Do **not** archive the OpenSpec change or create a git commit until I review the completed work.
```
