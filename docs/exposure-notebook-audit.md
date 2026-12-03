# Auditing the PSF-reconstruction transformer notebook

Choose the check that exercises the change. For any edit to a running notebook, first read the affected cell and its dependencies. Write the change through marimo-pair and verify it in a fresh call. The [live editing procedure](marimo-editor-recovery.md) covers source synchronization, Markdown replacement, and persistence.

| Change | Verification |
|---|---|
| Prose | Compare the intended literal with the editable source and saved cell. Render the literal and compare it with the full displayed output. |
| Model or experiment caller | Identify the smallest input that distinguishes the requested behavior, then exercise the affected caller. Run `pytest -v tests/test_closedloop_psf.py` from the repository root to verify all closed-loop physics invariants, `ultimate-project psfr {pretrain, profile}` CLI smoke checks, and `dev.py` parity. For pretraining or checkpoint changes, also exercise the affected training or resume path. |
| Encoder attention schedule | Run `pytest -v tests/test_closedloop_psf.py -k "dev_notebook or attention_schedule"`. This runs the thin `dev.py` notebook and traces the actual PyTorch block inputs at 1, 3 and 12 pairs for both interleaved and omega. |
| Explicit whole-notebook review | Inventory the cells, execute the current live document, and inspect each source, status, and output. Compare static Markdown with its full render and displayed check results with fresh function calls. Compare the parsed saved cells and their order with the live document, then run the saved notebook in a fresh process with `python -c 'from dev import app; app.run()'`. |

Trace an affected configuration setting through its callers, examples and training recipe. For instance, a change to PSF decoder depth should be visible in the number of cross-attention calls made by a field query and in the depth reported by the profiler.

## What to check in this model

| Part | Observable behavior |
|---|---|
| Encoder configuration | `encoder_pairs=P` produces exactly P frame blocks and P cross-frame blocks. The last block exchanges information across frames. |
| Science decoder depths | `phase_depth` counts the on-axis decoder blocks. Each of the `psf_depth` field-query blocks reads the same encoder memory and passes its updated query to the next block. |
| Interleaved attention | With one exposure of three frames, four lit spots, two command tokens and four registers per frame, each frame block sees shape `[3,10,dim]`. Each global block sees `[1,30,dim]`. |
| Omega attention | At the 12-pair baseline, cross-frame stages 2, 6 and 10 see `[1,12,dim]` for that fixture. The remaining nine see `[1,30,dim]`. Check that spot and command vectors bypass the register-only block and that the following frame block receives the updated registers. |
| Science outputs | The encoder preserves illuminated spot identities and the applied commands. Each 7 × 7 detector patch corresponds to an 8 × 8 pupil query at native sampling. A constant predicted phase survives on the illuminated pupil. A pinhole has uniform normalized focal intensity and the cropped flux is `stamp² / fft_size²`. A field query decoded alone agrees with the same query in a batch. |
| Pretraining | The two schedules use the same wind-tube and telemetry masking rules. Altering hidden pixels or hidden applied commands changes their reconstruction losses while leaving predictions identical at fixed weights and mask. An auxiliary reading enters full global attention once at its acquisition time. |

Use `encoder.attention_schedule()` when a caller needs the ordered blocks. The underlying `encoder.frame_blocks` and `encoder.exchange_blocks` `ViT5Block` banks are uniformly initialized (`LayerScale(1e-4)`, `trunc_normal_(std=0.02)`, zero linear bias) with no mid-stack normalization and symmetric exit `RMSNorm` across `subapertures`, `commands`, and `context`. The baseline is 12 pairs at `dim=144` with six heads, three phase blocks and one PSF block. When a scientific decision changes one of these expectations, update the observation, its regression check, and the training recipe together.

For a profiler change, the following small example uses two PSF blocks, one phase block and the optional propagation loss.

```sh
python -m ultimate_project psfr profile --cpu-smoke --encoder-pairs 3 \
  --dim 16 --heads 2 --phase-depth 1 --psf-depth 2 --consistency --steps 1
```

Report the fixture and observed result. If the editor still shows stale source, follow the discrepancy procedure even when the saved notebook passes the check.
