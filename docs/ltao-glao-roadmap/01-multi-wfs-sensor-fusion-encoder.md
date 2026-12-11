# 01 — Multi-WFS + Low-Order NGS Sensor Fusion Encoder (LTAO & GLAO)

## 1. Physical Motivation

In SCAO, one on-axis NGS SHWFS measures the full wavefront (including tip-tilt) along `(0, 0)`. Moving to **LTAO (`4 LGS + LO TT`)** and **ULTIMATE-Subaru WFI GLAO (`8 LGS + LO TT`)** introduces four new physical effects that the encoder and `ExposureMemory` must represent:

1. **LGS Tip-Tilt Indeterminacy & Asynchronous Low-Order (LO) NGS Sensors**: Upward and downward laser propagation cancels atmospheric tip-tilt on LGS SHWFSs (and sodium-layer altitude drift corrupts LGS focus). True sky tip-tilt and plate-scale modes come solely from `1–4` off-axis Natural Guide Star (NGS) low-order sensors running at potentially different integration times (`100–500 Hz`, depending on NGS magnitude) and off-axis sky positions $\boldsymbol{\theta}_{\text{LO}, k}$.
2. **Finite Sodium Altitude (`h_Na ~ 90 km * sec z`) & Cone Effect (Focal Anisoplanatism)**: An LGS at zenith-corrected distance $H_{\text{Na}} = h_{\text{Na}}\sec z$ samples an atmospheric layer at altitude $h_l$ inside a compressed cone radius $D(1 - h_l / H_{\text{Na}})$ centered at $h_l \boldsymbol{\theta}_w$.
3. **Perspective LGS Spot Elongation**: From off-launch-axis subapertures $\mathbf{r}_a$, the finite sodium thickness ($\Delta h_{\text{Na}} \approx 10\text{ km}$) elongates SHWFS spots radially away from the laser launch telescope position $\mathbf{r}_{\text{launch}}$ by up to `1"–2.5"`, creating anisotropic subaperture noise covariance $\Sigma_{\text{WFS}}(\mathbf{r}_a, w)$ (`CRLB` noisy along the elongation axis, sharp perpendicular to it).
4. **Token Volume Scaling (`8x` Spatial Tokens on CfCA A100-40GB)**:
   - SCAO (`1 WFS`): `788` subaps -> `~816` tokens/frame (`81,600` tokens across `T = 100`).
   - LTAO (`4 WFS`): `4 x 788 = 3,152` subaps -> `~3,200` tokens/frame (`320,000` tokens across `T = 100`).
   - GLAO (`8 WFS`): `8 x 788 = 6,304` subaps -> `~6,400` tokens/frame (`640,000` tokens across `T = 100`).
   Full `interleaved` `[B, 640000, dim]` space-time attention is quadratic and infeasible on 40GB GPUs; structured factorized schedules are mandatory.

---

## 2. Proposed `ExposureMemory` & Input Schema Extensions

Extend `ExposureMemory` with backward-compatible optional sensor-geometry fields (defaulting to single on-axis NGS `(0, 0), cone_factor = 1.0` for SCAO checkpoints):

- `subapertures`: `[B, T, N_wfs * A, dim]` (or `[B, T, N_wfs, A, dim]` flattened cleanly for SDPA).
- `patch_ids`: `[B, T, N_wfs * A]` pupil lattice index `0..patch_grid^2 - 1` (or physical pupil coordinates `subap_pupil_xy_m: [N_wfs * A, 2]`).
- `wfs_sky_xy_arcsec`: `[B, N_wfs, 2]` guide-star sky coordinates $(\theta_{w,x}, \theta_{w,y})$ in `arcsec` (`(0, 0)` for SCAO).
- `wfs_inv_altitude_m`: `[B, N_wfs]` inverse guide-star range $1 / H_{\text{gs}, w}$ in $\text{m}^{-1}$ (`0.0` for $\infty$-range NGS; $\cos z / 90{,}000\text{ m}$ for LGS).
- `low_order_tokens` / `context`: `[B, N_lo, dim]` tokenized LO NGS tip-tilt/focus readings with fractional timestamps `lo_frame_times [B, N_lo]`, sky coordinates `lo_sky_xy_arcsec [B, N_lo, 2]`, and estimated SNR / photon flux `lo_flux_e [B, N_lo]`.

### LGS Spot-Elongation Conditioning in the Patch Embedder
Concatenate static or elevation-dependent subaperture geometry channels `(dx_launch / D, dy_launch / D)` (vector from laser launch position to subaperture center $\mathbf{r}_a$, zero for NGS) or add a lightweight linear conditioning vector to the `7 x 7` `asinh`-compressed subaperture patch embedding so the ViT stem immediately knows the radial elongation axis and noise anisotropy of every LGS subaperture without hardcoding a hand-crafted centroiding covariance.

---

## 3. Factorized Hierarchical Attention Schedule for CfCA A100-40GB

To keep `N_wfs = 4..8`, `T = 100` within `< 35 GiB` on CfCA A100-40GB GPUs without enlarging hidden width `dim = 256`:

1. **Intra-WFS Spatial Stage (`O(N_wfs * A^2)`)**: Run local `2D-RoPE` frame attention *within each individual WFS pupil* (`[B * T * N_wfs, A + R_wfs, dim]`, `A = 788`), costing only `4x` or `8x` linear scaling (not `16x` or `64x` quadratic scaling!).
2. **Cross-WFS Tomographic Frame Fusion (`O((N_wfs * R_wfs + N_cmd + N_lo_t)^2)` or Subaperture-Aligned Cross-WFS Stage)**:
   - Exchange information across the `N_wfs` sensors at frame $t$ via per-WFS spatial registers (`R_wfs = 16..32` registers per WFS + `12` DM command tokens + time-interpolated/nearest LO NGS tip-tilt tokens), plus `2` sparse full-frame cross-WFS stages (`[B * T, N_wfs * A + ..., dim]` under FlashAttention-2 with activation checkpointing, which is only `6,400 x 6,400` per frame = `< 2 ms` in `bf16` FlashAttention-2!).
3. **Register-Only `omega` Temporal Exchange Across `T = 100` (`O((T * N_reg)^2)`)**:
   - Eliminate `interleaved` `[640000 x 640000]` full-exposure temporal attention completely for LTAO/GLAO; use `omega` temporal attention over `N_reg = 32..64` virtual tomographic registers per frame (`3,200..6,400` total sequence length across `T = 100`) combined with asynchronous `context` (`LO NGS` fractional timestamps via 1D temporal RoPE).

---

## 4. Multi-WFS MultiMAE Pretraining (`TubeMaskPretrainer`)

- **Cross-WFS Wind-Shadow Masking**: In LTAO/GLAO, an upper-layer wind tube masked in WFS $w_1$ crosses WFS $w_2$'s line of sight at a predictable parallax lag $\Delta\mathbf{r} = h_l(\boldsymbol{\theta}_{w_2} - \boldsymbol{\theta}_{w_1})$.
- Add **WFS-dropout (`1` whole WFS masked at random in `20%` of pretraining steps)** alongside wind-tube masking: forcing the encoder to reconstruct hidden WFS $w_k$'s spot frames from the remaining `N_wfs - 1` LGSs + DM commands + LO NGS tip-tilt directly pretrains **3D atmospheric tomography** from unlabeled telemetry before Stage-2 PSF supervision even begins!
