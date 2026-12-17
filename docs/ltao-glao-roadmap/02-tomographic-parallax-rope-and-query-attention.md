# 02 — Tomographic Parallax 2D Axial RoPE, Query Self-Attention & Spider-Petal Basis

## 1. SCAO Baseline Landed in `UnifiedVeranFieldPSFDecoder` vs Multi-WFS LTAO/GLAO Parallax

In SCAO `VeranFieldPSFDecoder` (`--psf-head veran_otf`), `pupil_query_pos` encoded the `8 x 8` science query patches on the `1.25 D` padded box while `spot_pos_embed` encoded WFS subapertures on `[-1, 1]^2` (`1.0 D`), without 2D Axial RoPE inside decoder cross-attention.

In **SCAO `UnifiedVeranFieldPSFDecoder` (`--psf-head unified_otf`, landed in [psfr.py](../../src/ultimate_project/models/psfr.py))**, we established the co-registered physical pupil foundation:
- **Unshifted 2D pupil Axial RoPE (`alpha_h = 0`) with hoisted `(K_rot, V)`**: All `8 x 8` `1.25 D` spatial query patches are expressed in physical `32`-subaperture rotary units (`1.0` unit = `D / patch_grid`) co-registered directly with illuminated SHWFS subaperture keys, while summary query tokens, DM command keys, and scalar context keys receive identity `(0.0, 0.0)` rotary coordinates so `(K_rot, V)` hoists once per block per exposure independent of `Q_f`.
- **Smooth `4`-moment pupil patch conditioning**: Each `1.25 D` spatial query patch is conditioned on `[mean(A), mean(A^2), mean(A*dx), mean(A*dy)]`, smoothly encoding sub-patch spider orientation and gray edge apodization.
- **Combined `30`-mode QR Zernike + `3` `4`-connected spider-petal LWE basis + orthogonal `k_max = 64` Fourier branch**: Already landed in SCAO `unified_otf` (see §4 below).

Across a `1'–2'` LTAO field or `14' x 14'` (`±420"`) GLAO field, however, an atmospheric turbulence layer at altitude $h_l$ shifts laterally by up to several full Subaru diameters ($h_l = 10\text{ km}, \theta = 420'' \implies \Delta r \approx 20.4\text{ m} \approx 2.57 D$!):
- For science query patch $\mathbf{r}_p$ (in meters on M1) looking toward sky angle $\boldsymbol{\theta}_q$ (in radians), its beam intersects layer $h_l$ (at zenith angle $z$, slant altitude $H_l = h_l \sec z$) at meta-pupil coordinate:
  $$\mathbf{x}_{\text{sci}}(\mathbf{r}_p, \boldsymbol{\theta}_q; H_l) = \mathbf{r}_p + H_l\,\boldsymbol{\theta}_q$$
- For WFS $w$ pointed at $\boldsymbol{\theta}_w$ with inverse guide-star range $\eta_w = 1 / H_{\text{gs}, w}$ (`0` for NGS, `1 / (90 km * sec z)` for LGS), subaperture $\mathbf{r}_a$ intersects that same slant layer $H_l$ at cone-compressed meta-pupil coordinate:
  $$\mathbf{x}_{\text{wfs}}(\mathbf{r}_a, \boldsymbol{\theta}_w; H_l) = (1 - \eta_w H_l)\,\mathbf{r}_a + H_l\,\boldsymbol{\theta}_w$$

If `PSFCrossAttention` uses **relative 2D Axial RoPE** evaluated on these physical meter coordinates $(\mathbf{x}_{\text{sci}}, \mathbf{x}_{\text{wfs}})$, then the dot product between query head $h$ and key head $h$ depends strictly on the **exact tomographic overlap displacement** $\mathbf{x}_{\text{sci}} - \mathbf{x}_{\text{wfs}}$!

---

## 2. Per-Head Conjugation-Altitude 2D Axial RoPE (`densevit.py` & `PSFCrossAttention`)

1. **Shared Physical Meter Coordinate System**:
   - Express both `8 x 8` query patch centers $\mathbf{r}_p \in [-0.625 D, +0.625 D]^2$ (`1.25 D` box) and WFS subaperture centers $\mathbf{r}_a \in [-0.5 D, +0.5 D]^2$ (`1.0 D` pupil) in **meters** normalized by $D = 7.92223\text{ m}$ (fixing the `1.25 D` vs `1.0 D` Fourier frequency mismatch noted by `ai-scientist` in `#23` §3!).
2. **Learnable Nonnegative Slant Altitudes per Attention Head**:
   - Parameterize $H_{\text{head}} = H_{\max}\cdot\operatorname{sigmoid}(\alpha_{\text{head}})$ (initialized across canonical Maunakea `Cn^2` layers: e.g., `[0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0] km` across `8` heads, scaled by $\sec z$ when `zenith_angle_deg` is provided).
   - In `PSFCrossAttention`, rotate query sub-vectors by `RoPE_2D(r_p / D + (H_head / D) * theta_q)` and WFS key sub-vectors by `RoPE_2D((1 - eta_w * H_head) * (r_a / D) + (H_head / D) * theta_w)` (leaving non-spatial DM command and summary tokens unrotated, `RoPE_2D(0, 0) = I`).
   - Cost: **only `8` scalar parameters per decoder block (`24` parameters total!)**, compatible with 100% fused `F.scaled_dot_product_attention` because 2D Axial RoPE applies unary rotations to `Q` and `K` before SDPA!

---

## 3. Lightweight `8 x 8` Query Self-Attention in `PSFQueryBlock`

- In SCAO, every spatial query patch observes the single WFS pupil uniformly, so cross-attention + `320 x 320` Fourier bandlimiting gives seamless phase maps without query self-attention.
- In LTAO/GLAO, patch $p_1$ (left edge of Subaru pupil) may overlap WFS `#1` and `#3` at `h = 8 km`, while patch $p_2$ (right edge) overlaps WFS `#2` and `#4`. Adding a lightweight **per-field `65 x 65` self-attention sublayer** (`[B * T * Q_c, 65, dec_dim]`, tiny `65`-token sequence length -> negligible VRAM and `< 5%` FLOPs!) inside `PSFQueryBlock` lets the `64` pupil patches stitch partial multi-WFS footprints and pass spatial wavefront variance directly into the `65`th summary uncertainty token.

---

## 4. Subaru 4-Quadrant Spider-Petal Modes (Landed in SCAO `unified_otf`; Extendable to Petal Tip/Tilt)

- While `27` Householder-QR Zernikes + `1.25 D` Fourier modes reconstruct smooth `n = 7, 8` polynomials to `< 5e-12`, sharp **discontinuous differential-piston / tip-tilt steps across Subaru's `0.224 m` (`51.75 deg`) spider vanes** (caused by radiative cooling Low-Wind Effect or multi-WFS tomographic island effect) leave an `8.22%` relative RMS Fourier Gibbs residual at `k_max = 32`.
- **Landed in SCAO `unified_otf`**: `_build_qr_zernike_and_petal_basis` in [psfr.py](../../src/ultimate_project/models/psfr.py) automatically detects `4`-connected illuminated pupil components (`4` quadrants on Subaru, `1` on unobstructed circular pupils), appends `3` spider-petal indicator modes (`27 -> 30` QR-orthonormal zero-piston modes) with a spatially un-collapsed `Linear(dec_dim, 8, bias=False) -> flatten -> Linear(64*8, N_low)` readout, and projects `k_max = 64` `1.25 D` Fourier speckles orthogonal to `[1, Q_1..Q_{30}]` (`< 1e-6` petal-piston residual, zero Gibbs ringing).
- **Optional LTAO/GLAO extension**: If multi-DM / island-effect tomography exhibits strong differential *slope* steps across spiders in addition to petal pistons, append `8` orthogonalized petal tip/tilt modes (`30 -> 38` static buffer modes).

---

## 5. LTAO / GLAO Implementation Todo Checklist

- [ ] Add per-head learnable slant-altitude parallax parameters `alpha_h` (`H_head = H_max * sigmoid(alpha_h)`, scaled by `sec(zenith_angle)`) in `UnifiedPSFCrossAttention` so query rotary coordinates shift by `+alpha_h * theta_xy` per field coordinate `(x, y)` while preserving `alpha_h == 0` exact parity for SCAO checkpoints.
- [ ] Apply sodium LGS cone compression `(1 - eta_w * H_head) * r_a + alpha_h * theta_w` (`eta_w = 1 / (90 km * sec z)` for LGS, `0` for NGS) to multi-WFS subaperture key rotary coordinates when `ExposureMemory` carries multi-WFS sky angles `theta_w` and inverse ranges `eta_w` ([01-multi-wfs-sensor-fusion-encoder.md](01-multi-wfs-sensor-fusion-encoder.md)).
- [ ] Benchmark hoisting `(K_unrot, V)` once per exposure and applying cheap per-head unary 2D RoPE on `Q(theta_q)` (`65` tokens/field) so per-head `H_head` never duplicates `K/V` linear projections across `Q_f` fields.
- [ ] Evaluate adding the lightweight `65 x 65` per-field query self-attention sublayer inside `UnifiedPSFQueryBlock` once `N_wfs >= 4` partial pupil footprints are active.
