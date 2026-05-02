# src/ultimate_project/flops.py
"""
FLOPs estimation and PetaFLOP/s-day (PFD) accounting for SHViT.

1 PetaFLOP/s-day = 1e15 FLOPs/s × 86400 s = 8.64e19 FLOPs
Convention: forward + backward ≈ 3× forward  (Kaplan et al., 2020)
FLOPs for a Linear(M→N) over T tokens = 2·T·M·N
"""

PETAFLOP_DAYS = 8.64e19  # FLOPs per PFD


def _linear(t, in_dim, out_dim):
    """FLOPs for a batched linear layer: 2·t·in·out."""
    return 2 * t * in_dim * out_dim


def estimate_flops_per_sample(
    # Encoder (D4RTLikeEncoder)
    enc_embed_dim: int = 768,
    enc_depth: int = 12,
    enc_n_patches: int = 64,   # nSubaps^2
    enc_n_registers: int = 4,
    enc_mlp_ratio: float = 4.0,
    # Decoder (D4RTLikeDecoder)
    dec_embed_dim: int = 384,
    dec_depth: int = 6,
    dec_n_queries: int = 512,  # num_queries (no registers here)
    dec_n_registers: int = 4,
    dec_n_mem: int = 64,       # encoder patch tokens fed to decoder
    dec_mlp_ratio: float = 4.0,
    local_context_dim: int = 64,
) -> float:
    """
    Returns estimated FLOPs for one forward pass of SHViT (single sample).
    Attention quadratic term (N^2·D) is included but is typically negligible
    for the small sequence lengths in this architecture.
    """
    # ── Encoder ────────────────────────────────────────────────────────────
    N_e = enc_n_patches + enc_n_registers
    D_e = enc_embed_dim

    enc_self_attn = (
        _linear(N_e, D_e, D_e) * 3  # Q, K, V
        + 2 * N_e * N_e * D_e        # QKᵀ scores  (N²·D)
        + 2 * N_e * N_e * D_e        # A·V weighted sum
        + _linear(N_e, D_e, D_e)     # output projection
    )
    enc_mlp = (
        _linear(N_e, D_e, int(enc_mlp_ratio * D_e))  # FC1
        + _linear(N_e, int(enc_mlp_ratio * D_e), D_e) # FC2
    )
    enc_flops = enc_depth * (enc_self_attn + enc_mlp)

    # ── Decoder ────────────────────────────────────────────────────────────
    N_q = dec_n_queries + dec_n_registers
    N_m = dec_n_mem
    D_d = dec_embed_dim
    D_e_enc = enc_embed_dim

    # memory projection (once per sample, not per block)
    dec_mem_proj = _linear(N_m, D_e_enc, D_d)

    # LocalSensorContext: two-layer MLP over dec_n_queries spatial queries
    dec_local_ctx = (
        _linear(dec_n_queries, local_context_dim, D_d)
        + _linear(dec_n_queries, D_d, D_d)
    )

    # FourierPosEmbed.embed_coords projection over queries (raw_dim ≈ 4*num_bands)
    # num_bands ≈ floor(log2(n_coords_diam/2)) + 1; small, included symbolically
    # Omitted here as it is < 1% of total.

    # Per cross-attention block
    dec_cross_attn = (
        _linear(N_q, D_d, D_d)      # Q proj
        + _linear(N_m, D_d, D_d)    # K proj
        + _linear(N_m, D_d, D_d)    # V proj
        + 2 * N_q * N_m * D_d       # QKᵀ cross-scores
        + 2 * N_q * N_m * D_d       # A·V
        + _linear(N_q, D_d, D_d)    # output projection
    )
    dec_mlp = (
        _linear(N_q, D_d, int(dec_mlp_ratio * D_d))
        + _linear(N_q, int(dec_mlp_ratio * D_d), D_d)
    )
    dec_blocks = dec_depth * (dec_cross_attn + dec_mlp)

    # Phase head: Linear(D_d→D_d)→Linear(D_d→1) over query tokens only
    dec_head = (
        _linear(dec_n_queries, D_d, D_d)
        + _linear(dec_n_queries, D_d, 1)
    )

    dec_flops = dec_mem_proj + dec_local_ctx + dec_blocks + dec_head

    return float(enc_flops + dec_flops)


def compute_flops_per_update(
    batch_size: int,
    grad_accum: int = 1,
    num_queries: int = 512,
    bwd_factor: float = 3.0,   # fwd + bwd ≈ 3× fwd
    **model_kwargs,
) -> float:
    """Total FLOPs consumed per optimizer.step() call."""
    fwd = estimate_flops_per_sample(dec_n_queries=num_queries, **model_kwargs)
    samples_per_update = batch_size * grad_accum
    return bwd_factor * fwd * samples_per_update


def flops_to_pfd(flops: float) -> float:
    return flops / PETAFLOP_DAYS


def pfd_to_flops(pfd: float) -> float:
    return pfd * PETAFLOP_DAYS

### UNet

def conv2d_flops(batch_size, in_ch, out_ch, h, w, kernel_size=3, stride=1, padding=0, groups=1, bias=True):
    if isinstance(kernel_size, tuple):
        kh, kw = kernel_size
    else:
        kh = kw = kernel_size
    if isinstance(stride, tuple):
        sh, sw = stride
    else:
        sh = sw = stride
    if isinstance(padding, tuple):
        ph, pw = padding
    else:
        ph = pw = padding

    h_out = (h + 2 * ph - kh) // sh + 1
    w_out = (w + 2 * pw - kw) // sw + 1
    macs_per_out = (in_ch // groups) * kh * kw
    flops_per_out = 2 * macs_per_out + (1 if bias else 0)
    total = batch_size * out_ch * h_out * w_out * flops_per_out
    return total, h_out, w_out


def norm2d_flops(batch_size, channels, h, w, affine=True):
    elems = batch_size * channels * h * w
    return elems * (2 if affine else 1)


def act_flops(batch_size, channels, h, w, kind="gelu"):
    elems = batch_size * channels * h * w
    if kind.lower() == "gelu":
        return 8 * elems
    return elems


def upsample_bilinear_flops(batch_size, channels, h, w, scale_factor=2):
    h_out = h * scale_factor
    w_out = w * scale_factor
    return batch_size * channels * h_out * w_out * 7, h_out, w_out


def pool2x2_flops(batch_size, channels, h, w, kind="avg"):
    h_out = h // 2
    w_out = w // 2
    per_out = 4 if kind == "avg" else 3
    return batch_size * channels * h_out * w_out * per_out, h_out, w_out


def resblock_flops(batch_size, in_ch, out_ch, h, w, kernel_size=3, norm=True, activation="gelu", projection=None):
    total = 0
    f, h1, w1 = conv2d_flops(batch_size, in_ch, out_ch, h, w, kernel_size=kernel_size, padding=kernel_size // 2, bias=True)
    total += f
    if norm:
        total += norm2d_flops(batch_size, out_ch, h1, w1, affine=True)
    if activation:
        total += act_flops(batch_size, out_ch, h1, w1, kind=activation)

    f, h2, w2 = conv2d_flops(batch_size, out_ch, out_ch, h1, w1, kernel_size=kernel_size, padding=kernel_size // 2, bias=True)
    total += f
    if norm:
        total += norm2d_flops(batch_size, out_ch, h2, w2, affine=True)

    if projection is None:
        projection = (in_ch != out_ch)
    if projection:
        f, _, _ = conv2d_flops(batch_size, in_ch, out_ch, h, w, kernel_size=1, padding=0, bias=True)
        total += f

    total += batch_size * out_ch * h2 * w2
    if activation:
        total += act_flops(batch_size, out_ch, h2, w2, kind=activation)
    return total, h2, w2


def compute_unet_flops_per_sample(
    image_size=64,
    in_chans=1,
    out_chans=1,
    base_ch=48,
    levels=4,
    blocks_per_stage=2,
    bottleneck_blocks=2,
    up_mode="bilinear",
    norm=True,
    activation="gelu",
    pool_kind="avg",
    decoder_fuse="concat",
    stem_kernel_size=3,
    resblock_projection=False,
):
    h = w = image_size
    total = 0
    skips = []

    widths = [base_ch * (2 ** i) for i in range(levels)]

    f, h, w = conv2d_flops(1, in_chans, widths[0], h, w, kernel_size=stem_kernel_size, padding=stem_kernel_size // 2, bias=True)
    total += f
    if norm:
        total += norm2d_flops(1, widths[0], h, w, affine=True)
    if activation:
        total += act_flops(1, widths[0], h, w, kind=activation)

    ch = widths[0]
    for i, width in enumerate(widths):
        if i > 0:
            f, h, w = pool2x2_flops(1, ch, h, w, kind=pool_kind)
            total += f
            f, h, w = conv2d_flops(1, ch, width, h, w, kernel_size=3, padding=1, bias=True)
            total += f
            if norm:
                total += norm2d_flops(1, width, h, w, affine=True)
            if activation:
                total += act_flops(1, width, h, w, kind=activation)
            ch = width

        for b in range(blocks_per_stage):
            in_block = ch if b > 0 else width
            f, h, w = resblock_flops(1, in_block, width, h, w, norm=norm, activation=activation, projection=resblock_projection and (in_block != width))
            total += f
            ch = width
        skips.append((ch, h, w))

    for _ in range(bottleneck_blocks):
        f, h, w = resblock_flops(1, ch, ch, h, w, norm=norm, activation=activation, projection=False)
        total += f

    for i in range(levels - 2, -1, -1):
        skip_ch, skip_h, skip_w = skips[i]
        if up_mode == "bilinear":
            f, h, w = upsample_bilinear_flops(1, ch, h, w, scale_factor=2)
            total += f
            f, h, w = conv2d_flops(1, ch, skip_ch, h, w, kernel_size=1, padding=0, bias=True)
            total += f
            if norm:
                total += norm2d_flops(1, skip_ch, h, w, affine=True)
            if activation:
                total += act_flops(1, skip_ch, h, w, kind=activation)
            ch = skip_ch
        elif up_mode == "transpose":
            f, h, w = conv2d_flops(1, ch, skip_ch, h, w, kernel_size=2, stride=2, padding=0, bias=True)
            total += f
            ch = skip_ch
        else:
            raise ValueError(f"Unsupported up_mode: {up_mode}")

        if (h, w) != (skip_h, skip_w):
            raise ValueError(f"Skip mismatch at level {i}: upsampled {(h, w)} vs skip {(skip_h, skip_w)}")

        if decoder_fuse == "concat":
            fused_in = ch + skip_ch
        elif decoder_fuse == "add":
            if ch != skip_ch:
                raise ValueError("Add fusion requires matching channels")
            fused_in = ch
        else:
            raise ValueError(f"Unsupported decoder_fuse: {decoder_fuse}")

        f, h, w = resblock_flops(1, fused_in, skip_ch, h, w, norm=norm, activation=activation, projection=(fused_in != skip_ch))
        total += f
        ch = skip_ch

        for _ in range(max(0, blocks_per_stage - 1)):
            f, h, w = resblock_flops(1, ch, ch, h, w, norm=norm, activation=activation, projection=False)
            total += f

    f, h, w = conv2d_flops(1, ch, out_chans, h, w, kernel_size=1, padding=0, bias=True)
    total += f
    return total


def compute_unet_flops_per_update(
    batch_size,
    grad_accum=1,
    image_size=64,
    in_chans=1,
    out_chans=1,
    base_ch=48,
    levels=4,
    blocks_per_stage=2,
    bottleneck_blocks=2,
    up_mode="bilinear",
    norm=True,
    activation="gelu",
    pool_kind="avg",
    decoder_fuse="concat",
    stem_kernel_size=3,
    resblock_projection=False,
    train_factor=3.0,
):
    per_sample_forward = compute_unet_flops_per_sample(
        image_size=image_size,
        in_chans=in_chans,
        out_chans=out_chans,
        base_ch=base_ch,
        levels=levels,
        blocks_per_stage=blocks_per_stage,
        bottleneck_blocks=bottleneck_blocks,
        up_mode=up_mode,
        norm=norm,
        activation=activation,
        pool_kind=pool_kind,
        decoder_fuse=decoder_fuse,
        stem_kernel_size=stem_kernel_size,
        resblock_projection=resblock_projection,
    )
    return int(train_factor * batch_size * grad_accum * per_sample_forward)

# ──────────────────────────────────────────────────────────────────────────────
# denseViT FLOPs
# ──────────────────────────────────────────────────────────────────────────────

def _self_attn_flops(n_tokens, dim):
    """
    FLOPs for standard self-attention over n_tokens with model dim=dim.
    Includes Q, K, V projections, attention score matmul, weighted sum,
    and output projection.
    """
    return (
        _linear(n_tokens, dim, dim) * 3      # Q, K, V
        + 2 * n_tokens * n_tokens * dim      # QK^T
        + 2 * n_tokens * n_tokens * dim      # A @ V
        + _linear(n_tokens, dim, dim)        # output projection
    )


def _cross_attn_flops(n_q, n_mem, dim):
    """
    FLOPs for cross-attention where queries have length n_q and memory has
    length n_mem. Query/memory channels are both dim after projection.
    """
    return (
        _linear(n_q, dim, dim)               # Q projection
        + _linear(n_mem, dim, dim)           # K projection
        + _linear(n_mem, dim, dim)           # V projection
        + 2 * n_q * n_mem * dim              # QK^T
        + 2 * n_q * n_mem * dim              # A @ V
        + _linear(n_q, dim, dim)             # output projection
    )


def _mlp_flops(n_tokens, dim, mlp_ratio=4.0):
    hidden = int(dim * mlp_ratio)
    return (
        _linear(n_tokens, dim, hidden)       # FC1
        + _linear(n_tokens, hidden, dim)     # FC2
    )


def _densevit_memory_token_counts(
    in_res=128,
    enc_patch_size=8,
    out_indices=(0, 1, 2, 3),
    pseudo_scales=False,
):
    """
    Returns token counts for each encoder feature that is exported to memory.

    PlainViTMemoryAdapter collects one feature map per selected encoder block.
    If pseudo_scales=False, all features stay at the same ViT grid resolution.
    If pseudo_scales=True, later features are avg-pooled by factors 2, 4, 8, ...
    in the order they are appended.
    """
    grid_size = in_res // enc_patch_size
    selected = tuple(sorted(set(out_indices)))
    counts = []

    for feat_idx, _ in enumerate(selected):
        scale = (2 ** feat_idx) if pseudo_scales else 1
        h = max(1, grid_size // scale)
        w = max(1, grid_size // scale)
        counts.append(h * w)

    return counts


def compute_densevit_flops_per_sample(
    in_chans=1,
    out_chans=1,
    in_res=128,
    out_res=160,
    out_patch=4,
    enc_patch_size=8,
    enc_hidden=144,
    dec_hidden=256,
    enc_layers=4,
    dec_layers=6,
    mlp_ratio=4.0,
    out_indices=(0, 1, 2, 3),
    pseudo_scales=False,
):
    """
    Estimated FLOPs for one forward pass of denseViT (single sample).

    Mirrors denseViT.py:
      1) ViT patch embedding conv
      2) encoder transformer blocks
      3) per-level memory projections (proj0..proj3 etc.)
      4) decoder blocks: self-attn + cross-attn + FFN
      5) conv upsampler head: pre_upsample + PixelShuffle + out_conv

    Notes:
    - PixelShuffle is treated as zero-FLOP tensor rearrangement.
    - Positional embedding construction, residual adds, norms, and dropout
      are omitted to stay consistent with the approximation style already used
      in the transformer estimator above.
    """
    if out_indices is None:
        out_indices = tuple(range(enc_layers))

    if out_res % out_patch != 0:
        raise ValueError("out_res must be divisible by out_patch")

    # ---- Encoder tokenization ------------------------------------------------
    enc_grid = in_res // enc_patch_size
    n_enc_tokens = enc_grid * enc_grid

    total = 0

    # Patch embedding conv (VisionTransformer patch_embed)
    f, _, _ = conv2d_flops(
        batch_size=1,
        in_ch=in_chans,
        out_ch=enc_hidden,
        h=in_res,
        w=in_res,
        kernel_size=enc_patch_size,
        stride=enc_patch_size,
        padding=0,
        bias=True,
    )
    total += f

    # Encoder transformer blocks
    enc_block = (
        _self_attn_flops(n_enc_tokens, enc_hidden)
        + _mlp_flops(n_enc_tokens, enc_hidden, mlp_ratio=mlp_ratio)
    )
    total += enc_layers * enc_block

    # ---- Memory construction -------------------------------------------------
    mem_token_counts = _densevit_memory_token_counts(
        in_res=in_res,
        enc_patch_size=enc_patch_size,
        out_indices=out_indices,
        pseudo_scales=pseudo_scales,
    )
    n_mem = sum(mem_token_counts)

    # One linear projection per exported feature map (proj0, proj1, ...)
    total += sum(_linear(n_i, enc_hidden, dec_hidden) for n_i in mem_token_counts)

    # ---- Decoder -------------------------------------------------------------
    out_h = out_w = out_res // out_patch
    n_tgt = out_h * out_w

    dec_block = (
        _self_attn_flops(n_tgt, dec_hidden)
        + _cross_attn_flops(n_tgt, n_mem, dec_hidden)
        + _mlp_flops(n_tgt, dec_hidden, mlp_ratio=mlp_ratio)
    )
    total += dec_layers * dec_block

    # ---- Upsampling head -----------------------------------------------------
    # pre_upsample: Conv2d(dec_hidden -> out_chans * out_patch^2, 3x3)
    f, _, _ = conv2d_flops(
        batch_size=1,
        in_ch=dec_hidden,
        out_ch=out_chans * (out_patch ** 2),
        h=out_h,
        w=out_w,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=True,
    )
    total += f

    # pixel_shuffle: tensor rearrangement, assumed ~0 FLOPs

    # out_conv: Conv2d(out_chans -> out_chans, 3x3) on full output resolution
    f, _, _ = conv2d_flops(
        batch_size=1,
        in_ch=out_chans,
        out_ch=out_chans,
        h=out_res,
        w=out_res,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=True,
    )
    total += f

    return float(total)


def compute_densevit_flops_per_update(
    batch_size,
    grad_accum=1,
    train_factor=3.0,
    **model_kwargs,
):
    """
    Total training FLOPs per optimizer update.
    Uses the same convention as the rest of compute.py:
    forward + backward ≈ train_factor × forward.
    """
    per_sample_forward = compute_densevit_flops_per_sample(**model_kwargs)
    return float(train_factor * batch_size * grad_accum * per_sample_forward)