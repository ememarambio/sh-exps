# src/ultimate_project/flops.py
import math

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

# densevit5

def _conv2d_single_sample_flops(
    in_ch, out_ch, h, w, kernel_size, stride=1, padding=0, groups=1, bias=True
):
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
    return h_out * w_out * out_ch * flops_per_out


def _fourier_num_bands(axis_len: int) -> int:
    nyq = 0.5 * axis_len
    if nyq < 1:
        return 1

    n = int(math.floor(math.log2(nyq))) + 1
    count = sum(1 for i in range(n) if (2 ** i) <= nyq)
    return max(count, 1)


def _fourier_raw_dim(h: int, w: int) -> int:
    num_bands_x = _fourier_num_bands(w)
    num_bands_y = _fourier_num_bands(h)
    return 2 * num_bands_x + 2 * num_bands_y


def compute_densevit5_flops_per_sample(
    img_size=320,
    nSubaps=32,
    in_chans=1,
    embed_dim=176,
    enc_depth=6,
    decoder_depth=4,
    num_registers=4,
    enc_mlp_ratio=4.0,
    dec_mlp_ratio=4.0,
    out_h=320,
    out_w=320,
):
    """
    Approximate forward FLOPs for denseViT5 (single sample).

    Includes the dominant compute:
    - Patch embedding conv
    - Encoder Fourier positional projection
    - Encoder self-attention + MLP blocks
    - Decoder throughput/query positional projections
    - Decoder cross-attention + MLP blocks
    - Final phase head

    Omits smaller elementwise costs such as:
    - RoPE trig / coordinate mixing
    - RMSNorm
    - GELU / Dropout
    - residual adds / LayerScale
    """
    assert img_size % nSubaps == 0, "img_size must be divisible by nSubaps"

    patch_size = img_size // nSubaps
    n_patches = nSubaps * nSubaps
    n_enc_tokens = n_patches + num_registers
    n_mem = n_patches
    n_queries = out_h * out_w

    total = 0

    # PatchEmbed: Conv2d(in_chans -> embed_dim, kernel=patch_size, stride=patch_size)
    total += _conv2d_single_sample_flops(
        in_ch=in_chans,
        out_ch=embed_dim,
        h=img_size,
        w=img_size,
        kernel_size=patch_size,
        stride=patch_size,
        padding=0,
        bias=True,
    )

    # Encoder FourierPosEmbed.embed_coords over patch coordinates
    enc_pos_raw_dim = _fourier_raw_dim(nSubaps, nSubaps)
    total += _linear(n_patches, enc_pos_raw_dim, embed_dim)

    # Encoder blocks: ViT5Block self-attention + MLP
    enc_self_attn = (
        _linear(n_enc_tokens, embed_dim, embed_dim) * 3   # q, k, v
        + 2 * n_enc_tokens * n_enc_tokens * embed_dim     # QK^T
        + 2 * n_enc_tokens * n_enc_tokens * embed_dim     # A @ V
        + _linear(n_enc_tokens, embed_dim, embed_dim)     # output proj
    )
    enc_mlp_hidden = int(enc_mlp_ratio * embed_dim)
    enc_mlp = (
        _linear(n_enc_tokens, embed_dim, enc_mlp_hidden)
        + _linear(n_enc_tokens, enc_mlp_hidden, embed_dim)
    )
    total += enc_depth * (enc_self_attn + enc_mlp)

    # Decoder query construction from pupil_map
    # throughput_proj: Linear(1 -> D) over all output locations
    total += _linear(n_queries, 1, embed_dim)

    # Decoder FourierPosEmbed.get_pos() projection over all output locations
    dec_pos_raw_dim = _fourier_raw_dim(out_h, out_w)
    total += _linear(n_queries, dec_pos_raw_dim, embed_dim)

    # Decoder blocks: cross-attention only + MLP
    dec_cross_attn = (
        _linear(n_queries, embed_dim, embed_dim)          # q
        + _linear(n_mem, embed_dim, embed_dim)            # k
        + _linear(n_mem, embed_dim, embed_dim)            # v
        + 2 * n_queries * n_mem * embed_dim               # QK^T
        + 2 * n_queries * n_mem * embed_dim               # A @ V
        + _linear(n_queries, embed_dim, embed_dim)        # output proj
    )
    dec_mlp_hidden = int(dec_mlp_ratio * embed_dim)
    dec_mlp = (
        _linear(n_queries, embed_dim, dec_mlp_hidden)
        + _linear(n_queries, dec_mlp_hidden, embed_dim)
    )
    total += decoder_depth * (dec_cross_attn + dec_mlp)

    # Final phase head: Linear(D -> 1) over all queries
    total += _linear(n_queries, embed_dim, 1)

    return float(total)


def compute_densevit5_flops_per_update(
    batch_size,
    grad_accum=1,
    train_factor=3.0,
    **model_kwargs,
):
    per_sample_forward = compute_densevit5_flops_per_sample(**model_kwargs)
    return int(train_factor * batch_size * grad_accum * per_sample_forward)


# Optional aliases
compute_densevit_flops_per_sample = compute_densevit5_flops_per_sample
compute_densevit_flops_per_update = compute_densevit5_flops_per_update