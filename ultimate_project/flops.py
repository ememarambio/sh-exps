# src/ultimate_project/flops.py
from __future__ import annotations

import math
from dataclasses import dataclass
from collections import OrderedDict
from typing import Dict, Any, Tuple
from torch.profiler import profile, ProfilerActivity

import torch
import torch.nn as nn
import torch.nn.functional as F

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




# unet


@dataclass
class UNetProfilerFlopConfig:
    train_factor: float = 3.0
    count_bias: bool = True

    # Analytic estimates for ops that profiler often misses or undercounts.
    groupnorm_flops_per_elem: int = 6
    gelu_flops_per_elem: int = 8
    bilinear_upsample_flops_per_output_elem: int = 7
    cat_flops_per_elem: int = 0
    where_flops_per_elem: int = 1
    maxpool_flops_per_output_elem: int = 3
    pixel_shuffle_flops: int = 0

    # If True, record custom ops separately even when cost is set to zero.
    log_zero_cost_ops: bool = True


def _numel(shape: Tuple[int, ...]) -> int:
    out = 1
    for s in shape:
        out *= int(s)
    return int(out)


class DensePhaseUNetProfilerFlopCounter:
    def __init__(self, model: nn.Module, cfg: UNetProfilerFlopConfig | None = None):
        self.model = model
        self.cfg = cfg or UNetProfilerFlopConfig()

    def _groupnorm_flops(self, x: torch.Tensor) -> int:
        return int(x.numel() * self.cfg.groupnorm_flops_per_elem)

    def _gelu_flops(self, x: torch.Tensor) -> int:
        return int(x.numel() * self.cfg.gelu_flops_per_elem)

    def _bilinear_upsample_flops(self, out_tensor: torch.Tensor) -> int:
        return int(out_tensor.numel() * self.cfg.bilinear_upsample_flops_per_output_elem)

    def _cat_flops(self, out_tensor: torch.Tensor) -> int:
        return int(out_tensor.numel() * self.cfg.cat_flops_per_elem)

    def _where_flops(self, out_tensor: torch.Tensor) -> int:
        return int(out_tensor.numel() * self.cfg.where_flops_per_elem)

    def _maxpool_flops(self, out_tensor: torch.Tensor) -> int:
        return int(out_tensor.numel() * self.cfg.maxpool_flops_per_output_elem)

    def _pixel_shuffle_flops(self, out_tensor: torch.Tensor) -> int:
        return int(self.cfg.pixel_shuffle_flops)

    def _conv_module_flops_from_output(self, conv: nn.Conv2d, out: torch.Tensor) -> int:
        b, out_ch, out_h, out_w = out.shape
        _, in_ch, k_h, k_w = conv.weight.shape
        return _conv2d_flops(
            batch_size=int(b),
            out_h=int(out_h),
            out_w=int(out_w),
            in_ch=int(in_ch),
            out_ch=int(out_ch),
            k_h=int(k_h),
            k_w=int(k_w),
            bias=(conv.bias is not None and self.cfg.count_bias),
        )

    @torch.no_grad()
    def _profile_supported_flops(self, model_inputs: Tuple[torch.Tensor, ...]) -> int:
        was_training = self.model.training
        self.model.eval()
        try:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
                if torch.cuda.is_available()
                else [ProfilerActivity.CPU],
                record_shapes=False,
                profile_memory=False,
                with_flops=True,
            ) as prof:
                _ = self.model(*model_inputs)
            total = 0
            for evt in prof.key_averages():
                total += int(getattr(evt, "flops", 0) or 0)
            return int(total)
        finally:
            self.model.train(was_training)

    @torch.no_grad()
    def _collect_custom_flops(
        self,
        x: torch.Tensor,
        pupil: torch.Tensor,
        fill_value: float = 0.0,
    ) -> Dict[str, int]:
        breakdown = OrderedDict()

        handles = []

        def add_hook(module, name, fn):
            def hook(_m, _inp, out):
                breakdown[name] = breakdown.get(name, 0) + int(fn(_m, _inp, out))
            handles.append(module.register_forward_hook(hook))

        # Standard modules that profiler may undercount or miss.
        for name, module in self.model.named_modules():
            if isinstance(module, nn.GroupNorm):
                add_hook(module, f"{name}.groupnorm", lambda m, inp, out: self._groupnorm_flops(out))
            elif isinstance(module, nn.GELU):
                add_hook(module, f"{name}.gelu", lambda m, inp, out: self._gelu_flops(out))
            elif isinstance(module, nn.Upsample):
                add_hook(module, f"{name}.upsample", lambda m, inp, out: self._bilinear_upsample_flops(out))
            elif isinstance(module, nn.MaxPool2d):
                add_hook(module, f"{name}.maxpool", lambda m, inp, out: self._maxpool_flops(out))
            elif isinstance(module, nn.PixelShuffle):
                add_hook(module, f"{name}.pixel_shuffle", lambda m, inp, out: self._pixel_shuffle_flops(out))

        # Extra hooks for the composite UpBlock logic and final masking.
        if hasattr(self.model, "up4"):
            handles.append(self.model.up4.register_forward_hook(self._make_upblock_hook("up4")))
        if hasattr(self.model, "up3"):
            handles.append(self.model.up3.register_forward_hook(self._make_upblock_hook("up3")))
        if hasattr(self.model, "up2"):
            handles.append(self.model.up2.register_forward_hook(self._make_upblock_hook("up2")))
        if hasattr(self.model, "up1"):
            handles.append(self.model.up1.register_forward_hook(self._make_upblock_hook("up1")))

        # Head-specific bookkeeping: PixelShuffle is usually treated as zero FLOPs, but it is useful to log it.
        if hasattr(self.model, "head") and isinstance(self.model.head, nn.Sequential):
            for idx, mod in enumerate(self.model.head):
                if isinstance(mod, nn.PixelShuffle):
                    add_hook(mod, f"head.{idx}.pixel_shuffle", lambda m, inp, out: self._pixel_shuffle_flops(out))
                elif isinstance(mod, nn.GELU):
                    add_hook(mod, f"head.{idx}.gelu", lambda m, inp, out: self._gelu_flops(out))

        was_training = self.model.training
        self.model.eval()
        try:
            phase = self.model(x, pupil, fill_value=fill_value)
            breakdown["final_mask_where"] = self._where_flops(phase)
        finally:
            self.model.train(was_training)
            for h in handles:
                h.remove()

        return breakdown

    def _make_upblock_hook(self, block_name: str):
        def hook(module, inputs, output):
            x_in, skip = inputs

            up_out = module.up(x_in)
            up_key = f"{block_name}.upsample_inline"
            cat_key = f"{block_name}.cat"
            resize_key = f"{block_name}.fallback_interpolate"

            # Main bilinear upsample.
            # If a later fallback interpolate happens, we overwrite it below.
            # The standalone nn.Upsample hook will also record module.up separately;
            # this inline key makes the structure easy to inspect like the ViT breakdown.
            extra = self._bilinear_upsample_flops(up_out)

            if up_out.shape[-2:] != skip.shape[-2:]:
                resized = F.interpolate(up_out, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                self._tmp_breakdown[resize_key] = self._tmp_breakdown.get(resize_key, 0) + self._bilinear_upsample_flops(resized)
                up_out = resized

            cat_shape = (up_out.shape[0], up_out.shape[1] + skip.shape[1], up_out.shape[2], up_out.shape[3])
            cat_out_elems = _numel(cat_shape)

            self._tmp_breakdown[up_key] = self._tmp_breakdown.get(up_key, 0) + extra
            self._tmp_breakdown[cat_key] = self._tmp_breakdown.get(cat_key, 0) + int(cat_out_elems * self.cfg.cat_flops_per_elem)

        return hook

    @torch.no_grad()
    def count_forward(
        self,
        x: torch.Tensor,
        pupil: torch.Tensor,
        fill_value: float = 0.0,
    ) -> Dict[str, Any]:
        if x.ndim != 4:
            raise ValueError(f"Expected x with shape [B, C, H, W], got {tuple(x.shape)}")

        if pupil.ndim not in (2, 3, 4):
            raise ValueError(f"Expected pupil with ndim in (2,3,4), got {tuple(pupil.shape)}")

        profiler_flops = self._profile_supported_flops((x, pupil, fill_value))

        self._tmp_breakdown = OrderedDict()
        custom_breakdown = self._collect_custom_flops(x, pupil, fill_value)
        for k, v in self._tmp_breakdown.items():
            custom_breakdown[k] = custom_breakdown.get(k, 0) + v
        del self._tmp_breakdown

        custom_extra_flops = int(sum(custom_breakdown.values()))
        forward_flops = int(profiler_flops + custom_extra_flops)
        train_flops = int(forward_flops * self.cfg.train_factor)

        breakdown = OrderedDict()
        breakdown["profiler.supported_total"] = profiler_flops
        for k, v in custom_breakdown.items():
            if v != 0 or self.cfg.log_zero_cost_ops:
                breakdown[f"custom.{k}"] = int(v)
        breakdown["custom.total_extra"] = custom_extra_flops

        return {
            "forward_flops": forward_flops,
            "train_flops": train_flops,
            "profiler_flops": profiler_flops,
            "custom_extra_flops": custom_extra_flops,
            "breakdown": breakdown,
        }


class DensePhaseUNetTensorBoardLogger:
    def __init__(
        self,
        model: nn.Module,
        writer,
        x: torch.Tensor,
        pupil: torch.Tensor,
        cfg: UNetProfilerFlopConfig | None = None,
        prefix: str = "compute",
    ):
        self.counter = DensePhaseUNetProfilerFlopCounter(model, cfg=cfg)
        self.writer = writer
        self.prefix = prefix.rstrip("/")

        self.cumulative_train_flops = 0
        self.stats = self.counter.count_forward(x=x, pupil=pupil, fill_value=0.0)


    @torch.no_grad()
    def log_step(
        self,
        global_step: int,
    ) -> Dict[str, Any]:

        self.cumulative_train_flops += int(self.stats["train_flops"])
        self.writer.add_scalar(f"{self.prefix}/train_flops", self.cumulative_train_flops, global_step)


# densevit5_flops.py


@dataclass
class DenseViT5FlopConfig:
    train_factor: float = 3.0
    count_bias: bool = True

    # Approximate per-element costs for custom non-matmul pieces.
    rmsnorm_flops_per_elem: int = 4
    gelu_flops_per_elem: int = 8
    layerscale_flops_per_elem: int = 1
    residual_add_flops_per_elem: int = 1
    rope_flops_per_elem: int = 3
    fourier_feature_flops_per_dim: int = 1

    # Optional attention softmax cost.
    count_softmax: bool = False
    softmax_flops_per_elem: int = 5


def _linear_flops(num_tokens: int, in_dim: int, out_dim: int, bias: bool) -> int:
    flops = num_tokens * in_dim * out_dim
    if bias:
        flops += num_tokens * out_dim
    return int(flops)


def _conv2d_flops(
    batch_size: int,
    out_h: int,
    out_w: int,
    in_ch: int,
    out_ch: int,
    k_h: int,
    k_w: int,
    bias: bool) -> int:
    flops = batch_size * out_h * out_w * out_ch * (in_ch * k_h * k_w)
    if bias:
        flops += batch_size * out_h * out_w * out_ch
    return int(flops)


class DenseViT5FlopCounter:
    def __init__(self, model: nn.Module, cfg: DenseViT5FlopConfig | None = None):
        self.model = model
        self.cfg = cfg or DenseViT5FlopConfig()

    def _rmsnorm_flops(self, numel: int) -> int:
        return int(numel * self.cfg.rmsnorm_flops_per_elem)

    def _gelu_flops(self, numel: int) -> int:
        return int(numel * self.cfg.gelu_flops_per_elem)

    def _layerscale_flops(self, numel: int) -> int:
        return int(numel * self.cfg.layerscale_flops_per_elem)

    def _residual_add_flops(self, numel: int) -> int:
        return int(numel * self.cfg.residual_add_flops_per_elem)

    def _rope_flops(self, numel: int) -> int:
        return int(numel * self.cfg.rope_flops_per_elem)

    def _fourier_pos_embed_flops(self, pe: nn.Module, batch_size: int, num_tokens: int) -> int:
        rawdim = int(pe.raw_dim)
        embed_dim = int(pe.embed_dim)
        feat_flops = batch_size * num_tokens * rawdim * self.cfg.fourier_feature_flops_per_dim
        proj_flops = _linear_flops(
            num_tokens=batch_size * num_tokens,
            in_dim=rawdim,
            out_dim=embed_dim,
            bias=(pe.proj.bias is not None and self.cfg.count_bias),
        )
        posgain_flops = batch_size * num_tokens * embed_dim
        return int(feat_flops + proj_flops + posgain_flops)

    def _patch_embed_flops(self, pe: nn.Module, batch_size: int) -> int:
        conv = pe.proj
        out_h = int(pe.nSubaps)
        out_w = int(pe.nSubaps)
        out_ch, in_ch, k_h, k_w = conv.weight.shape
        return _conv2d_flops(
            batch_size=batch_size,
            out_h=out_h,
            out_w=out_w,
            in_ch=int(in_ch),
            out_ch=int(out_ch),
            k_h=int(k_h),
            k_w=int(k_w),
            bias=(conv.bias is not None and self.cfg.count_bias),
        )

    def _mlp_flops(self, mlp: nn.Module, batch_size: int, num_tokens: int) -> OrderedDict:
        d_in = int(mlp.fc1.in_features)
        d_hidden = int(mlp.fc1.out_features)
        num = batch_size * num_tokens

        out = OrderedDict()
        out["fc1"] = _linear_flops(
            num_tokens=num,
            in_dim=d_in,
            out_dim=d_hidden,
            bias=(mlp.fc1.bias is not None and self.cfg.count_bias),
        )
        out["gelu"] = self._gelu_flops(num * d_hidden)
        out["fc2"] = _linear_flops(
            num_tokens=num,
            in_dim=d_hidden,
            out_dim=d_in,
            bias=(mlp.fc2.bias is not None and self.cfg.count_bias),
        )
        return out

    def _attention_flops(
        self,
        attn: nn.Module,
        batch_size: int,
        num_query_tokens: int,
        num_memory_tokens: int,
        embed_dim: int,
    ) -> OrderedDict:
        num_heads = int(attn.num_heads)
        head_dim = int(attn.head_dim)

        out = OrderedDict()
        out["q_proj"] = _linear_flops(
            num_tokens=batch_size * num_query_tokens,
            in_dim=embed_dim,
            out_dim=embed_dim,
            bias=(attn.q_proj.bias is not None and self.cfg.count_bias),
        )
        out["k_proj"] = _linear_flops(
            num_tokens=batch_size * num_memory_tokens,
            in_dim=embed_dim,
            out_dim=embed_dim,
            bias=(attn.k_proj.bias is not None and self.cfg.count_bias),
        )
        out["v_proj"] = _linear_flops(
            num_tokens=batch_size * num_memory_tokens,
            in_dim=embed_dim,
            out_dim=embed_dim,
            bias=(attn.v_proj.bias is not None and self.cfg.count_bias),
        )

        out["q_norm"] = self._rmsnorm_flops(batch_size * num_heads * num_query_tokens * head_dim)
        out["k_norm"] = self._rmsnorm_flops(batch_size * num_heads * num_memory_tokens * head_dim)

        out["q_rope"] = self._rope_flops(batch_size * num_heads * num_query_tokens * head_dim)
        out["k_rope"] = self._rope_flops(batch_size * num_heads * num_memory_tokens * head_dim)

        out["attn_qk"] = batch_size * num_heads * num_query_tokens * num_memory_tokens * head_dim
        if self.cfg.count_softmax:
            out["attn_softmax"] = (
                batch_size * num_heads * num_query_tokens * num_memory_tokens * self.cfg.softmax_flops_per_elem
            )
        out["attn_av"] = batch_size * num_heads * num_query_tokens * num_memory_tokens * head_dim

        out["out_proj"] = _linear_flops(
            num_tokens=batch_size * num_query_tokens,
            in_dim=embed_dim,
            out_dim=embed_dim,
            bias=(attn.proj.bias is not None and self.cfg.count_bias),
        )
        return out

    def _encoder_block_flops(self, blk: nn.Module, batch_size: int, num_tokens: int, embed_dim: int) -> OrderedDict:
        out = OrderedDict()
        out["norm1"] = self._rmsnorm_flops(batch_size * num_tokens * embed_dim)

        attn = self._attention_flops(
            attn=blk.attn,
            batch_size=batch_size,
            num_query_tokens=num_tokens,
            num_memory_tokens=num_tokens,
            embed_dim=embed_dim,
        )
        for k, v in attn.items():
            out[f"attn.{k}"] = v

        out["ls1"] = self._layerscale_flops(batch_size * num_tokens * embed_dim)
        out["residual1"] = self._residual_add_flops(batch_size * num_tokens * embed_dim)

        out["norm2"] = self._rmsnorm_flops(batch_size * num_tokens * embed_dim)
        mlp = self._mlp_flops(blk.mlp, batch_size=batch_size, num_tokens=num_tokens)
        for k, v in mlp.items():
            out[f"mlp.{k}"] = v

        out["ls2"] = self._layerscale_flops(batch_size * num_tokens * embed_dim)
        out["residual2"] = self._residual_add_flops(batch_size * num_tokens * embed_dim)
        return out

    def _decoder_block_flops(
        self,
        blk: nn.Module,
        batch_size: int,
        num_query_tokens: int,
        num_memory_tokens: int,
        embed_dim: int,
    ) -> OrderedDict:
        out = OrderedDict()
        out["norm1_query"] = self._rmsnorm_flops(batch_size * num_query_tokens * embed_dim)
        out["normkv_memory"] = self._rmsnorm_flops(batch_size * num_memory_tokens * embed_dim)

        attn = self._attention_flops(
            attn=blk.attn,
            batch_size=batch_size,
            num_query_tokens=num_query_tokens,
            num_memory_tokens=num_memory_tokens,
            embed_dim=embed_dim,
        )
        for k, v in attn.items():
            out[f"attn.{k}"] = v

        out["ls1"] = self._layerscale_flops(batch_size * num_query_tokens * embed_dim)
        out["residual1"] = self._residual_add_flops(batch_size * num_query_tokens * embed_dim)

        out["norm2_query"] = self._rmsnorm_flops(batch_size * num_query_tokens * embed_dim)
        mlp = self._mlp_flops(blk.mlp, batch_size=batch_size, num_tokens=num_query_tokens)
        for k, v in mlp.items():
            out[f"mlp.{k}"] = v

        out["ls2"] = self._layerscale_flops(batch_size * num_query_tokens * embed_dim)
        out["residual2"] = self._residual_add_flops(batch_size * num_query_tokens * embed_dim)
        return out

    def _encoder_flops(self, enc: nn.Module, batch_size: int) -> OrderedDict:
        out = OrderedDict()

        num_patch = int(enc.num_patch)
        num_reg = int(enc.num_registers)
        num_total = num_patch + num_reg
        embed_dim = int(enc.embed_dim)

        out["encoder.patch_embed"] = self._patch_embed_flops(enc.patch_embed, batch_size)
        out["encoder.pos_embed"] = self._fourier_pos_embed_flops(enc.pos_embed, batch_size, num_patch)
        out["encoder.pos_add"] = batch_size * num_patch * embed_dim

        for i, blk in enumerate(enc.blocks):
            block_flops = self._encoder_block_flops(
                blk=blk,
                batch_size=batch_size,
                num_tokens=num_total,
                embed_dim=embed_dim,
            )
            for k, v in block_flops.items():
                out[f"encoder.block{i}.{k}"] = v

        out["encoder.norm"] = self._rmsnorm_flops(batch_size * num_total * embed_dim)
        return out

    def _query_embed_flops(self, qembed: nn.Module) -> OrderedDict:
        out = OrderedDict()
        h, w = qembed.out_hw
        num_query = int(h * w)
        embed_dim = int(qembed.throughput_proj.out_features)

        out["throughput_proj"] = _linear_flops(
            num_tokens=num_query,
            in_dim=1,
            out_dim=embed_dim,
            bias=(qembed.throughput_proj.bias is not None and self.cfg.count_bias),
        )
        out["fourier_pos"] = self._fourier_pos_embed_flops(qembed.pos_embed, batch_size=1, num_tokens=num_query)
        out["pos_add"] = num_query * embed_dim
        return out

    def _decoder_flops(self, dec: nn.Module, batch_size: int, num_memory_tokens: int) -> OrderedDict:
        out = OrderedDict()

        h, w = dec.query_embed.out_hw
        num_query = int(h * w)
        embed_dim = int(dec.embed_dim)

        qf = self._query_embed_flops(dec.query_embed)
        for k, v in qf.items():
            out[f"decoder.query_embed.{k}"] = v

        for i, blk in enumerate(dec.blocks):
            block_flops = self._decoder_block_flops(
                blk=blk,
                batch_size=batch_size,
                num_query_tokens=num_query,
                num_memory_tokens=num_memory_tokens,
                embed_dim=embed_dim,
            )
            for k, v in block_flops.items():
                out[f"decoder.block{i}.{k}"] = v

        out["decoder.norm"] = self._rmsnorm_flops(batch_size * num_query * embed_dim)
        out["decoder.phase_head"] = _linear_flops(
            num_tokens=batch_size * num_query,
            in_dim=embed_dim,
            out_dim=1,
            bias=(dec.phase_head.bias is not None and self.cfg.count_bias),
        )
        return out

    @torch.no_grad()
    def count_forward(self, shwfsimage: torch.Tensor) -> Dict[str, Any]:
        if shwfsimage.ndim != 4:
            raise ValueError(f"Expected input of shape [B, C, H, W], got {tuple(shwfsimage.shape)}")

        model = self.model
        batch_size = int(shwfsimage.shape[0])

        enc = self._encoder_flops(model.encoder, batch_size=batch_size)

        # denseViT5.forward() passes only patch tokens from the encoder into the decoder.
        num_memory_tokens = int(model.encoder.num_patch)
        dec = self._decoder_flops(
            model.decoder,
            batch_size=batch_size,
            num_memory_tokens=num_memory_tokens,
        )

        breakdown = OrderedDict()
        breakdown.update(enc)
        breakdown.update(dec)

        forward_flops = int(sum(breakdown.values()))
        train_flops = int(forward_flops * self.cfg.train_factor)

        return {
            "forward_flops": forward_flops,
            "train_flops": train_flops,
            "breakdown": breakdown,
        }


class DenseViT5TensorBoardLogger:
    def __init__(
        self,
        model: nn.Module,
        writer,
        x: torch.Tensor,
        cfg: DenseViT5FlopConfig | None = None,
        prefix: str = "compute",
    ):
        self.counter = DenseViT5FlopCounter(model, cfg=cfg)
        self.writer = writer
        self.prefix = prefix.rstrip("/")
        self.log_breakdown_every = int(log_breakdown_every)

        self.cumulative_train_flops = 0
        self.stats = self.counter.count_forward(x)


    @torch.no_grad()
    def log_step(self, global_step: int) -> Dict[str, Any]:

        self.cumulative_train_flops += int(stats["train_flops"])
        self.writer.add_scalar(f"{self.prefix}/train_flops", self.cumulative_train_flops, global_step)