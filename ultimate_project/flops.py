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


def flops_to_pfd(flops: float) -> float:
    return flops / PETAFLOP_DAYS


def pfd_to_flops(pfd: float) -> float:
    return pfd * PETAFLOP_DAYS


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

# densevit5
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