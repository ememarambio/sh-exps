"""Closed-loop multi-frame PSF reconstruction transformer and exposure telemetry modules."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Iterator, Mapping
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from ultimate_project.models.densevit import (
    FourierPosEmbed,
    LayerScale,
    MLP,
    RotaryEmbedding,
    ViT5Attention,
    ViT5Block,
    ViT5encoder,
)
from ultimate_project.optics.polychromatic import (
    SpectralFilter,
    _ieee_fp32_matmul,
    _optical_autocast_disabled,
    build_compact_hann_psd_templates,
    build_dtft_matrices,
    coherent_pupil_lag_otf,
    de_tilted_chebyshev_coherent_otf,
    integrated_polychromatic_on_axis_psf,
    interpolate_chebyshev_otf_slice,
    separable_matrix_dtft,
    uncertainty_logit_dim,
    uncertainty_pupil_lag_otf,
    uncertainty_structure_function_from_logits,
)
from ultimate_project.optics.propagation import (
    calibrated_amplitude,
    integrated_on_axis_psf,
)


@dataclass(frozen=True)
class ExposureConfig:
    frame_size: int = 224
    patch_grid: int = 32        # subapertures across the detector (7 pixels per side each)
    modes: int = 702
    command_tokens: int = 12    # learned projections of the applied modes per frame
    dim: int = 144              # transformer hidden dimension
    heads: int = 6
    encoder_pairs: int = 12     # one frame block and one cross-frame block per pair
    phase_depth: int = 3
    frame_chunk: int = 4
    stamp: int = 128
    fft_size: int = 512
    ref_nm: float = 1250.0
    field_radius_arcsec: float = 10.5

    encoder_attention: str = "interleaved"
    psf_depth: int = 3
    decoder_dim: int | None = None
    psf_use_commands: bool = True
    num_registers: int = 4
    psf_head: str = "pixel_softmax"
    coherent_fourier_max_cycles: int = 32
    zernike_max_order: int = 6
    uncert_polar_rings: int = 6
    otf_frame_chunk: int = 4

    @property
    def effective_decoder_dim(self) -> int:
        return self.dim if self.decoder_dim is None else self.decoder_dim

    def __post_init__(self) -> None:
        for name in ("encoder_pairs", "phase_depth", "psf_depth"):
            depth = getattr(self, name)
            if type(depth) is not int or depth < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.psf_use_commands) is not bool:
            raise ValueError("psf_use_commands must be a boolean")
        if self.encoder_attention not in ("interleaved", "omega"):
            raise ValueError("encoder_attention must be 'interleaved' or 'omega'")
        if type(self.psf_head) is not str or self.psf_head not in ("veran_otf", "pixel_softmax"):
            raise ValueError("psf_head must be 'veran_otf' or 'pixel_softmax'")
        if self.decoder_dim is not None and (type(self.decoder_dim) is not int or self.decoder_dim <= 0):
            raise ValueError("decoder_dim must be a positive integer")
        for name in (
            "frame_size",
            "patch_grid",
            "modes",
            "command_tokens",
            "dim",
            "heads",
            "frame_chunk",
            "stamp",
            "fft_size",
            "num_registers",
            "coherent_fourier_max_cycles",
            "zernike_max_order",
            "uncert_polar_rings",
            "otf_frame_chunk",
        ):
            val = getattr(self, name)
            if type(val) is not int or val <= 0:
                raise ValueError("Model dimensions and physical scales must be positive")
        for name in ("ref_nm", "field_radius_arcsec"):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError("Model dimensions and physical scales must be positive")
        if self.frame_size % self.patch_grid:
            raise ValueError("Subaperture patches must tile the detector")
        if self.dim % (4 * self.heads):
            raise ValueError("dim must be divisible by 4 * heads for Dense ViT 2D RoPE")
        if self.effective_decoder_dim % (4 * self.heads):
            raise ValueError("decoder_dim must be divisible by 4 * heads for Dense ViT 2D RoPE")
        if self.fft_size < self.stamp or (self.fft_size - self.stamp) % 2:
            raise ValueError("The PSF stamp must crop symmetrically from the FFT grid")


class CommandFrameEncoder(ViT5encoder):
    """Jointly embed one detector image and the mirror command applied to it."""

    def __init__(self, cfg: ExposureConfig, *, command_scale: Any = 1.0) -> None:
        super().__init__(
            img_size=cfg.frame_size,
            nSubaps=cfg.patch_grid,
            in_chans=1,
            embed_dim=cfg.dim,
            depth=0,
            num_heads=cfg.heads,
            num_registers=cfg.num_registers,
        )
        # Encoder blocks and exit normalization live on InterleavedExposureEncoder.
        del self.blocks, self.norm
        # Keep O(1) spatial identity across time-only exchange_global stages from step 0.
        nn.init.ones_(self.pos_embed.pos_gain)
        self.command_count = cfg.command_tokens
        self.command_proj = nn.Linear(cfg.modes, cfg.command_tokens * cfg.dim, bias=False)
        nn.init.trunc_normal_(self.command_proj.weight, std=0.02)
        self.command_ids = nn.Parameter(torch.empty(1, cfg.command_tokens, cfg.dim))
        nn.init.trunc_normal_(self.command_ids, std=0.02)
        scale = torch.as_tensor(command_scale, dtype=torch.float32).expand(cfg.modes).clone()
        if not scale.isfinite().all() or (scale <= 0).any():
            raise ValueError("Each command mode needs a finite, positive scale")
        self.register_buffer("command_scale", scale)
        # Dense ViT accepts rotary angles through its coordinate interface.
        # Zeros give command queries and keys the identity rotation on both axes.
        command_origins = self.patch_coords.new_zeros(cfg.command_tokens, 2)
        self.register_buffer("command_origins", command_origins, persistent=False)

    def embed_visible(
        self,
        pixels: torch.Tensor,
        ids: torch.Tensor,
        commands: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        projection = self.patch_embed.proj
        samples = torch.asinh(pixels.to(projection.weight.dtype))
        patches = F.linear(samples, projection.weight.flatten(1), projection.bias)
        patches = patches + self.pos_embed.get_pos()[0][ids]
        coords = self.patch_coords[ids]
        parts = [patches]
        if commands is not None:
            scaled_commands = (commands.float() / self.command_scale).to(self.command_proj.weight.dtype)
            applied = self.command_proj(scaled_commands)
            parts.append(applied.unflatten(-1, (self.command_count, self.embed_dim)) + self.command_ids)
            origins = self.command_origins.expand(*ids.shape[:2], -1, -1)
            coords = torch.cat((coords, origins), dim=2)
        parts.append(self.register_tokens.expand(*ids.shape[:2], -1, -1))
        return torch.cat(parts, dim=2), coords.flatten(0, 1)


class TelemetryAdapter(nn.Module):
    """Encode one vector per timestamp. Override forward for a source-specific embedding."""

    def __init__(self, features: int, dim: int, *, target_scale: Any = 1.0) -> None:
        super().__init__()
        self.features = features
        self.projection = nn.Linear(features, dim)
        self.apply(ViT5encoder._init_weights)
        scale = torch.as_tensor(target_scale, dtype=torch.float32).expand(features).clone()
        if not scale.isfinite().all() or (scale <= 0).any():
            raise ValueError("Telemetry target scales must be finite and positive")
        self.register_buffer("target_scale", scale)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.projection((values.float() / self.target_scale).to(self.projection.weight.dtype))


def telemetry_times(indices: torch.Tensor) -> torch.Tensor:
    """Pack 1D frame coordinates as (t, 0) for all tokens in cross-frame encoder blocks (exchange_registers and exchange_global)."""
    return torch.stack((indices, torch.zeros_like(indices)), dim=-1)


def select_rows(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    batch = torch.arange(tensor.shape[0], device=tensor.device)[:, None]
    return tensor[batch, indices]


def validate_readings(
    values: torch.Tensor,
    times: torch.Tensor,
    frames: torch.Tensor,
    features: int,
) -> None:
    if (
        values.ndim != 3
        or values.shape[-1] != features
        or values.shape[:2] != times.shape
        or times.shape[0] != frames.shape[0]
        or times.shape[1] < 1
        or times.device != frames.device
        or values.device != frames.device
    ):
        raise ValueError("Expected measurements [B,N,features] and frame coordinates [B,N] on the frame device")
    if not times.isfinite().all() or not values.isfinite().all():
        raise ValueError("Telemetry readings and frame coordinates must be finite")


@dataclass
class ExposureMemory:
    subapertures: torch.Tensor          # [batch, time, visible subapertures, dim]
    commands: torch.Tensor              # [B, observed command frames, command tokens, dim]
    patch_ids: torch.Tensor             # [batch, time, visible subapertures], original row-major IDs
    context: torch.Tensor | None = None  # one vector per visible reading of an optional source


def illuminated_subapertures(pupil: torch.Tensor, grid: int) -> torch.Tensor:
    height, width = pupil.shape
    if height % grid or width % grid:
        raise ValueError("The registered pupil must tile the detector subaperture grid")
    tiles = pupil.reshape(grid, height // grid, grid, width // grid)
    return (tiles > 0).any(dim=(1, 3)).flatten().nonzero().flatten()


def detector_spots(
    frames: torch.Tensor,
    grid: int,
    frame_ids: torch.Tensor,
    patch_ids: torch.Tensor,
) -> torch.Tensor:
    """Gather only requested pixels from a strided detector view, in row-major order."""
    if frames.ndim != 4 or frames.shape[-1] != frames.shape[-2] or frames.shape[-1] % grid:
        raise ValueError("Expected square detector frames divisible by the subaperture grid")
    side = frames.shape[-1] // grid
    tiles = frames.unfold(2, side, side).unfold(3, side, side)
    batch = torch.arange(frames.shape[0], device=frames.device)
    batch = batch.reshape((-1,) + (1,) * (patch_ids.ndim - 1))
    return tiles[batch, frame_ids, patch_ids // grid, patch_ids % grid].flatten(-2)


def omega_register_stages(cross_frame_stages: int) -> tuple[int, ...]:
    """Zero-based register-only stages, spread across the stack with a full-global finish."""
    if cross_frame_stages < 2:
        return ()
    count = max(1, (cross_frame_stages + 2) // 4)
    # Use the midpoint of each interval in the eligible part of the stack.
    eligible = cross_frame_stages - 1
    return tuple((2 * i + 1) * eligible // (2 * count) for i in range(count))


@dataclass
class FrameGroup:
    frames: torch.Tensor  # original indices [B,S], in increasing order per exposure
    tokens: torch.Tensor  # [B,S,spots + optional commands + registers,D]
    coords: torch.Tensor  # local rotary coordinates [B*S,spots + optional commands,2]


def exchange_registers(block: nn.Module, groups: list[FrameGroup], registers: int) -> None:
    parts = [g.tokens[:, :, -registers:].flatten(1, 2) for g in groups]
    times = torch.cat([g.frames.repeat_interleave(registers, 1) for g in groups], 1)
    result = block(torch.cat(parts, 1), coords=telemetry_times(times), num_registers=0)
    for group, updated in zip(groups, result.split([p.shape[1] for p in parts], 1)):
        regs = updated.unflatten(1, (group.frames.shape[1], registers))
        group.tokens = torch.cat((group.tokens[:, :, :-registers], regs), dim=2)


def apply_frame_block(
    block: nn.Module,
    group: FrameGroup,
    registers: int,
    chunk: int,
) -> None:
    batch, frames = group.tokens.shape[:2]
    parts = [
        block(part, coords=coords, num_registers=registers)
        for part, coords in zip(group.tokens.flatten(0, 1).split(chunk), group.coords.split(chunk))
    ]
    group.tokens = torch.cat(parts).unflatten(0, (batch, frames))


def exchange_global(
    block: nn.Module,
    groups: list[FrameGroup],
    context: torch.Tensor,
    times: torch.Tensor,
) -> torch.Tensor:
    parts = [g.tokens.flatten(1, 2) for g in groups]
    frame_times = [g.frames.repeat_interleave(g.tokens.shape[2], 1) for g in groups]
    if len(parts) == 1 and context.shape[1] == 0:
        group = groups[0]
        coords = telemetry_times(frame_times[0][0])  # one group covers the full ordered exposure
        updated = block(parts[0], coords=coords, num_registers=0)
        group.tokens = updated.unflatten(1, group.tokens.shape[1:3])
        return context
    joined = torch.cat([*parts, context], dim=1)
    coords = telemetry_times(torch.cat([*frame_times, times], dim=1))
    updated = block(joined, coords=coords, num_registers=0)
    chunks = updated.split([p.shape[1] for p in parts] + [context.shape[1]], dim=1)
    for group, chunk in zip(groups, chunks):
        group.tokens = chunk.unflatten(1, group.tokens.shape[1:3])
    return chunks[-1]


class InterleavedExposureEncoder(nn.Module):
    """Alternate frame-local and cross-frame ('interleaved' or 'omega') self-attention with per-frame registers retained across pairs and discarded at exit."""

    def __init__(
        self,
        cfg: ExposureConfig,
        telemetry_adapters: Mapping[str, nn.Module] | None = None,
        *,
        command_scale: Any = 1.0,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.spatial = CommandFrameEncoder(cfg, command_scale=command_scale)
        self.frame_blocks = nn.ModuleList([
            ViT5Block(cfg.dim, cfg.heads, layerscale_init=1e-4) for _ in range(cfg.encoder_pairs)
        ])
        self.exchange_blocks = nn.ModuleList([
            ViT5Block(cfg.dim, cfg.heads, layerscale_init=1e-4) for _ in range(cfg.encoder_pairs)
        ])
        for block in (*self.frame_blocks, *self.exchange_blocks):
            block.apply(ViT5encoder._init_weights)
        self.telemetry_adapters = nn.ModuleDict(telemetry_adapters or {})
        if {"dm", "spots"}.intersection(self.telemetry_adapters):
            raise ValueError("The source names 'dm' and 'spots' are reserved")
        self.norm = nn.RMSNorm(cfg.dim)
        self.register_stages = (
            omega_register_stages(cfg.encoder_pairs) if cfg.encoder_attention == "omega" else ()
        )

    def attention_schedule(self) -> Iterator[tuple[str, nn.Module]]:
        """Yield complete pairs in execution order for either encoder variant."""
        for stage, (frame, exchange) in enumerate(zip(self.frame_blocks, self.exchange_blocks, strict=True)):
            yield "frame", frame
            yield ("register" if stage in self.register_stages else "global"), exchange

    def forward(
        self,
        frames: torch.Tensor,
        commands: torch.Tensor | None,
        patch_ids: torch.Tensor,
        *,
        command_rows: torch.Tensor | None = None,
        telemetry: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> ExposureMemory:
        cfg = self.cfg
        if frames.ndim != 4 or frames.shape[-2:] != (cfg.frame_size, cfg.frame_size):
            raise ValueError("Expected SHWFS electrons shaped [B,T,frame_size,frame_size]")
        batch, time = frames.shape[:2]
        if min(batch, time) < 1 or patch_ids.ndim != 3 or patch_ids.shape[:2] != (batch, time):
            raise ValueError("Expected nonempty exposures and aligned [B,T,V] detector indices")
        all_rows = torch.arange(time, device=frames.device).expand(batch, -1)
        if commands is not None and commands.shape != (batch, time, cfg.modes):
            raise ValueError("Applied commands must have shape [B,T,modes]")
        if command_rows is None:
            command_rows = all_rows if commands is not None else all_rows[:, :0]
        if command_rows.shape[1] == time or command_rows.shape[1] == 0:
            schedules = [(all_rows, commands if command_rows.shape[1] else None)]
        else:
            absent = torch.ones_like(all_rows, dtype=torch.bool).scatter_(1, command_rows, False)
            schedules = [(command_rows, commands), (all_rows[absent].reshape(batch, -1), None)]
        groups: list[FrameGroup] = []
        for rows, source in schedules:
            if rows.shape[1] == 0:
                continue
            ids = select_rows(patch_ids, rows)
            pixels = detector_spots(frames, cfg.patch_grid, rows[:, :, None], ids)
            applied = select_rows(source, rows) if source is not None else None
            tokens, coords = self.spatial.embed_visible(pixels, ids, applied)
            groups.append(FrameGroup(rows, tokens, coords))

        # Slower sources contribute a token only when a measurement exists.
        context_parts, time_parts = [], []
        for name, (values, positions) in (telemetry or {}).items():
            adapter = self.telemetry_adapters[name]
            validate_readings(values, positions, frames, adapter.features)
            encoded = adapter(values)
            if encoded.shape != (*positions.shape, cfg.dim):
                raise ValueError(f"{name} must return one dim-vector per reading")
            context_parts.append(encoded)
            time_parts.append(positions)
        context = torch.cat(context_parts, 1) if context_parts else tokens.new_empty((batch, 0, cfg.dim))
        times = torch.cat(time_parts, 1) if time_parts else all_rows[:, :0]
        registers = self.spatial.num_registers
        for role, block in self.attention_schedule():
            if role == "frame":
                for group in groups:
                    apply_frame_block(block, group, registers, cfg.frame_chunk)
            elif role == "register":
                exchange_registers(block, groups, registers)
            else:
                context = exchange_global(block, groups, context, times)

        count = patch_ids.shape[2]
        patches = groups[0].tokens[:, :, :count]
        if len(groups) > 1:
            patches = torch.cat([g.tokens[:, :, :count] for g in groups], 1)
            restore = torch.cat([g.frames for g in groups], 1).argsort(1)
            patches = select_rows(patches, restore)
        patches = self.norm(patches)
        applied = groups[0].tokens[:, :, count:-registers]
        if not command_rows.shape[1]:
            applied = patches.new_empty((batch, 0, cfg.command_tokens, cfg.dim))
        else:
            applied = self.norm(applied)
        context = self.norm(context)
        return ExposureMemory(patches, applied, patch_ids, context)


class PupilPatchQueries(nn.Module):
    """Project each native pupil patch and add its subaperture-center Fourier encoding."""

    def __init__(self, cfg: ExposureConfig, pupil_shape: tuple[int, int] = (256, 256)) -> None:
        super().__init__()
        self.grid = cfg.patch_grid
        self.pupil_shape = tuple(pupil_shape)
        if len(self.pupil_shape) != 2 or any(size <= 0 or size % self.grid for size in self.pupil_shape):
            raise ValueError("Each pupil dimension must divide evenly into the subaperture grid")
        dec_dim = cfg.effective_decoder_dim
        self.patch_h, self.patch_w = (size // self.grid for size in self.pupil_shape)
        self.projection = nn.Linear(self.patch_h * self.patch_w, dec_dim)
        self.position = FourierPosEmbed((self.grid, self.grid), dec_dim)
        nn.init.ones_(self.position.pos_gain)

    def forward(self, pupil: torch.Tensor) -> torch.Tensor:
        if pupil.shape != self.pupil_shape:
            raise ValueError(f"Expected the calibrated pupil shape {self.pupil_shape}, got {tuple(pupil.shape)}")
        patches = pupil.unfold(0, self.patch_h, self.patch_h).unfold(1, self.patch_w, self.patch_w)
        # Row-major order for both subapertures and samples within each subaperture.
        samples = patches.reshape(1, self.grid**2, self.patch_h * self.patch_w)
        return self.position(self.projection(samples))  # [1, grid_y * grid_x, dec_dim]


class AsymmetricPhaseCrossAttention(ViT5Attention):
    """2D-RoPE cross-attention projecting kv_dim encoder memory into dim decoder heads."""

    def __init__(
        self,
        dim: int,
        kv_dim: int,
        num_heads: int,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        rope_base: float = 1e-4,
        reg_rope_base: float = 1e-3,
    ) -> None:
        nn.Module.__init__(self)
        if dim <= 0 or kv_dim <= 0 or dim % num_heads != 0:
            raise ValueError("decoder dim must be positive and divisible by num_heads")
        self.dim = dim
        self.kv_dim = kv_dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if self.head_dim % 4 != 0:
            raise ValueError("head_dim must be divisible by 4 for 2D RoPE")

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(kv_dim, dim, bias=False)
        self.v_proj = nn.Linear(kv_dim, dim, bias=False)

        self.q_norm = nn.RMSNorm(normalized_shape=self.head_dim)
        self.k_norm = nn.RMSNorm(normalized_shape=self.head_dim)

        self.proj = nn.Linear(dim, dim, bias=True)
        self.attn_drop = attn_drop
        self.proj_drop = nn.Dropout(proj_drop)

        half = self.head_dim // 2
        self.patch_rope_x = RotaryEmbedding(half, base=rope_base)
        self.patch_rope_y = RotaryEmbedding(half, base=rope_base)
        self.reg_rope_x = RotaryEmbedding(half, base=reg_rope_base)
        self.reg_rope_y = RotaryEmbedding(half, base=reg_rope_base)

    def forward(
        self,
        x: torch.Tensor,
        hw: tuple[int, int] | None = None,
        num_registers: int = 4,
        query: torch.Tensor | None = None,
        query_hw: tuple[int, int] | None = None,
        query_num_registers: int = 4,
        memory_coords: torch.Tensor | None = None,
        query_coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        memory = x
        if query is None:
            raise ValueError("query must be provided for AsymmetricPhaseCrossAttention")
        b, _n_mem, c_mem = memory.shape
        bq, nq, cq = query.shape
        if bq != b or c_mem != self.kv_dim or cq != self.dim:
            raise ValueError(
                f"Expected query [B, Nq, {self.dim}] and memory [B, Nm, {self.kv_dim}], "
                f"got {tuple(query.shape)} and {tuple(memory.shape)}"
            )

        q = self._reshape_heads(self.q_proj(query))
        k = self._reshape_heads(self.k_proj(memory))
        v = self._reshape_heads(self.v_proj(memory))

        q = self.q_norm(q)
        k = self.k_norm(k)

        k = self._apply_rope_to_token_set(
            k,
            hw=hw,
            num_registers=num_registers,
            coords=memory_coords,
            device=memory.device,
            dtype=memory.dtype,
        )
        q = self._apply_rope_to_token_set(
            q,
            hw=query_hw,
            num_registers=query_num_registers,
            coords=query_coords,
            device=query.device,
            dtype=query.dtype,
        )

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(b, nq, self.dim)
        out = self.proj(out)
        return self.proj_drop(out)


class AsymmetricPhaseCrossBlock(nn.Module):
    """Phase-decoder 2D-RoPE cross-attention block with asymmetric memory width kv_dim -> dim."""

    def __init__(
        self,
        dim: int,
        kv_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        layerscale_init: float = 1e-4,
        rope_base: float = 1e-4,
        reg_rope_base: float = 1e-3,
    ) -> None:
        super().__init__()
        self.norm_kv = nn.RMSNorm(normalized_shape=kv_dim)
        self.norm1 = nn.RMSNorm(normalized_shape=dim)
        self.attn = AsymmetricPhaseCrossAttention(
            dim=dim,
            kv_dim=kv_dim,
            num_heads=num_heads,
            attn_drop=attn_drop,
            proj_drop=drop,
            rope_base=rope_base,
            reg_rope_base=reg_rope_base,
        )
        self.ls1 = LayerScale(dim, init_value=layerscale_init)
        self.norm2 = nn.RMSNorm(normalized_shape=dim)
        self.mlp = MLP(dim, mlp_ratio, drop)
        self.ls2 = LayerScale(dim, init_value=layerscale_init)

    def forward(
        self,
        x: torch.Tensor,
        hw: tuple[int, int] | None = None,
        num_registers: int = 4,
        coords: torch.Tensor | None = None,
        memory: torch.Tensor | None = None,
        memory_hw: tuple[int, int] | None = None,
        memory_num_registers: int = 0,
        memory_coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if memory is None:
            raise ValueError("memory must be provided for AsymmetricPhaseCrossBlock")
        if memory_hw is None and memory_coords is None:
            raise ValueError("memory_hw or memory_coords must be provided for cross-attention")
        q = self.norm1(x)
        m = self.norm_kv(memory)
        attn_out = self.attn(
            x=m,
            hw=memory_hw,
            num_registers=memory_num_registers,
            memory_coords=memory_coords,
            query=q,
            query_hw=hw,
            query_num_registers=num_registers,
            query_coords=coords,
        )
        x = x + self.ls1(attn_out)
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class OnAxisPhaseDecoder(nn.Module):
    def __init__(
        self,
        cfg: ExposureConfig,
        pupil: torch.Tensor,
        *,
        query_pupil_shape: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        shape = pupil.shape if query_pupil_shape is None else query_pupil_shape
        dec_dim = cfg.effective_decoder_dim
        self.query_embed = PupilPatchQueries(cfg, shape)
        self.blocks = nn.ModuleList([
            ViT5Block(dec_dim, cfg.heads, decoder=True)
            if dec_dim == cfg.dim
            else AsymmetricPhaseCrossBlock(dec_dim, cfg.dim, cfg.heads)
            for _ in range(cfg.phase_depth)
        ])
        self.norm = nn.RMSNorm(dec_dim)
        grid = cfg.patch_grid
        self.tile_h, self.tile_w = ((side + grid - 1) // grid for side in pupil.shape)
        self.phase_head = nn.Linear(dec_dim, self.tile_h * self.tile_w)
        self.frame_chunk = cfg.frame_chunk
        self.apply(ViT5encoder._init_weights)
        nn.init.ones_(self.query_embed.position.pos_gain)

    def forward(
        self,
        memory: torch.Tensor,
        patch_coords: torch.Tensor,
        pupil: torch.Tensor,
        *,
        query_pupil: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode [frames, subapertures, dim] into native pupil phase in J-band radians."""
        base_queries = self.query_embed(pupil if query_pupil is None else query_pupil)
        query_coords = self.query_embed.position.get_coords()
        grid = self.query_embed.grid
        maps = []
        for frames in memory.split(self.frame_chunk):
            q = base_queries.expand(frames.shape[0], -1, -1)
            for block in self.blocks:
                q = block(
                    q,
                    coords=query_coords,
                    num_registers=0,
                    memory=frames,
                    memory_coords=patch_coords,
                    memory_num_registers=0,
                )
            tiles = self.phase_head(self.norm(q)).reshape(q.shape[0], grid, grid, self.tile_h, self.tile_w)
            maps.append(tiles.permute(0, 1, 3, 2, 4).reshape(q.shape[0], grid * self.tile_h, grid * self.tile_w))
        phase = torch.cat(maps)
        if phase.shape[-2:] != pupil.shape:
            # A native size that is not divisible by grid needs a final sampling step.
            phase = F.interpolate(phase[:, None], size=pupil.shape, mode="bilinear", align_corners=False)[:, 0]
        return phase.masked_fill(pupil == 0, 0)


def psf_spatial_softmax(pixel_logits: torch.Tensor) -> torch.Tensor:
    """Normalize the flat pixel axis per query, using at least float32 precision."""
    if pixel_logits.dtype in (torch.float16, torch.bfloat16):
        pixel_logits = pixel_logits.float()
    peak, peak_index = pixel_logits.max(dim=-1, keepdim=True)

    # A literal zero at the selected peak makes its gradient come from the other pixels.
    shifted = (pixel_logits - peak).scatter(-1, peak_index, 0.0)
    other_weights = shifted.exp().scatter(-1, peak_index, 0.0)
    log_normalizer = torch.log1p(other_weights.sum(dim=-1, keepdim=True))
    return (shifted - log_normalizer).exp()


def _apply_rms_norm(norm: nn.RMSNorm, x: torch.Tensor) -> torch.Tensor:
    """Apply RMSNorm matching weight dtype to input dtype under autocast to avoid unfused fallback warnings."""
    if norm.weight is not None and x.dtype != norm.weight.dtype:
        return F.rms_norm(x, norm.normalized_shape, norm.weight.to(x.dtype), norm.eps)
    return norm(x)


def _filter_with_window_dar(
    spectral_filter: SpectralFilter,
    zenith_angle_deg: float | None,
    parallactic_angle_deg: float | None,
) -> SpectralFilter:
    """Return ``spectral_filter`` or a lightweight copy with per-window DAR angles validated."""
    if zenith_angle_deg is None and parallactic_angle_deg is None:
        return spectral_filter
    z_val = spectral_filter.zenith_angle_deg if zenith_angle_deg is None else zenith_angle_deg
    pa_val = spectral_filter.parallactic_angle_deg if parallactic_angle_deg is None else parallactic_angle_deg
    if isinstance(z_val, bool) or not math.isfinite(float(z_val)) or float(z_val) < 0.0 or float(z_val) >= 85.0:
        raise ValueError(f"zenith_angle_deg must satisfy 0.0 <= zenith_angle_deg < 85.0, got {z_val!r}")
    if isinstance(pa_val, bool) or not math.isfinite(float(pa_val)):
        raise ValueError(f"parallactic_angle_deg must be finite, got {pa_val!r}")
    return SpectralFilter._from_processed(
        wavelengths_nm=spectral_filter.wavelengths_nm,
        throughput=spectral_filter.throughput,
        weights=spectral_filter.weights,
        wavelengths_nm_f64=spectral_filter._wavelengths_nm_f64,
        effective_wavelength_nm=spectral_filter.effective_wavelength_nm,
        pixel_scale_mas=spectral_filter.pixel_scale_mas,
        diameter_m=spectral_filter.diameter_m,
        pixel_integration=spectral_filter.pixel_integration,
        rel_trim_tol=spectral_filter.rel_trim_tol,
        reference_spectrum=spectral_filter.reference_spectrum,
        zenith_angle_deg=float(z_val),
        parallactic_angle_deg=float(pa_val),
        name=spectral_filter.name,
    )


def _validate_window_weight(weight: Any) -> float:
    if isinstance(weight, bool):
        raise ValueError(f"Window weight must be a finite nonnegative float, got boolean {weight!r}")
    try:
        val = float(weight)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Window weight must be a finite nonnegative float, got {weight!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Window weight must be finite and nonnegative, got {weight!r}")
    return val


class _WeightedPSFCubeAccumulator:
    """O(1)-window precision accumulator (float64 on cpu/cuda, Kahan float32 on mps)."""

    def __init__(self, device: torch.device) -> None:
        self.use_kahan = device.type == "mps"
        self.acc: torch.Tensor | None = None
        self.comp: torch.Tensor | None = None
        self.total_weight: float = 0.0

    def add(self, psf: torch.Tensor, weight: float) -> None:
        if weight == 0.0:
            return
        if self.use_kahan:
            term = psf.float() * float(weight)
            if self.acc is None:
                self.acc = term.clone()
                self.comp = torch.zeros_like(term)
            else:
                assert self.comp is not None
                y = term - self.comp
                t = self.acc + y
                self.comp = (t - self.acc) - y
                self.acc = t
        else:
            term = psf.to(dtype=torch.float64) * float(weight)
            if self.acc is None:
                self.acc = term
            else:
                self.acc = self.acc + term
        self.total_weight += float(weight)

    def finalize(self) -> torch.Tensor:
        if self.acc is None or self.total_weight <= 0.0:
            raise ValueError("windows must contain at least one exposure window with strictly positive weight")
        return (self.acc / self.total_weight).to(dtype=torch.float32)


class PSFCrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, *, kv_dim: int | None = None) -> None:
        super().__init__()
        kv_width = dim if kv_dim is None else kv_dim
        if dim <= 0 or kv_width <= 0 or dim % num_heads:
            raise ValueError("dim must be divisible by heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(kv_width, dim, bias=False)
        self.v_proj = nn.Linear(kv_width, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=True)

    def _reshape_heads(self, t: torch.Tensor) -> torch.Tensor:
        b, n, c = t.shape
        return t.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def project_kv(
        self,
        key_input: torch.Tensor,
        value_input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = _apply_rms_norm(self.k_norm, self._reshape_heads(self.k_proj(key_input)))
        v = self._reshape_heads(self.v_proj(value_input))
        return k, v

    def forward_with_kv(
        self,
        query: torch.Tensor,
        k_heads: torch.Tensor,
        v_heads: torch.Tensor,
    ) -> torch.Tensor:
        b, nq, c = query.shape
        q = _apply_rms_norm(self.q_norm, self._reshape_heads(self.q_proj(query)))
        if q.dtype != k_heads.dtype:
            q = q.to(k_heads.dtype)
        out = F.scaled_dot_product_attention(q, k_heads, v_heads)
        return self.proj(out.transpose(1, 2).reshape(b, nq, c))

    def forward(
        self,
        query: torch.Tensor,
        key_input: torch.Tensor,
        value_input: torch.Tensor,
    ) -> torch.Tensor:
        k_heads, v_heads = self.project_kv(key_input, value_input)
        return self.forward_with_kv(query, k_heads, v_heads)


class PSFQueryBlock(nn.Module):
    def __init__(
        self,
        cfg: ExposureConfig,
        *,
        mlp_ratio: float = 4.0,
        layerscale_init: float = 1e-4,
    ) -> None:
        super().__init__()
        dec_dim = cfg.effective_decoder_dim
        self.norm_q = nn.RMSNorm(dec_dim)
        self.norm_kv = nn.RMSNorm(cfg.dim)
        self.cross = PSFCrossAttention(dec_dim, cfg.heads, kv_dim=cfg.dim)
        self.ls1 = LayerScale(dec_dim, init_value=layerscale_init)
        self.norm2 = nn.RMSNorm(dec_dim)
        self.mlp = MLP(dec_dim, mlp_ratio=mlp_ratio)
        self.ls2 = LayerScale(dec_dim, init_value=layerscale_init)

    def project_kv(
        self,
        memory_tokens: torch.Tensor,
        key_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_in = _apply_rms_norm(self.norm_kv, memory_tokens)
        k_in = v_in + key_pos.to(v_in.dtype)
        return self.cross.project_kv(k_in, v_in)

    def forward_with_kv(
        self,
        q: torch.Tensor,
        k_heads: torch.Tensor,
        v_heads: torch.Tensor,
    ) -> torch.Tensor:
        q = q + self.ls1(self.cross.forward_with_kv(_apply_rms_norm(self.norm_q, q), k_heads, v_heads))
        return q + self.ls2(self.mlp(_apply_rms_norm(self.norm2, q)))

    def forward(
        self,
        q: torch.Tensor,
        memory_tokens: torch.Tensor,
        key_pos: torch.Tensor,
    ) -> torch.Tensor:
        k_heads, v_heads = self.project_kv(memory_tokens, key_pos)
        return self.forward_with_kv(q, k_heads, v_heads)


class FieldPSFDecoder(nn.Module):
    def __init__(self, cfg: ExposureConfig, *, has_context: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        dec_dim = cfg.effective_decoder_dim
        self.embed = nn.Sequential(nn.Linear(3, dec_dim), nn.GELU(), nn.Linear(dec_dim, dec_dim))
        self.spot_pos_embed = FourierPosEmbed((cfg.patch_grid, cfg.patch_grid), cfg.dim)
        self.spot_type = nn.Parameter(torch.empty(1, 1, 1, cfg.dim))
        self.command_key_ids = (
            nn.Parameter(torch.empty(1, 1, cfg.command_tokens, cfg.dim))
            if cfg.psf_use_commands
            else None
        )
        self.context_type = nn.Parameter(torch.empty(1, 1, cfg.dim)) if has_context else None
        self.blocks = nn.ModuleList(PSFQueryBlock(cfg) for _ in range(cfg.psf_depth))
        self.norm = nn.RMSNorm(dec_dim)
        self.image = nn.Linear(dec_dim, cfg.stamp**2)
        self.flux = nn.Linear(dec_dim, 1)
        self.apply(ViT5encoder._init_weights)
        # Keep O(1) spatial visibility on single-layer cross-attention keys from step 0.
        nn.init.ones_(self.spot_pos_embed.pos_gain)
        nn.init.trunc_normal_(self.spot_type, std=0.02)
        if self.command_key_ids is not None:
            nn.init.trunc_normal_(self.command_key_ids, std=0.02)
        if self.context_type is not None:
            nn.init.trunc_normal_(self.context_type, std=0.02)

    def _build_memory_and_key_pos(self, memory: ExposureMemory) -> tuple[torch.Tensor, torch.Tensor]:
        spots = memory.subapertures.flatten(1, 2)
        batch = spots.shape[0]
        dtype = spots.dtype
        spot_table = self.spot_pos_embed.get_pos(device=spots.device, dtype=dtype)[0]
        spot_pos = (spot_table[memory.patch_ids] + self.spot_type.to(dtype)).flatten(1, 2)
        mem_parts = [spots]
        pos_parts = [spot_pos]
        if self.command_key_ids is not None and memory.commands.shape[1]:
            mem_parts.append(memory.commands.flatten(1, 2))
            cmd_pos = self.command_key_ids.to(dtype).expand(batch, memory.commands.shape[1], -1, -1).flatten(1, 2)
            pos_parts.append(cmd_pos)
        if memory.context is not None and memory.context.shape[1]:
            mem_parts.append(memory.context)
            if self.context_type is not None:
                ctx_pos = self.context_type.to(dtype).expand(batch, memory.context.shape[1], -1)
            else:
                ctx_pos = memory.context.new_zeros(memory.context.shape)
            pos_parts.append(ctx_pos)
        return torch.cat(mem_parts, dim=1), torch.cat(pos_parts, dim=1)

    def forward(self, memory: ExposureMemory, queries: torch.Tensor) -> torch.Tensor:
        if queries.ndim != 3 or queries.shape[0] != memory.subapertures.shape[0] or queries.shape[-1] != 3:
            raise ValueError("Expected science queries [B,Q,3] in arcsec, arcsec, nm")
        if not queries.isfinite().all() or (queries[..., 2] <= 0).any():
            raise ValueError("Query coordinates must be finite and wavelengths positive")
        field = queries[..., :2] / self.cfg.field_radius_arcsec
        band = torch.log(queries[..., 2:] / self.cfg.ref_nm)
        q = self.embed(torch.cat((field, band), -1).to(memory.subapertures.dtype))
        memory_tokens, key_pos = self._build_memory_and_key_pos(memory)
        for block in self.blocks:
            q = block(q, memory_tokens, key_pos)
        q = self.norm(q)
        pixel_fractions = psf_spatial_softmax(self.image(q))
        image = pixel_fractions * self.flux(q).sigmoid()
        return image.unflatten(-1, (self.cfg.stamp, self.cfg.stamp))

    def query_filter_psf(
        self,
        memory: ExposureMemory,
        field_xy: torch.Tensor,
        spectral_filter: SpectralFilter,
        *,
        pupil_diameter_px: int = 256,
    ) -> torch.Tensor:
        """Evaluate a 1D polychromatic filter query ``(field_xy [B, Q, 2], spectral_filter)`` under pixel_softmax."""
        if not isinstance(spectral_filter, SpectralFilter):
            raise TypeError(f"Expected a SpectralFilter instance, got {type(spectral_filter).__name__}")
        if field_xy.ndim != 3 or field_xy.shape[0] != memory.subapertures.shape[0] or field_xy.shape[-1] != 2:
            raise ValueError("Expected field_xy shaped [B, Q, 2] in arcsec")
        if not field_xy.isfinite().all():
            raise ValueError("Query coordinates must be finite")
        b_size, q_size, _ = field_xy.shape
        if q_size == 0:
            return memory.subapertures.new_empty((b_size, 0, self.cfg.stamp, self.cfg.stamp), dtype=torch.float32)

        stamp = self.cfg.stamp
        sf = spectral_filter.to(device=field_xy.device, dtype=torch.float32)
        gammas = sf.zoom_factors(
            pupil_diameter_px=pupil_diameter_px,
            fft_size=self.cfg.fft_size,
            device="cpu",
            dtype=torch.float64,
        )
        wl_cpu = sf._wavelengths_nm_f64
        px_integ = sf.pixel_integration
        out = field_xy.new_zeros((b_size, q_size, stamp, stamp), dtype=torch.float32)
        center_idx = float(stamp // 2)
        base_idx = torch.arange(stamp, device=field_xy.device, dtype=torch.float32) - center_idx
        nat_edges = torch.arange(stamp, device=field_xy.device, dtype=torch.float32)

        for m in range(sf.num_wavelengths):
            lam_m = float(wl_cpu[m].item())
            gamma_m = float(gammas[m].item())
            lam_col = field_xy.new_full((b_size, q_size, 1), lam_m)
            psf_m = self.forward(memory, torch.cat((field_xy, lam_col), dim=-1)).float()
            if not math.isclose(gamma_m, 1.0, rel_tol=0.0, abs_tol=1e-12) and stamp > 1:
                if px_integ and gamma_m > 1.0:
                    # Exact separable 2D box-area integration centered on native peak pixel [stamp//2, stamp//2 + 1].
                    box_center = center_idx + 0.5
                    lo = box_center + gamma_m * (base_idx - 0.5)
                    hi = box_center + gamma_m * (base_idx + 0.5)
                    w_1d = (
                        torch.minimum(hi[:, None], nat_edges[None, :] + 1.0)
                        - torch.maximum(lo[:, None], nat_edges[None, :])
                    ).clamp_min(0.0)
                    with _optical_autocast_disabled(field_xy.device):
                        psf_m = _ieee_fp32_matmul(
                            _ieee_fp32_matmul(w_1d, psf_m), w_1d.transpose(-2, -1)
                        ).clamp_min(0.0)
                else:
                    p_nat = center_idx + gamma_m * base_idx
                    norm = 2.0 * p_nat / float(stamp - 1) - 1.0
                    gy, gx = torch.meshgrid(norm, norm, indexing="ij")
                    grid = torch.stack((gx, gy), dim=-1).unsqueeze(0).expand(b_size * q_size, -1, -1, -1)
                    psf_m = F.grid_sample(
                        psf_m.reshape(b_size * q_size, 1, stamp, stamp),
                        grid,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=True,
                    ).reshape(b_size, q_size, stamp, stamp)
                    psf_m = (psf_m * (gamma_m * gamma_m)).clamp_min(0.0)
            out = out + sf.weights[m] * psf_m
        return out

    def accumulate_long_exposure_psf_cube(
        self,
        windows: Iterable[ExposureMemory | Mapping[str, Any]],
        field_xy: torch.Tensor,
        spectral_filter: SpectralFilter,
        *,
        pupil_diameter_px: int = 256,
    ) -> torch.Tensor:
        """Stream consecutive ``ExposureMemory`` windows in ``O(1)`` window memory into a weighted FoV PSF cube."""
        if not isinstance(spectral_filter, SpectralFilter):
            raise TypeError(f"Expected a SpectralFilter instance, got {type(spectral_filter).__name__}")
        acc = _WeightedPSFCubeAccumulator(field_xy.device)
        for item in windows:
            if isinstance(item, ExposureMemory):
                mem = item
                weight = 1.0
                sf_w = spectral_filter
            elif isinstance(item, Mapping):
                mem = item.get("memory")
                if not isinstance(mem, ExposureMemory):
                    raise TypeError("Each window dict for FieldPSFDecoder must contain an ExposureMemory under 'memory'")
                weight = _validate_window_weight(item.get("weight", 1.0))
                sf_w = _filter_with_window_dar(
                    spectral_filter,
                    item.get("zenith_angle_deg"),
                    item.get("parallactic_angle_deg"),
                )
            else:
                raise TypeError(f"Expected ExposureMemory or window dict, got {type(item).__name__}")
            if weight == 0.0:
                continue
            psf_w = self.query_filter_psf(mem, field_xy, sf_w, pupil_diameter_px=pupil_diameter_px)
            acc.add(psf_w, weight)
        return acc.finalize()


def _build_qr_zernike_basis(
    pupil: torch.Tensor,
    max_order: int,
) -> torch.Tensor:
    """Build piston-free QR-orthonormal Zernike basis ``[N_zern, H_p, W_p]`` over ``pupil > 0`` in CPU float64."""
    h_p, w_p = int(pupil.shape[0]), int(pupil.shape[1])
    mask = pupil.detach().to(device="cpu") > 0.0
    n_illum = int(mask.sum().item())
    if n_illum <= 1:
        return torch.zeros((1, h_p, w_p), dtype=torch.float32)

    y_1d = (torch.arange(h_p, dtype=torch.float64) + 0.5 - 0.5 * float(h_p)) / (0.5 * float(h_p))
    x_1d = (torch.arange(w_p, dtype=torch.float64) + 0.5 - 0.5 * float(w_p)) / (0.5 * float(w_p))
    yy, xx = torch.meshgrid(y_1d, x_1d, indexing="ij")
    y_m = yy[mask]
    x_m = xx[mask]
    rho = torch.hypot(y_m, x_m)
    theta = torch.atan2(y_m, x_m)

    max_modes = max(1, n_illum - 2) if n_illum > 2 else 1
    z_cols: list[torch.Tensor] = []
    for n in range(1, max_order + 1):
        for m in range(-n, n + 1, 2):
            if len(z_cols) >= max_modes:
                break
            abs_m = abs(m)
            rad = torch.zeros_like(rho)
            for k in range((n - abs_m) // 2 + 1):
                coeff = (
                    ((-1) ** k)
                    * math.factorial(n - k)
                    / (
                        math.factorial(k)
                        * math.factorial((n + abs_m) // 2 - k)
                        * math.factorial((n - abs_m) // 2 - k)
                    )
                )
                power = n - 2 * k
                rad = rad + float(coeff) * (rho.pow(power) if power > 0 else torch.ones_like(rho))
            if m > 0:
                col = rad * torch.cos(float(abs_m) * theta)
            elif m < 0:
                col = rad * torch.sin(float(abs_m) * theta)
            else:
                col = rad
            z_cols.append(col)
        if len(z_cols) >= max_modes:
            break

    n_zern = len(z_cols)
    piston = torch.ones((n_illum, 1), dtype=torch.float64)
    design = torch.cat((piston, torch.stack(z_cols, dim=1)), dim=1)  # [N_illum, 1 + N_zern]
    q_mat, _ = torch.linalg.qr(design, mode="reduced")
    q_modes = q_mat[:, 1:] * math.sqrt(float(n_illum))  # [N_illum, N_zern]

    basis = torch.zeros((n_zern, h_p, w_p), dtype=torch.float64)
    basis[:, mask] = q_modes.transpose(0, 1)
    return basis.to(dtype=torch.float32)


class VeranFieldPSFDecoder(nn.Module):
    """100% CNN-free multi-token pupil-grid Bayesian OTF + IEEE FP32 Separable Matrix DTFT PSF decoder."""

    def __init__(
        self,
        cfg: ExposureConfig,
        pupil: torch.Tensor,
        *,
        has_context: bool = False,
        field_chunk: int = 8,
    ) -> None:
        super().__init__()
        if type(field_chunk) is not int or field_chunk < 1:
            raise ValueError("field_chunk must be a positive integer")
        self.cfg = cfg
        cal_pupil = calibrated_amplitude(pupil)
        h_p, w_p = int(cal_pupil.shape[0]), int(cal_pupil.shape[1])
        self.pupil_shape = (h_p, w_p)
        self.field_chunk = min(field_chunk, 16)
        self.n_fft_otf = (
            cfg.fft_size
            if cfg.fft_size >= max(2 * h_p - 1, 2 * w_p - 1)
            else max(2 * h_p, 2 * w_p)
        )

        self.register_buffer("pupil", cal_pupil, persistent=False)
        pupil_mask = (cal_pupil > 0.0).to(torch.float32)
        self.register_buffer("_pupil_mask", pupil_mask, persistent=False)
        self.register_buffer("_pupil_mask_count", pupil_mask.sum().clamp_min(1.0), persistent=False)
        self.register_buffer("_pupil_energy", cal_pupil.square().sum(), persistent=False)

        # Adaptive multi-token pupil-grid geometry (8x8 = 64 tokens + 1 summary on 256x256 Subaru).
        g_q = min(8, max(2, min(h_p, w_p) // 8))
        pad_y = max(2, h_p // 8)
        pad_x = max(2, w_p // 8)
        h_pad = h_p + 2 * pad_y
        w_pad = w_p + 2 * pad_x
        k_max = min(cfg.coherent_fourier_max_cycles, max(1, min(h_p, w_p) // 2 - 1))
        k_box_y = int(math.ceil(float(k_max) * float(h_pad) / float(h_p)))
        k_box_x = int(math.ceil(float(k_max) * float(w_pad) / float(w_p)))
        p_h = min(int(math.ceil(float(h_pad) / float(g_q))), max(2, int(math.ceil(2.0 * float(k_box_y) / float(g_q)))))
        p_w = min(int(math.ceil(float(w_pad) / float(g_q))), max(2, int(math.ceil(2.0 * float(k_box_x) / float(g_q)))))

        self.query_grid = int(g_q)
        self.num_spatial_tokens = int(g_q * g_q)
        self.tokens_per_field = int(g_q * g_q + 1)
        self.pad_y = int(pad_y)
        self.pad_x = int(pad_x)
        self.h_pad = int(h_pad)
        self.w_pad = int(w_pad)
        self.patch_h = int(p_h)
        self.patch_w = int(p_w)
        self.coarse_h = int(g_q * p_h)
        self.coarse_w = int(g_q * p_w)
        self.coherent_max_cycles = int(k_max)

        dec_dim = cfg.effective_decoder_dim
        self.field_embed = nn.Sequential(nn.Linear(2, dec_dim), nn.GELU(), nn.Linear(dec_dim, dec_dim))
        self.pupil_query_pos = FourierPosEmbed((g_q, g_q), dec_dim)
        self.spatial_query_token = nn.Parameter(torch.empty(1, 1, 1, dec_dim))
        self.summary_query_token = nn.Parameter(torch.empty(1, 1, 1, dec_dim))

        self.spot_pos_embed = FourierPosEmbed((cfg.patch_grid, cfg.patch_grid), cfg.dim)
        self.spot_type = nn.Parameter(torch.empty(1, 1, 1, cfg.dim))
        self.command_key_ids = (
            nn.Parameter(torch.empty(1, 1, cfg.command_tokens, cfg.dim))
            if cfg.psf_use_commands
            else None
        )
        self.context_type = nn.Parameter(torch.empty(1, 1, cfg.dim)) if has_context else None
        self.blocks = nn.ModuleList(PSFQueryBlock(cfg) for _ in range(cfg.psf_depth))
        self.norm = nn.RMSNorm(dec_dim)

        # 1. Gibbs-free low-order QR-orthonormal Zernike coherent branch (27 modes at n_max=6 on Subaru).
        n_max = min(cfg.zernike_max_order, max(1, min(h_p, w_p) // 8))
        self.zernike_max_order = int(n_max)
        zernike_basis = _build_qr_zernike_basis(cal_pupil, n_max)
        self.num_zernike_modes = int(zernike_basis.shape[0])
        self.register_buffer("_zernike_basis", zernike_basis, persistent=False)
        padded_mask = torch.zeros((h_pad, w_pad), dtype=torch.float32)
        padded_mask[pad_y : pad_y + h_p, pad_x : pad_x + w_p] = pupil_mask
        patch_illum = F.adaptive_avg_pool2d(padded_mask[None, None], (g_q, g_q)).reshape(g_q * g_q, 1)
        illum_total = float(patch_illum.sum().item())
        if illum_total > 0.0:
            spatial_pool_weights = patch_illum / illum_total
        else:
            spatial_pool_weights = torch.full((g_q * g_q, 1), 1.0 / float(g_q * g_q), dtype=torch.float32)
        self.register_buffer("_spatial_pool_weights", spatial_pool_weights, persistent=False)
        self.zernike_head = nn.Linear(dec_dim, self.num_zernike_modes)

        # 2. 1.25 D padded closed-loop-preconditioned local-patch Fourier speckle branch.
        self.patch_head = nn.Linear(dec_dim, p_h * p_w)
        ky_int = torch.fft.fftfreq(self.coarse_h, dtype=torch.float64) * float(self.coarse_h)
        kx_int = torch.fft.rfftfreq(self.coarse_w, dtype=torch.float64) * float(self.coarse_w)
        ky_g, kx_g = torch.meshgrid(ky_int, kx_int, indexing="ij")
        ky_phys = ky_g * (float(h_p) / float(h_pad))
        kx_phys = kx_g * (float(w_p) / float(w_pad))
        kr_phys = torch.hypot(ky_phys, kx_phys)

        active = (
            ((kx_g > 0.0) | ((kx_g == 0.0) & (ky_g > 0.0)))
            & (kr_phys <= float(k_max))
            & (ky_g.abs() < 0.5 * float(self.coarse_h))
            & (kx_g < 0.5 * float(self.coarse_w))
        )
        src_rows, src_cols = active.nonzero(as_tuple=True)
        if src_rows.numel() == 0:
            raise ValueError(f"Pupil shape {self.pupil_shape} has no active Fourier modes inside K_max={k_max}")

        ky_sel = torch.round(ky_int[src_rows]).to(torch.long)
        kx_sel = torch.round(kx_int[src_cols]).to(torch.long)
        dst_rows = ky_sel % h_pad
        dst_cols = kx_sel
        zero_x_idx = (dst_cols == 0).nonzero(as_tuple=False).flatten()
        dst_conj_rows = (-dst_rows[zero_x_idx]) % h_pad

        raw_env = (1.0 + (kr_phys[src_rows, src_cols] / 12.0).square()).pow(-11.0 / 12.0)
        rms_norm = math.sqrt((2.0 / float(h_pad * w_pad)) * float(raw_env.square().sum().item()))
        mode_scale = (raw_env / rms_norm).to(torch.float32)

        self.num_fourier_modes = int(src_rows.numel())
        self.register_buffer("_fourier_src_rows", src_rows.to(torch.long), persistent=False)
        self.register_buffer("_fourier_src_cols", src_cols.to(torch.long), persistent=False)
        self.register_buffer("_fourier_dst_rows", dst_rows.to(torch.long), persistent=False)
        self.register_buffer("_fourier_dst_cols", dst_cols.to(torch.long), persistent=False)
        self.register_buffer("_fourier_zero_x_idx", zero_x_idx.to(torch.long), persistent=False)
        self.register_buffer("_fourier_dst_conj_rows", dst_conj_rows.to(torch.long), persistent=False)
        self.register_buffer("_fourier_scale", mode_scale, persistent=False)

        # 3. Dual-RMSNorm + 3-param Cholesky tip-tilt jitter + 6 variance-normalized compact log-Hann rings.
        hann_radial, hann_harmonics = build_compact_hann_psd_templates(
            self.n_fft_otf,
            num_rings=cfg.uncert_polar_rings,
            dtype=torch.float32,
        )
        self.register_buffer("hann_radial_templates", hann_radial, persistent=False)
        self.register_buffer("hann_angular_harmonics", hann_harmonics, persistent=False)
        self.uncert_mean_norm = nn.RMSNorm(dec_dim)
        self.uncert_std_norm = nn.RMSNorm(dec_dim)
        self.uncert_head = nn.Linear(2 * dec_dim + 6, uncertainty_logit_dim(cfg.uncert_polar_rings))

        # Cached native gamma == 1.0, pixel_integration == False Separable Matrix DTFT tables.
        cos_y, sin_y = build_dtft_matrices(2 * h_p - 1, cfg.stamp, cfg.fft_size, gamma=1.0, dtype=torch.float32)
        if h_p == w_p:
            cos_x, sin_x = cos_y, sin_y
        else:
            cos_x, sin_x = build_dtft_matrices(2 * w_p - 1, cfg.stamp, cfg.fft_size, gamma=1.0, dtype=torch.float32)
        self.register_buffer("_dtft_cos_y", cos_y, persistent=False)
        self.register_buffer("_dtft_sin_y", sin_y, persistent=False)
        self.register_buffer("_dtft_cos_x", cos_x, persistent=False)
        self.register_buffer("_dtft_sin_x", sin_x, persistent=False)

        self.apply(ViT5encoder._init_weights)
        nn.init.ones_(self.pupil_query_pos.pos_gain)
        nn.init.ones_(self.spot_pos_embed.pos_gain)
        nn.init.trunc_normal_(self.spatial_query_token, std=0.02)
        nn.init.trunc_normal_(self.summary_query_token, std=0.02)
        nn.init.trunc_normal_(self.spot_type, std=0.02)
        if self.command_key_ids is not None:
            nn.init.trunc_normal_(self.command_key_ids, std=0.02)
        if self.context_type is not None:
            nn.init.trunc_normal_(self.context_type, std=0.02)
        nn.init.trunc_normal_(self.zernike_head.weight, std=0.02)
        nn.init.zeros_(self.zernike_head.bias)
        nn.init.trunc_normal_(self.patch_head.weight, std=0.02)
        nn.init.zeros_(self.patch_head.bias)
        nn.init.trunc_normal_(self.uncert_head.weight, std=0.02)
        nn.init.zeros_(self.uncert_head.bias)

    def _build_per_frame_memory_and_key_pos(
        self, memory: ExposureMemory
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spots = memory.subapertures  # [B, T, A, dim]
        batch, time_steps = spots.shape[:2]
        dtype = spots.dtype
        spot_table = self.spot_pos_embed.get_pos(device=spots.device, dtype=dtype)[0]
        spot_pos = spot_table[memory.patch_ids] + self.spot_type.to(dtype)  # [B, T, A, dim]
        mem_parts = [spots]
        pos_parts = [spot_pos]

        if self.command_key_ids is not None and memory.commands.shape[1]:
            cmd_t = memory.commands.shape[1]
            if cmd_t == time_steps:
                mem_parts.append(memory.commands)
                cmd_pos = self.command_key_ids.to(dtype).expand(batch, time_steps, -1, -1)
                pos_parts.append(cmd_pos)
            else:
                flat_cmd = memory.commands.flatten(1, 2).unsqueeze(1).expand(batch, time_steps, -1, -1)
                mem_parts.append(flat_cmd)
                cmd_pos = (
                    self.command_key_ids.to(dtype)
                    .expand(batch, cmd_t, -1, -1)
                    .flatten(1, 2)
                    .unsqueeze(1)
                    .expand(batch, time_steps, -1, -1)
                )
                pos_parts.append(cmd_pos)

        if memory.context is not None and memory.context.shape[1]:
            ctx = memory.context.unsqueeze(1).expand(batch, time_steps, -1, -1)
            mem_parts.append(ctx)
            if self.context_type is not None:
                ctx_pos = self.context_type.to(dtype).unsqueeze(1).expand(batch, time_steps, memory.context.shape[1], -1)
            else:
                ctx_pos = ctx.new_zeros(ctx.shape)
            pos_parts.append(ctx_pos)

        mem_cat = torch.cat(mem_parts, dim=2).flatten(0, 1)  # [B*T, K_len, dim]
        pos_cat = torch.cat(pos_parts, dim=2).flatten(0, 1)  # [B*T, K_len, dim]
        return mem_cat, pos_cat

    def _normalize_and_clamp_field_xy(self, field_xy: torch.Tensor) -> torch.Tensor:
        """Normalize ``field_xy`` by ``field_radius_arcsec``, warning and radially clamping OOD coordinates."""
        norm_xy = field_xy.float() / float(self.cfg.field_radius_arcsec)
        box_norm = norm_xy.abs().amax(dim=-1, keepdim=True)
        if bool((box_norm.detach() > 1.0 + 1e-6).any().item()):
            warnings.warn(
                f"VeranFieldPSFDecoder received out-of-domain field coordinates beyond "
                f"±{self.cfg.field_radius_arcsec} arcsec; radially clamping onto the [-1, +1]^2 field boundary.",
                UserWarning,
                stacklevel=3,
            )
            norm_xy = norm_xy / box_norm.clamp_min(1.0)
        return norm_xy

    def _build_field_query_tokens(self, field_xy: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Build ``[B, Q_f, G_q^2 + 1, dec_dim]`` query tokens (spatial pupil patches + 1 summary token)."""
        norm_xy = self._normalize_and_clamp_field_xy(field_xy).to(dtype)
        field_emb = self.field_embed(norm_xy)  # [B, Q_f, dec_dim]
        q_dtype = field_emb.dtype
        pupil_pos = self.pupil_query_pos.get_pos(device=field_xy.device, dtype=q_dtype)[0]  # [G_q^2, dec_dim]
        spatial_q = field_emb.unsqueeze(2) + pupil_pos[None, None, :, :] + self.spatial_query_token.to(q_dtype)
        summary_q = field_emb.unsqueeze(2) + self.summary_query_token.to(q_dtype)
        return torch.cat((spatial_q, summary_q), dim=2)

    def _project_block_kv(
        self,
        memory: ExposureMemory,
        *,
        _cached_mem: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        mem_tokens, key_pos = (
            self._build_per_frame_memory_and_key_pos(memory) if _cached_mem is None else _cached_mem
        )
        return [block.project_kv(mem_tokens, key_pos) for block in self.blocks]

    def decode_field_latents(
        self,
        memory: ExposureMemory,
        field_xy: torch.Tensor,
        *,
        _cached_mem: tuple[torch.Tensor, torch.Tensor] | None = None,
        _cached_block_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run checkpointed fused per-frame cross-attention on ``field_xy [B, Q_f, 2]`` -> ``(spatial_t, summary_t)``."""
        batch, time_steps = memory.subapertures.shape[:2]
        q_f = field_xy.shape[1]
        q_base = self._build_field_query_tokens(field_xy, memory.subapertures.dtype)
        tpf = self.tokens_per_field
        # Explicitly keep query residual stream in FP32 so LayerScale(1e-4) temporal variance survives bf16 autocast.
        q = (
            q_base.float()
            .unsqueeze(1)
            .expand(batch, time_steps, q_f, tpf, -1)
            .reshape(batch * time_steps, q_f * tpf, -1)
        )

        block_kv = (
            self._project_block_kv(memory, _cached_mem=_cached_mem)
            if _cached_block_kv is None
            else _cached_block_kv
        )
        for block, (k_heads, v_heads) in zip(self.blocks, block_kv, strict=True):
            use_ckpt = torch.is_grad_enabled() and (
                q.requires_grad
                or k_heads.requires_grad
                or v_heads.requires_grad
                or any(p.requires_grad for p in block.parameters())
            )
            if use_ckpt:
                q = torch.utils.checkpoint.checkpoint(
                    block.forward_with_kv,
                    q,
                    k_heads,
                    v_heads,
                    use_reentrant=False,
                )
            else:
                q = block.forward_with_kv(q, k_heads, v_heads)
        q_out = _apply_rms_norm(self.norm, q).reshape(batch, time_steps, q_f, tpf, -1)
        spatial_t = q_out[:, :, :, : self.num_spatial_tokens, :]
        summary_t = q_out[:, :, :, self.num_spatial_tokens, :]
        return spatial_t, summary_t

    def predict_coherent_phase(
        self,
        spatial_t: torch.Tensor,
        *,
        return_modes: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map ``spatial_t [..., G_q^2, dec_dim]`` -> zero-piston illuminated pupil phase ``[..., H_p, W_p]`` in float32."""
        h_p, w_p = self.pupil_shape
        lead_shape = spatial_t.shape[:-2]
        with _optical_autocast_disabled(spatial_t.device):
            # 1. Pupil-overlap-weighted Gibbs-free QR-orthonormal Zernike low-order phase
            pool_w = self._spatial_pool_weights.to(device=spatial_t.device, dtype=torch.float32)
            pooled = (spatial_t.float() * pool_w).sum(dim=-2).to(dtype=self.zernike_head.weight.dtype)
            z_coeffs = self.zernike_head(pooled).float() * (1.0 / math.sqrt(float(self.num_zernike_modes)))
            z_basis_flat = self._zernike_basis.float().reshape(self.num_zernike_modes, h_p * w_p)
            phase_zern = _ieee_fp32_matmul(z_coeffs, z_basis_flat).reshape(*lead_shape, h_p, w_p)

            # 2. 1.25 D padded closed-loop-preconditioned local-patch Fourier speckle phase
            patches = self.patch_head(spatial_t.to(dtype=self.patch_head.weight.dtype)).float()
            g_q = self.query_grid
            n_lead = len(lead_shape)
            coarse = (
                patches.reshape(*lead_shape, g_q, g_q, self.patch_h, self.patch_w)
                .permute(*range(n_lead), n_lead, n_lead + 2, n_lead + 1, n_lead + 3)
                .reshape(*lead_shape, self.coarse_h, self.coarse_w)
            )
            spec_coarse = torch.fft.rfft2(coarse, norm="ortho")
            selected = spec_coarse[..., self._fourier_src_rows, self._fourier_src_cols] * self._fourier_scale.float()

            spec_pad = torch.zeros(
                (*lead_shape, self.h_pad, self.w_pad // 2 + 1),
                device=spatial_t.device,
                dtype=torch.complex64,
            )
            spec_pad[..., self._fourier_dst_rows, self._fourier_dst_cols] = selected
            if self._fourier_zero_x_idx.numel() > 0:
                spec_pad[..., self._fourier_dst_conj_rows, 0] = selected[..., self._fourier_zero_x_idx].conj()
            phase_pad = torch.fft.irfft2(spec_pad, s=(self.h_pad, self.w_pad), norm="ortho")
            phase_fourier = phase_pad[..., self.pad_y : self.pad_y + h_p, self.pad_x : self.pad_x + w_p]

            phase = phase_zern + phase_fourier
            mask = self._pupil_mask.float()
            piston = (phase * mask).sum(dim=(-2, -1), keepdim=True) / self._pupil_mask_count.float()
            phase_out = (phase - piston) * mask
            if return_modes:
                return phase_out, z_coeffs, selected
            return phase_out

    def predict_uncertainty_structure_function(
        self,
        summary_t: torch.Tensor,
        field_xy: torch.Tensor,
    ) -> torch.Tensor:
        """Map summary tokens ``[B, T, Q_f, dec_dim]`` + ``field_xy [B, Q_f, 2]`` -> ``D_sigma2 [B, Q_f, 2*H_p - 1, 2*W_p - 1]``."""
        with _optical_autocast_disabled(summary_t.device):
            u_f32 = summary_t.float()
            u_mean = u_f32.mean(dim=1)
            norm_mean = _apply_rms_norm(
                self.uncert_mean_norm,
                u_mean.to(dtype=self.uncert_mean_norm.weight.dtype),
            ).float()
            if u_f32.shape[1] > 1:
                u_var = (u_f32 - u_mean.unsqueeze(1)).square().mean(dim=1)
                u_std = (u_var + 1e-5).sqrt()
                norm_std = _apply_rms_norm(
                    self.uncert_std_norm,
                    u_std.to(dtype=self.uncert_std_norm.weight.dtype),
                ).float()
                log_std_mag = 0.5 * torch.log1p(u_var.mean(dim=-1, keepdim=True) * 1e5)
            else:
                norm_std = (
                    _apply_rms_norm(
                        self.uncert_std_norm,
                        torch.zeros_like(u_mean, dtype=self.uncert_std_norm.weight.dtype),
                    ).float()
                    * 0.0
                )
                log_std_mag = u_mean.new_zeros((*u_mean.shape[:-1], 1))

            norm_xy = self._normalize_and_clamp_field_xy(field_xy)
            nx = norm_xy[..., 0]
            ny = norm_xy[..., 1]
            r_sq = nx.square() + ny.square()
            r_safe = (r_sq + 1e-12).sqrt()
            nr = r_sq / r_safe
            denom = 1.0 + r_sq
            cos2a_bounded = (nx.square() - ny.square()) / denom
            sin2a_bounded = (2.0 * nx * ny) / denom
            field_inv = torch.stack((nr, nx, ny, cos2a_bounded, sin2a_bounded), dim=-1)

            feats = torch.cat((norm_mean, norm_std, log_std_mag, field_inv), dim=-1)
            logits = self.uncert_head(feats.to(dtype=self.uncert_head.weight.dtype)).float()
            return uncertainty_structure_function_from_logits(
                logits,
                self.pupil_shape,
                self.hann_radial_templates,
                self.hann_angular_harmonics,
                softplus_bias=-3.0,
            )

    def _project_otf_to_psf(
        self,
        r_total: torch.Tensor,
        gamma: float,
        *,
        pixel_integration: bool = False,
    ) -> torch.Tensor:
        if math.isclose(gamma, 1.0, rel_tol=0.0, abs_tol=1e-12) and not pixel_integration:
            return separable_matrix_dtft(
                r_total,
                self.cfg.stamp,
                self.cfg.fft_size,
                gamma=1.0,
                pixel_integration=False,
                cos_y=self._dtft_cos_y,
                sin_y=self._dtft_sin_y,
                cos_x=self._dtft_cos_x,
                sin_x=self._dtft_sin_x,
            )
        return separable_matrix_dtft(
            r_total,
            self.cfg.stamp,
            self.cfg.fft_size,
            gamma=gamma,
            pixel_integration=pixel_integration,
        )

    def query_filter_psf(
        self,
        memory: ExposureMemory,
        field_xy: torch.Tensor,
        spectral_filter: SpectralFilter,
        *,
        pupil_diameter_px: int | None = None,
    ) -> torch.Tensor:
        """Synthesize 1D polychromatic ``[B, Q, stamp, stamp]`` PSFs in ``O(P)`` memory with tilt + DAR + Brillouin DTFT."""
        if not isinstance(spectral_filter, SpectralFilter):
            raise TypeError(f"Expected a SpectralFilter instance, got {type(spectral_filter).__name__}")
        if field_xy.ndim != 3 or field_xy.shape[0] != memory.subapertures.shape[0] or field_xy.shape[-1] != 2:
            raise ValueError("Expected field_xy shaped [B, Q, 2] in arcsec")
        if not field_xy.isfinite().all():
            raise ValueError("Query coordinates must be finite")
        b_size, q_size, _ = field_xy.shape
        if q_size == 0:
            return memory.subapertures.new_empty((b_size, 0, self.cfg.stamp, self.cfg.stamp), dtype=torch.float32)

        pup_px = max(self.pupil_shape) if pupil_diameter_px is None else int(pupil_diameter_px)
        sf = spectral_filter.to(device=field_xy.device, dtype=torch.float32)
        gammas = sf.zoom_factors(
            pupil_diameter_px=pup_px,
            fft_size=self.cfg.fft_size,
            device="cpu",
            dtype=torch.float64,
        )
        dar_y_cpu, dar_x_cpu = sf.dar_shifts_px(
            pupil_diameter_px=pup_px,
            fft_size=self.cfg.fft_size,
            device="cpu",
            dtype=torch.float64,
        )
        wl_cpu = sf._wavelengths_nm_f64
        m_count = sf.num_wavelengths
        px_integ = sf.pixel_integration
        fast_native_mono = (
            m_count == 1
            and sf.zenith_angle_deg == 0.0
            and math.isclose(float(gammas[0].item()), 1.0, rel_tol=0.0, abs_tol=1e-12)
            and not px_integ
        )

        cached_block_kv = self._project_block_kv(memory)
        out_chunks: list[torch.Tensor] = []
        for q_start in range(0, q_size, self.field_chunk):
            q_stop = min(q_start + self.field_chunk, q_size)
            xy_chunk = field_xy[:, q_start:q_stop]
            spatial_t, summary_t = self.decode_field_latents(
                memory, xy_chunk, _cached_block_kv=cached_block_kv
            )
            d_sigma2 = self.predict_uncertainty_structure_function(summary_t, xy_chunk)

            # Hoist coherent phase decoding ONCE outside the wavelength loop.
            phase_bqt = self.predict_coherent_phase(spatial_t.transpose(1, 2))  # [B, Q_c, T, H_p, W_p]
            assert torch.is_tensor(phase_bqt)

            if fast_native_mono:
                lam_0 = float(wl_cpu[0].item())
                r_coh = coherent_pupil_lag_otf(
                    phase_bqt,
                    self.pupil,
                    lam_0,
                    ref_nm=self.cfg.ref_nm,
                    n_fft=self.n_fft_otf,
                    frame_chunk=self.cfg.otf_frame_chunk,
                    validate_pupil=False,
                )
                r_unc = uncertainty_pupil_lag_otf(d_sigma2, lam_0, ref_nm=self.cfg.ref_nm, max_exponent=40.0)
                out_chunks.append(self._project_otf_to_psf(r_coh * r_unc, 1.0, pixel_integration=False))
                continue

            r_nodes, interp_mat, g_bar_y, g_bar_x = de_tilted_chebyshev_coherent_otf(
                phase_bqt,
                self.pupil,
                wl_cpu,
                ref_nm=self.cfg.ref_nm,
                n_fft=self.n_fft_otf,
                frame_chunk=self.cfg.otf_frame_chunk,
                validate_pupil=False,
                return_nodes=True,
            )  # O(P) coherent OTF storage [B, Q_c, P, L_y, L_x]

            chunk_psf = field_xy.new_zeros((b_size, q_stop - q_start, self.cfg.stamp, self.cfg.stamp), dtype=torch.float32)
            for m in range(m_count):
                lam_m = float(wl_cpu[m].item())
                gamma_m = float(gammas[m].item())
                s_m = float(self.cfg.ref_nm) / lam_m
                tilt_scale = (s_m * float(self.cfg.fft_size)) / (2.0 * math.pi * gamma_m)
                shift_y_m = g_bar_y * tilt_scale + float(dar_y_cpu[m].item())
                shift_x_m = g_bar_x * tilt_scale + float(dar_x_cpu[m].item())
                r_tilde_m = interpolate_chebyshev_otf_slice(r_nodes, interp_mat[m])
                r_unc_m = uncertainty_pupil_lag_otf(d_sigma2, lam_m, ref_nm=self.cfg.ref_nm, max_exponent=40.0)
                psf_m = separable_matrix_dtft(
                    r_tilde_m * r_unc_m,
                    self.cfg.stamp,
                    self.cfg.fft_size,
                    gamma=gamma_m,
                    shift_y_px=shift_y_m,
                    shift_x_px=shift_x_m,
                    pixel_integration=px_integ,
                )
                chunk_psf = chunk_psf + sf.weights[m] * psf_m
            out_chunks.append(chunk_psf)
        return torch.cat(out_chunks, dim=1)

    def accumulate_long_exposure_psf_cube(
        self,
        windows: Iterable[ExposureMemory | Mapping[str, Any]],
        field_xy: torch.Tensor,
        spectral_filter: SpectralFilter,
        *,
        pupil_diameter_px: int | None = None,
    ) -> torch.Tensor:
        """Stream consecutive ``ExposureMemory`` windows in ``O(1)`` window memory into a weighted FoV PSF cube."""
        if not isinstance(spectral_filter, SpectralFilter):
            raise TypeError(f"Expected a SpectralFilter instance, got {type(spectral_filter).__name__}")
        acc = _WeightedPSFCubeAccumulator(field_xy.device)
        for item in windows:
            if isinstance(item, ExposureMemory):
                mem = item
                weight = 1.0
                sf_w = spectral_filter
            elif isinstance(item, Mapping):
                mem = item.get("memory")
                if not isinstance(mem, ExposureMemory):
                    raise TypeError("Each window dict for VeranFieldPSFDecoder must contain an ExposureMemory under 'memory'")
                weight = _validate_window_weight(item.get("weight", 1.0))
                sf_w = _filter_with_window_dar(
                    spectral_filter,
                    item.get("zenith_angle_deg"),
                    item.get("parallactic_angle_deg"),
                )
            else:
                raise TypeError(f"Expected ExposureMemory or window dict, got {type(item).__name__}")
            if weight == 0.0:
                continue
            psf_w = self.query_filter_psf(mem, field_xy, sf_w, pupil_diameter_px=pupil_diameter_px)
            acc.add(psf_w, weight)
        return acc.finalize()

    def forward(
        self,
        memory: ExposureMemory,
        queries: torch.Tensor,
        *,
        return_parity_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        """Drop-in ``[B, Q, 3]`` ``(x_arcsec, y_arcsec, wavelength_nm)`` decoding with ``(x, y)`` deduplication."""
        if queries.ndim != 3 or queries.shape[0] != memory.subapertures.shape[0] or queries.shape[-1] != 3:
            raise ValueError("Expected science queries [B,Q,3] in arcsec, arcsec, nm")
        b_size, q_total, _ = queries.shape
        if q_total == 0:
            empty_psf = memory.subapertures.new_empty((b_size, 0, self.cfg.stamp, self.cfg.stamp), dtype=torch.float32)
            if return_parity_aux:
                return empty_psf, {
                    "on_axis_phase": None,
                    "on_axis_batch_idx": None,
                    "unique_xy": queries[..., :2],
                    "z_coeffs": None,
                    "fourier_modes": None,
                }
            return empty_psf
        if not queries.isfinite().all() or (queries[..., 2] <= 0.0).any():
            raise ValueError("Query coordinates must be finite and wavelengths positive")

        xy = queries[..., :2]
        lam_all = queries[..., 2]

        # Deduplicate shared (x, y) coordinates across queries while preserving first-seen order.
        eq = (xy[:, :, None, :] == xy[:, None, :, :]).all(dim=(0, 3))  # [Q, Q]
        first_match = eq.to(torch.int64).argmax(dim=1)  # [Q]
        rep_indices = (first_match == torch.arange(q_total, device=queries.device)).nonzero(as_tuple=False).flatten()
        pos_in_rep = torch.empty((q_total,), dtype=torch.long, device=queries.device)
        pos_in_rep[rep_indices] = torch.arange(rep_indices.numel(), device=queries.device)
        inv_cpu = pos_in_rep[first_match].detach().cpu().tolist()
        q_unique = int(rep_indices.numel())
        unique_xy = xy[:, rep_indices, :]  # [B, Q_f, 2]

        lam_cpu = lam_all.detach().to(device="cpu", dtype=torch.float64)
        lam_shared_across_b = True if b_size == 1 else bool((lam_cpu == lam_cpu[:1]).all().item())

        cached_block_kv = self._project_block_kv(memory)
        z_chunks: list[torch.Tensor] = []
        f_chunks: list[torch.Tensor] = []
        on_axis_phases: list[torch.Tensor] = []
        on_axis_batches: list[int] = []
        seen_on_axis_b: set[int] = set()

        fourier_parseval_scale = math.sqrt(2.0 / float(self.h_pad * self.w_pad))

        def _capture_parity_aux(
            xy_c: torch.Tensor,
            phase_c: torch.Tensor,
            z_c: torch.Tensor,
            f_c: torch.Tensor,
        ) -> None:
            z_chunks.append(z_c)
            f_real = torch.view_as_real(f_c * fourier_parseval_scale).flatten(-2).to(dtype=torch.float32)
            f_chunks.append(f_real)
            is_on = (xy_c.detach().abs() <= 1e-6).all(dim=-1)  # [B, Q_c]
            b_idx_t, u_idx_t = is_on.nonzero(as_tuple=True)
            for b_i, u_i in zip(b_idx_t.tolist(), u_idx_t.tolist()):
                if b_i not in seen_on_axis_b:
                    seen_on_axis_b.add(b_i)
                    on_axis_batches.append(b_i)
                    on_axis_phases.append(phase_c[b_i, u_i])

        def _build_parity_dict() -> dict[str, torch.Tensor | None]:
            if on_axis_phases:
                oa_phase: torch.Tensor | None = torch.stack(on_axis_phases, dim=0)
                oa_batch: torch.Tensor | None = torch.tensor(
                    on_axis_batches, device=queries.device, dtype=torch.long
                )
            else:
                oa_phase = None
                oa_batch = None
            return {
                "on_axis_phase": oa_phase,
                "on_axis_batch_idx": oa_batch,
                "unique_xy": unique_xy,
                "z_coeffs": torch.cat(z_chunks, dim=1) if z_chunks else None,
                "fourier_modes": torch.cat(f_chunks, dim=1) if f_chunks else None,
            }

        if lam_shared_across_b:
            out_slots: list[torch.Tensor | None] = [None] * q_total
            for u_start in range(0, q_unique, self.field_chunk):
                u_stop = min(u_start + self.field_chunk, q_unique)
                xy_chunk = unique_xy[:, u_start:u_stop]
                spatial_t, summary_t = self.decode_field_latents(
                    memory, xy_chunk, _cached_block_kv=cached_block_kv
                )
                d_sigma2 = self.predict_uncertainty_structure_function(summary_t, xy_chunk)
                if return_parity_aux:
                    phase_bqt, z_c, f_c = self.predict_coherent_phase(spatial_t.transpose(1, 2), return_modes=True)
                    _capture_parity_aux(xy_chunk, phase_bqt, z_c, f_c)
                else:
                    phase_bqt = self.predict_coherent_phase(spatial_t.transpose(1, 2))
                    assert torch.is_tensor(phase_bqt)

                lam_groups: dict[float, list[tuple[int, int]]] = {}
                for q_idx in range(q_total):
                    u_idx = inv_cpu[q_idx]
                    if u_start <= u_idx < u_stop:
                        lam_val = float(lam_cpu[0, q_idx].item())
                        lam_groups.setdefault(lam_val, []).append((u_idx - u_start, q_idx))

                chunk_len = u_stop - u_start
                for lam_val, pairs in lam_groups.items():
                    uniq_local_u = list(dict.fromkeys(local_u for local_u, _ in pairs))
                    if len(uniq_local_u) == chunk_len and uniq_local_u == list(range(chunk_len)):
                        ph_sub = phase_bqt
                        d_sub = d_sigma2
                        u_map = {u: u for u in range(chunk_len)}
                    else:
                        u_tensor = torch.tensor(uniq_local_u, device=queries.device, dtype=torch.long)
                        ph_sub = phase_bqt[:, u_tensor]
                        d_sub = d_sigma2[:, u_tensor]
                        u_map = {u: pos for pos, u in enumerate(uniq_local_u)}
                    r_coh = coherent_pupil_lag_otf(
                        ph_sub,
                        self.pupil,
                        lam_val,
                        ref_nm=self.cfg.ref_nm,
                        n_fft=self.n_fft_otf,
                        frame_chunk=self.cfg.otf_frame_chunk,
                        validate_pupil=False,
                    )
                    r_unc = uncertainty_pupil_lag_otf(d_sub, lam_val, ref_nm=self.cfg.ref_nm, max_exponent=40.0)
                    psf_sub = self._project_otf_to_psf(r_coh * r_unc, 1.0, pixel_integration=False)
                    for local_u, q_idx in pairs:
                        out_slots[q_idx] = psf_sub[:, u_map[local_u]]

            psf_out = torch.stack([slot for slot in out_slots if slot is not None], dim=1)
            if return_parity_aux:
                return psf_out, _build_parity_dict()
            return psf_out

        # Heterogeneous wavelengths across batch items: reuse deduplicated (phase_bqt, d_sigma2) per batch item.
        out_per_b: list[list[torch.Tensor | None]] = [[None] * q_total for _ in range(b_size)]
        for u_start in range(0, q_unique, self.field_chunk):
            u_stop = min(u_start + self.field_chunk, q_unique)
            xy_chunk = unique_xy[:, u_start:u_stop]
            spatial_t, summary_t = self.decode_field_latents(
                memory, xy_chunk, _cached_block_kv=cached_block_kv
            )
            d_sigma2 = self.predict_uncertainty_structure_function(summary_t, xy_chunk)
            if return_parity_aux:
                phase_bqt, z_c, f_c = self.predict_coherent_phase(spatial_t.transpose(1, 2), return_modes=True)
                _capture_parity_aux(xy_chunk, phase_bqt, z_c, f_c)
            else:
                phase_bqt = self.predict_coherent_phase(spatial_t.transpose(1, 2))
                assert torch.is_tensor(phase_bqt)

            for b_idx in range(b_size):
                lam_groups_b: dict[float, list[tuple[int, int]]] = {}
                for q_idx in range(q_total):
                    u_idx = inv_cpu[q_idx]
                    if u_start <= u_idx < u_stop:
                        lam_val = float(lam_cpu[b_idx, q_idx].item())
                        lam_groups_b.setdefault(lam_val, []).append((u_idx - u_start, q_idx))

                for lam_val, pairs in lam_groups_b.items():
                    uniq_local_u = list(dict.fromkeys(local_u for local_u, _ in pairs))
                    u_tensor = torch.tensor(uniq_local_u, device=queries.device, dtype=torch.long)
                    u_map = {u: pos for pos, u in enumerate(uniq_local_u)}
                    r_coh = coherent_pupil_lag_otf(
                        phase_bqt[b_idx : b_idx + 1, u_tensor],
                        self.pupil,
                        lam_val,
                        ref_nm=self.cfg.ref_nm,
                        n_fft=self.n_fft_otf,
                        frame_chunk=self.cfg.otf_frame_chunk,
                        validate_pupil=False,
                    )
                    d_sub = d_sigma2[b_idx : b_idx + 1, u_tensor]
                    r_unc = uncertainty_pupil_lag_otf(d_sub, lam_val, ref_nm=self.cfg.ref_nm, max_exponent=40.0)
                    psf_sub = self._project_otf_to_psf(r_coh * r_unc, 1.0, pixel_integration=False)[0]
                    for local_u, q_idx in pairs:
                        out_per_b[b_idx][q_idx] = psf_sub[u_map[local_u]]

        psf_out = torch.stack(
            [torch.stack([slot for slot in row if slot is not None], dim=0) for row in out_per_b],
            dim=0,
        )
        if return_parity_aux:
            return psf_out, _build_parity_dict()
        return psf_out


class PSFReconstructionTransformer(nn.Module):
    """Multi-frame closed-loop exposure transformer predicting J-band phase and wide-field PSFs."""

    def __init__(
        self,
        pupil_amplitude: Any,
        cfg: ExposureConfig = ExposureConfig(),
        *,
        phase_pupil_amplitude: Any | None = None,
        telemetry_adapters: Mapping[str, nn.Module] | None = None,
        command_scale: Any = 1.0,
    ) -> None:
        super().__init__()
        query_pupil = calibrated_amplitude(pupil_amplitude)
        pupil = query_pupil if phase_pupil_amplitude is None else calibrated_amplitude(phase_pupil_amplitude)
        if cfg.fft_size < max(pupil.shape):
            raise ValueError("FFT grid must contain the full pupil")
        self.cfg = cfg
        self.register_buffer("pupil", pupil)  # Phase output, supervision, and Fourier propagation.
        self.register_buffer("_separate_query_pupil", query_pupil if phase_pupil_amplitude is not None else None)
        self.encoder = InterleavedExposureEncoder(cfg, telemetry_adapters, command_scale=command_scale)
        self.phase_decoder = OnAxisPhaseDecoder(cfg, pupil, query_pupil_shape=query_pupil.shape)
        if cfg.psf_head == "veran_otf":
            self.psf_decoder: nn.Module = VeranFieldPSFDecoder(
                cfg,
                pupil,
                has_context=bool(telemetry_adapters),
            )
        else:
            self.psf_decoder = FieldPSFDecoder(cfg, has_context=bool(telemetry_adapters))

    @property
    def query_pupil(self) -> torch.Tensor:
        return self.pupil if self._separate_query_pupil is None else self._separate_query_pupil

    def encode(
        self,
        frames: torch.Tensor,
        dm_commands: torch.Tensor | None,
        *,
        telemetry: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> ExposureMemory:
        if dm_commands is None:
            raise ValueError("Supply the applied mirror commands for science inference")
        active = illuminated_subapertures(self.query_pupil, self.cfg.patch_grid)
        return self.encoder(frames, dm_commands, active.expand(*frames.shape[:2], -1), telemetry=telemetry)

    def decode_phase(self, memory: ExposureMemory) -> torch.Tensor:
        grid = memory.subapertures
        b, t = grid.shape[:2]
        coords = self.encoder.spatial.patch_coords[memory.patch_ids[0, 0]]
        frames = grid.flatten(0, 1)  # science exposures share one registered pupil
        phase = self.phase_decoder(frames, coords, self.pupil, query_pupil=self.query_pupil)
        return phase.reshape(b, t, *self.pupil.shape)

    def query_filter_psf(
        self,
        memory: ExposureMemory,
        field_xy: torch.Tensor,
        spectral_filter: SpectralFilter,
    ) -> torch.Tensor:
        """Synthesize polychromatic wide-field PSFs ``[B, Q, stamp, stamp]`` for ``spectral_filter``."""
        return self.psf_decoder.query_filter_psf(
            memory,
            field_xy,
            spectral_filter,
            pupil_diameter_px=max(self.pupil.shape),
        )

    def accumulate_long_exposure_psf_cube(
        self,
        windows: Iterable[ExposureMemory | Mapping[str, Any]],
        field_xy: torch.Tensor,
        spectral_filter: SpectralFilter,
    ) -> torch.Tensor:
        """Stream consecutive short-exposure windows in ``O(1)`` memory into a weighted FoV PSF cube."""
        if not isinstance(spectral_filter, SpectralFilter):
            raise TypeError(f"Expected a SpectralFilter instance, got {type(spectral_filter).__name__}")
        acc = _WeightedPSFCubeAccumulator(field_xy.device)
        for item in windows:
            if isinstance(item, ExposureMemory):
                mem = item
                weight = 1.0
                sf_w = spectral_filter
            elif isinstance(item, Mapping):
                weight = _validate_window_weight(item.get("weight", 1.0))
                sf_w = _filter_with_window_dar(
                    spectral_filter,
                    item.get("zenith_angle_deg"),
                    item.get("parallactic_angle_deg"),
                )
                if weight == 0.0:
                    continue
                if "memory" in item and item["memory"] is not None:
                    mem = item["memory"]
                    if not isinstance(mem, ExposureMemory):
                        raise TypeError(f"Expected ExposureMemory under 'memory', got {type(mem).__name__}")
                else:
                    if "frames" not in item or "commands" not in item:
                        raise ValueError("Window dict must provide either 'memory' or ('frames', 'commands')")
                    telemetry = item.get("telemetry")
                    if telemetry is None and "context" in item and item["context"] is not None:
                        ctx_val = item["context"]
                        if isinstance(ctx_val, Mapping):
                            telemetry = ctx_val
                        else:
                            ctx_times = item.get("context_times")
                            if ctx_times is None:
                                raise ValueError("Provide 'context_times' alongside raw 'context' tensor")
                            adapter_names = list(self.encoder.telemetry_adapters.keys())
                            if len(adapter_names) != 1:
                                raise ValueError(
                                    "Pass 'telemetry' dict mapping source names to (values, times) when using multiple or zero adapters"
                                )
                            telemetry = {adapter_names[0]: (ctx_val, ctx_times)}
                    mem = self.encode(item["frames"], item["commands"], telemetry=telemetry)
            else:
                raise TypeError(f"Expected ExposureMemory or window dict, got {type(item).__name__}")
            if weight == 0.0:
                continue
            psf_w = self.query_filter_psf(mem, field_xy, sf_w)
            acc.add(psf_w, weight)
        return acc.finalize()

    def forward(
        self,
        frames: torch.Tensor,
        dm_commands: torch.Tensor,
        queries: torch.Tensor,
        *,
        telemetry: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_veran_parity_aux: bool = False,
    ) -> dict[str, Any]:
        memory = self.encode(frames, dm_commands, telemetry=telemetry)
        if return_veran_parity_aux and isinstance(self.psf_decoder, VeranFieldPSFDecoder):
            psf, parity_aux = self.psf_decoder(memory, queries, return_parity_aux=True)
            return {
                "psf": psf,
                "phase_j_rad": self.decode_phase(memory),
                "veran_parity_aux": parity_aux,
            }
        out: dict[str, Any] = {
            "psf": self.psf_decoder(memory, queries),
            "phase_j_rad": self.decode_phase(memory),
        }
        if return_veran_parity_aux:
            out["veran_parity_aux"] = None
        return out

    def on_axis_consistency(
        self,
        outputs: Mapping[str, torch.Tensor],
        queries: torch.Tensor,
        *,
        detach_propagated: bool = True,
        atol: float = 1e-6,
        spectral_filter: SpectralFilter | None = None,
    ) -> torch.Tensor:
        """Hellinger shape + crop-flux MSE over on-axis queries (within atol arcsec)."""
        from ultimate_project.training.psfr_losses import psf_hellinger_flux_losses

        if atol < 0 or not queries.isfinite().all():
            raise ValueError("Expected finite queries and nonnegative on-axis tolerance")
        if spectral_filter is None:
            if queries.ndim != 3 or queries.shape[-1] != 3:
                raise ValueError("Expected monochromatic queries [B, Q, 3] when spectral_filter is None")
        else:
            if not isinstance(spectral_filter, SpectralFilter):
                raise TypeError(f"Expected a SpectralFilter instance, got {type(spectral_filter).__name__}")
            if queries.ndim != 3 or queries.shape[-1] not in (2, 3):
                raise ValueError("Expected queries shaped [B, Q, 2] or [B, Q, 3] when spectral_filter is provided")
        batch, field = (queries[..., :2].abs() <= atol).all(dim=-1).nonzero(as_tuple=True)
        if batch.numel() == 0:
            raise ValueError("Include an on-axis query when requesting consistency loss")

        def _propagate_on_axis() -> torch.Tensor:
            if spectral_filter is None:
                return integrated_on_axis_psf(
                    outputs["phase_j_rad"][batch], self.pupil, queries[batch, field, 2], self.cfg
                )
            return integrated_polychromatic_on_axis_psf(
                outputs["phase_j_rad"][batch], self.pupil, spectral_filter, self.cfg
            )

        if detach_propagated:
            with torch.no_grad():
                propagated = _propagate_on_axis()
        else:
            propagated = _propagate_on_axis()
        shape, flux = psf_hellinger_flux_losses(outputs["psf"][batch, field], propagated)
        return shape + flux


__all__ = [
    "AsymmetricPhaseCrossAttention",
    "AsymmetricPhaseCrossBlock",
    "CommandFrameEncoder",
    "ExposureConfig",
    "ExposureMemory",
    "FieldPSFDecoder",
    "FrameGroup",
    "InterleavedExposureEncoder",
    "OnAxisPhaseDecoder",
    "PSFCrossAttention",
    "PSFQueryBlock",
    "PSFReconstructionTransformer",
    "PupilPatchQueries",
    "TelemetryAdapter",
    "VeranFieldPSFDecoder",
    "apply_frame_block",
    "detector_spots",
    "exchange_global",
    "exchange_registers",
    "illuminated_subapertures",
    "omega_register_stages",
    "psf_spatial_softmax",
    "select_rows",
    "telemetry_times",
    "validate_readings",
]
