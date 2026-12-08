"""Closed-loop multi-frame PSF reconstruction transformer and exposure telemetry modules."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterator, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultimate_project.models.densevit import (
    FourierPosEmbed,
    LayerScale,
    MLP,
    RotaryEmbedding,
    ViT5Attention,
    ViT5Block,
    ViT5encoder,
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
    psf_depth: int = 1
    decoder_dim: int | None = None
    psf_use_commands: bool = True
    num_registers: int = 4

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

    def forward(
        self,
        query: torch.Tensor,
        key_input: torch.Tensor,
        value_input: torch.Tensor,
    ) -> torch.Tensor:
        b, nq, c = query.shape
        q = self.q_norm(self._reshape_heads(self.q_proj(query)))
        k = self.k_norm(self._reshape_heads(self.k_proj(key_input)))
        v = self._reshape_heads(self.v_proj(value_input))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, nq, c))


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

    def forward(
        self,
        q: torch.Tensor,
        memory_tokens: torch.Tensor,
        key_pos: torch.Tensor,
    ) -> torch.Tensor:
        v_in = self.norm_kv(memory_tokens)
        k_in = v_in + key_pos.to(v_in.dtype)
        q = q + self.ls1(self.cross(self.norm_q(q), k_in, v_in))
        return q + self.ls2(self.mlp(self.norm2(q)))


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

    def forward(
        self,
        frames: torch.Tensor,
        dm_commands: torch.Tensor,
        queries: torch.Tensor,
        *,
        telemetry: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> dict[str, torch.Tensor]:
        memory = self.encode(frames, dm_commands, telemetry=telemetry)
        return {
            "psf": self.psf_decoder(memory, queries),
            "phase_j_rad": self.decode_phase(memory),
        }

    def on_axis_consistency(
        self,
        outputs: Mapping[str, torch.Tensor],
        queries: torch.Tensor,
        *,
        detach_propagated: bool = True,
        atol: float = 1e-6,
    ) -> torch.Tensor:
        """Hellinger shape + crop-flux MSE over on-axis queries (within atol arcsec)."""
        from ultimate_project.training.psfr_losses import psf_hellinger_flux_losses

        if atol < 0 or not queries.isfinite().all():
            raise ValueError("Expected finite queries and nonnegative on-axis tolerance")
        batch, field = (queries[..., :2].abs() <= atol).all(dim=-1).nonzero(as_tuple=True)
        if batch.numel() == 0:
            raise ValueError("Include an on-axis query when requesting consistency loss")
        propagated = integrated_on_axis_psf(
            outputs["phase_j_rad"][batch], self.pupil, queries[batch, field, 2], self.cfg
        )
        if detach_propagated:
            propagated = propagated.detach()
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
