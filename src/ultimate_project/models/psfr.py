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
from ultimate_project.optics.polychromatic import (
    SpectralFilter,
    _optical_autocast_disabled,
    build_dtft_matrices,
    build_polar_psd_templates,
    integrated_polychromatic_on_axis_psf,
    polar_psd_from_logits,
    psd_to_structure_function,
    separable_matrix_dtft,
    uncertainty_pupil_lag_otf,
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
    psf_head: str = "pixel_softmax"
    coherent_fourier_max_cycles: int = 32
    uncert_polar_rings: int = 6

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
            "uncert_polar_rings",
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
        *,
        return_dispersion: bool = False,
        dispersion_chunk: int = 32,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        b, nq, c = query.shape
        q = self.q_norm(self._reshape_heads(self.q_proj(query)))
        k = self.k_norm(self._reshape_heads(self.k_proj(key_input)))
        v = self._reshape_heads(self.v_proj(value_input))
        if not return_dispersion:
            out = F.scaled_dot_product_attention(q, k, v)
            return self.proj(out.transpose(1, 2).reshape(b, nq, c))

        nk = key_input.shape[1]
        scale = 1.0 / math.sqrt(self.head_dim)
        # Bound peak 5D difference tensor [bc, H, qc, K, d_h] below ~64 MB (16M float32 elements).
        max_elems = 16 * 1024 * 1024
        per_q_elems = max(1, self.num_heads * nk * self.head_dim)
        q_step = max(1, min(nq, max_elems // per_q_elems))
        b_step = max(1, min(int(dispersion_chunk), max_elems // (per_q_elems * q_step)))

        mean_chunks: list[torch.Tensor] = []
        var_chunks: list[torch.Tensor] = []
        with _optical_autocast_disabled(query.device):
            for b_start in range(0, b, b_step):
                b_stop = min(b_start + b_step, b)
                k_c = k[b_start:b_stop].float()
                v_c = v[b_start:b_stop].float()
                k_ct = k_c.transpose(-2, -1)
                if q_step >= nq:
                    q_c = q[b_start:b_stop].float()
                    scores = torch.matmul(q_c, k_ct) * scale
                    attn = torch.softmax(scores, dim=-1)
                    mean_h = torch.matmul(attn, v_c)
                    diff = v_c.unsqueeze(2) - mean_h.unsqueeze(3)
                    var_h = (attn.unsqueeze(-1) * diff.square()).sum(dim=-2).clamp_min(0.0)
                    mean_chunks.append(mean_h)
                    var_chunks.append(var_h)
                else:
                    q_means: list[torch.Tensor] = []
                    q_vars: list[torch.Tensor] = []
                    for q_start in range(0, nq, q_step):
                        q_stop = min(q_start + q_step, nq)
                        q_c = q[b_start:b_stop, :, q_start:q_stop].float()
                        scores = torch.matmul(q_c, k_ct) * scale
                        attn = torch.softmax(scores, dim=-1)
                        mean_h = torch.matmul(attn, v_c)
                        diff = v_c.unsqueeze(2) - mean_h.unsqueeze(3)
                        var_h = (attn.unsqueeze(-1) * diff.square()).sum(dim=-2).clamp_min(0.0)
                        q_means.append(mean_h)
                        q_vars.append(var_h)
                    mean_chunks.append(torch.cat(q_means, dim=2))
                    var_chunks.append(torch.cat(q_vars, dim=2))

            mean_full = torch.cat(mean_chunks, dim=0).transpose(1, 2).reshape(b, nq, c)
            var_full = torch.cat(var_chunks, dim=0).transpose(1, 2).reshape(b, nq, c)

        return self.proj(mean_full.to(query.dtype)), var_full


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
        *,
        return_dispersion: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        v_in = self.norm_kv(memory_tokens)
        k_in = v_in + key_pos.to(v_in.dtype)
        if not return_dispersion:
            q = q + self.ls1(self.cross(self.norm_q(q), k_in, v_in))
            return q + self.ls2(self.mlp(self.norm2(q)))
        attn_out, disp = self.cross(self.norm_q(q), k_in, v_in, return_dispersion=True)
        q = q + self.ls1(attn_out)
        q = q + self.ls2(self.mlp(self.norm2(q)))
        return q, disp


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
        """Evaluate a polychromatic filter query ``(field_xy [B, Q, 2], spectral_filter)`` under pixel_softmax."""
        if not isinstance(spectral_filter, SpectralFilter):
            raise TypeError(f"Expected a SpectralFilter instance, got {type(spectral_filter).__name__}")
        if field_xy.ndim != 3 or field_xy.shape[0] != memory.subapertures.shape[0] or field_xy.shape[-1] != 2:
            raise ValueError("Expected field_xy shaped [B, Q, 2] in arcsec")
        if not field_xy.isfinite().all():
            raise ValueError("Query coordinates must be finite")
        b_size, q_size, _ = field_xy.shape
        if spectral_filter.is_per_query and spectral_filter.weights.shape[:2] != (b_size, q_size):
            raise ValueError(
                f"Per-star filter shape {tuple(spectral_filter.weights.shape[:2])} must match field_xy {(b_size, q_size)}"
            )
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
        out = field_xy.new_zeros((b_size, q_size, stamp, stamp), dtype=torch.float32)
        center = float(stamp // 2)
        base_idx = torch.arange(stamp, device=field_xy.device, dtype=torch.float32) - center

        for m in range(sf.num_wavelengths):
            lam_m = float(wl_cpu[m].item())
            gamma_m = float(gammas[m].item())
            lam_col = field_xy.new_full((b_size, q_size, 1), lam_m)
            psf_m = self.forward(memory, torch.cat((field_xy, lam_col), dim=-1)).float()
            if not math.isclose(gamma_m, 1.0, rel_tol=0.0, abs_tol=1e-12) and stamp > 1:
                p_nat = center + gamma_m * base_idx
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
            if sf.is_per_query:
                out = out + sf.weights[:, :, m, None, None] * psf_m
            else:
                out = out + sf.weights[m] * psf_m
        return out


class VeranFieldPSFDecoder(nn.Module):
    """100% CNN-free short-exposure Bayesian OTF + IEEE FP32 Separable Matrix DTFT PSF decoder."""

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

        dec_dim = cfg.effective_decoder_dim
        self.embed = nn.Sequential(nn.Linear(2, dec_dim), nn.GELU(), nn.Linear(dec_dim, dec_dim))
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

        # Coherent Fourier speckle branch: unique non-DC complex modes in 0 < |kappa| <= K_max.
        k_max = min(cfg.coherent_fourier_max_cycles, max(1, min(h_p, w_p) // 2 - 1))
        self.coherent_max_cycles = int(k_max)
        ky = torch.fft.fftfreq(h_p, dtype=torch.float64) * float(h_p)
        kx = torch.fft.rfftfreq(w_p, dtype=torch.float64) * float(w_p)
        ky_g, kx_g = torch.meshgrid(ky, kx, indexing="ij")
        kr = torch.hypot(ky_g, kx_g)
        mode_mask = (((kx_g > 0.0) | ((kx_g == 0.0) & (ky_g > 0.0))) & (kr <= float(k_max)))
        rows, cols = mode_mask.nonzero(as_tuple=True)
        if rows.numel() == 0:
            raise ValueError(f"Pupil shape {self.pupil_shape} has no non-DC Fourier modes inside K_max={k_max}")
        zero_x_idx = (cols == 0).nonzero(as_tuple=False).flatten()
        conj_rows = (-rows[zero_x_idx]) % h_p

        raw_w = kr[rows, cols].pow(-11.0 / 6.0)
        rms_norm = math.sqrt((4.0 / float(h_p * w_p)) * float(raw_w.square().sum().item()))
        mode_scale = (raw_w / rms_norm).to(torch.float32)

        self.num_fourier_modes = int(rows.numel())
        self.register_buffer("_fourier_rows", rows.to(torch.long), persistent=False)
        self.register_buffer("_fourier_cols", cols.to(torch.long), persistent=False)
        self.register_buffer("_fourier_zero_x_idx", zero_x_idx.to(torch.long), persistent=False)
        self.register_buffer("_fourier_conj_rows", conj_rows.to(torch.long), persistent=False)
        self.register_buffer("_fourier_scale", mode_scale, persistent=False)
        self.fourier_head = nn.Linear(dec_dim, 2 * self.num_fourier_modes)

        # Overlapping Polar-Fourier uncertainty PSD branch.
        polar_templates, polar_baseline = build_polar_psd_templates(
            self.n_fft_otf,
            num_rings=cfg.uncert_polar_rings,
            dtype=torch.float32,
        )
        self.register_buffer("polar_templates", polar_templates, persistent=False)
        self.register_buffer("polar_baseline", polar_baseline, persistent=False)
        self.uncert_norm = nn.RMSNorm(3 * dec_dim)
        self.uncert_head = nn.Linear(3 * dec_dim, 5 * cfg.uncert_polar_rings)

        # Cached native gamma == 1.0 Separable Matrix DTFT tables.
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
        nn.init.ones_(self.spot_pos_embed.pos_gain)
        nn.init.trunc_normal_(self.spot_type, std=0.02)
        if self.command_key_ids is not None:
            nn.init.trunc_normal_(self.command_key_ids, std=0.02)
        if self.context_type is not None:
            nn.init.trunc_normal_(self.context_type, std=0.02)
        # Non-zero init breaks centrosymmetric phi == 0 even-mode saddle point at step 0.
        nn.init.trunc_normal_(self.fourier_head.weight, std=0.02)
        nn.init.zeros_(self.fourier_head.bias)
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
                # Partial command schedule: broadcast available command tokens across all frames.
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

    def decode_field_latents(
        self,
        memory: ExposureMemory,
        field_xy: torch.Tensor,
        *,
        _cached_mem: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run per-frame cross-attention on ``field_xy [B, Q_f, 2]`` -> ``(m_t, v_t) [B, T, Q_f, dec_dim]``."""
        batch, time_steps = memory.subapertures.shape[:2]
        q_f = field_xy.shape[1]
        norm_xy = (field_xy / self.cfg.field_radius_arcsec).to(memory.subapertures.dtype)
        q_base = self.embed(norm_xy)  # [B, Q_f, dec_dim]
        q = q_base.unsqueeze(1).expand(batch, time_steps, q_f, -1).reshape(batch * time_steps, q_f, -1)

        mem_tokens, key_pos = (
            self._build_per_frame_memory_and_key_pos(memory) if _cached_mem is None else _cached_mem
        )
        for block in self.blocks[:-1]:
            q = block(q, mem_tokens, key_pos, return_dispersion=False)
        q_final, disp = self.blocks[-1](q, mem_tokens, key_pos, return_dispersion=True)
        m_t = self.norm(q_final).reshape(batch, time_steps, q_f, -1)
        v_t = disp.reshape(batch, time_steps, q_f, -1)
        return m_t, v_t

    def predict_coherent_phase(self, m_t: torch.Tensor) -> torch.Tensor:
        """Map ``m_t [..., dec_dim]`` -> zero-piston illuminated pupil phase ``[..., H_p, W_p]`` in float32."""
        h_p, w_p = self.pupil_shape
        lead_shape = m_t.shape[:-1]
        with _optical_autocast_disabled(m_t.device):
            m_fp = m_t.to(dtype=self.fourier_head.weight.dtype)
            coeffs = self.fourier_head(m_fp).float()
            n_modes = self.num_fourier_modes
            scale = self._fourier_scale.float()
            re = coeffs[..., :n_modes] * scale
            im = coeffs[..., n_modes:] * scale
            c_vals = torch.complex(re, im)

            spec = torch.zeros((*lead_shape, h_p, w_p // 2 + 1), device=m_t.device, dtype=torch.complex64)
            spec[..., self._fourier_rows, self._fourier_cols] = c_vals
            if self._fourier_zero_x_idx.numel() > 0:
                spec[..., self._fourier_conj_rows, 0] = c_vals[..., self._fourier_zero_x_idx].conj()
            phase = torch.fft.irfft2(spec, s=(h_p, w_p), norm="ortho")

            mask = self._pupil_mask.float()
            piston = (phase * mask).sum(dim=(-2, -1), keepdim=True) / self._pupil_mask_count.float()
            return (phase - piston) * mask

    def predict_uncertainty_structure_function(
        self,
        m_t: torch.Tensor,
        v_t: torch.Tensor,
    ) -> torch.Tensor:
        """Map per-frame ``(m_t, v_t) [B, T, Q_f, dec_dim]`` -> ``D_sigma2 [B, Q_f, 2*H_p - 1, 2*W_p - 1]``."""
        with _optical_autocast_disabled(m_t.device):
            m_f32 = m_t.float()
            v_f32 = v_t.float()
            m_mean = m_f32.mean(dim=1)
            m_var = (m_f32 - m_mean.unsqueeze(1)).square().mean(dim=1)
            m_std = (m_var + 1e-8).sqrt()
            v_mean = v_f32.mean(dim=1)
            stats = torch.cat((m_mean, m_std, v_mean), dim=-1)
            normed = self.uncert_norm(stats.to(dtype=self.uncert_norm.weight.dtype))
            logits = self.uncert_head(normed.to(dtype=self.uncert_head.weight.dtype)).float()
            psd = polar_psd_from_logits(logits, self.polar_templates, self.polar_baseline, softplus_bias=-3.0)
            return psd_to_structure_function(psd, self.pupil_shape, validate=False)

    def _coherent_otfs_for_wavelength_requests(
        self,
        m_t: torch.Tensor,
        requests: list[tuple[float, torch.Tensor | None]],
    ) -> list[torch.Tensor]:
        """Compute ``R_coh`` for each ``(wavelength_nm, u_indices_or_None)`` while bounding peak FFT VRAM."""
        h_p, w_p = self.pupil_shape
        n_pad = self.n_fft_otf
        c_y, c_x = n_pad // 2, n_pad // 2
        row_slice = slice(c_y - (h_p - 1), c_y + h_p)
        col_slice = slice(c_x - (w_p - 1), c_x + w_p)

        b_size, t_frames, q_c, _ = m_t.shape
        m_bqt = m_t.transpose(1, 2)  # [B, Q_c, T, dec_dim]
        ref_nm = float(self.cfg.ref_nm)
        frame_chunk = self.cfg.frame_chunk

        results: list[torch.Tensor] = []
        with _optical_autocast_disabled(m_t.device):
            pupil_fp = self.pupil.float()
            norm_denom = float(t_frames) * self._pupil_energy.float()

            # Group wavelengths in slices of <= 4 so accumulated [B, Q_sub, n_pad, n_pad] stays bounded.
            wl_group_size = 4
            for g_start in range(0, len(requests), wl_group_size):
                group = requests[g_start : g_start + wl_group_size]
                power_sums = [
                    m_t.new_zeros(
                        (b_size, q_c if u_idx is None else int(u_idx.numel()), n_pad, n_pad),
                        dtype=torch.float32,
                    )
                    for _, u_idx in group
                ]
                for t_chunk in m_bqt.split(frame_chunk, dim=2):
                    phase_chunk = self.predict_coherent_phase(t_chunk)  # [B, Q_c, tc, H_p, W_p]
                    for idx_in_g, (lam_nm, u_idx) in enumerate(group):
                        ph_sub = phase_chunk if u_idx is None else phase_chunk[:, u_idx]
                        angle = ph_sub * (ref_nm / lam_nm)
                        field = pupil_fp * torch.complex(angle.cos(), angle.sin())
                        focal = torch.fft.fft2(field, s=(n_pad, n_pad))
                        power = focal.real.square() + focal.imag.square()
                        power_sums[idx_in_g] = power_sums[idx_in_g] + power.sum(dim=-3)
                for power_sum in power_sums:
                    power_mean = power_sum / norm_denom
                    r_full = torch.fft.fftshift(torch.fft.ifft2(power_mean), dim=(-2, -1))
                    results.append(r_full[..., row_slice, col_slice])
        return results

    def _project_otf_to_psf(self, r_total: torch.Tensor, gamma: float) -> torch.Tensor:
        if math.isclose(gamma, 1.0, rel_tol=0.0, abs_tol=1e-12):
            return separable_matrix_dtft(
                r_total,
                self.cfg.stamp,
                self.cfg.fft_size,
                gamma=1.0,
                cos_y=self._dtft_cos_y,
                sin_y=self._dtft_sin_y,
                cos_x=self._dtft_cos_x,
                sin_x=self._dtft_sin_x,
            )
        return separable_matrix_dtft(r_total, self.cfg.stamp, self.cfg.fft_size, gamma=gamma)

    def query_filter_psf(
        self,
        memory: ExposureMemory,
        field_xy: torch.Tensor,
        spectral_filter: SpectralFilter,
        *,
        pupil_diameter_px: int | None = None,
    ) -> torch.Tensor:
        """Synthesize polychromatic ``[B, Q, stamp, stamp]`` PSFs for ``field_xy [B, Q, 2]`` and ``spectral_filter``."""
        if not isinstance(spectral_filter, SpectralFilter):
            raise TypeError(f"Expected a SpectralFilter instance, got {type(spectral_filter).__name__}")
        if field_xy.ndim != 3 or field_xy.shape[0] != memory.subapertures.shape[0] or field_xy.shape[-1] != 2:
            raise ValueError("Expected field_xy shaped [B, Q, 2] in arcsec")
        if not field_xy.isfinite().all():
            raise ValueError("Query coordinates must be finite")
        b_size, q_size, _ = field_xy.shape
        if spectral_filter.is_per_query and spectral_filter.weights.shape[:2] != (b_size, q_size):
            raise ValueError(
                f"Per-star filter shape {tuple(spectral_filter.weights.shape[:2])} must match field_xy {(b_size, q_size)}"
            )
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
        wl_cpu = sf._wavelengths_nm_f64
        m_count = sf.num_wavelengths
        wl_requests = [(float(wl_cpu[m].item()), None) for m in range(m_count)]

        cached_mem = self._build_per_frame_memory_and_key_pos(memory)
        out_chunks: list[torch.Tensor] = []
        for q_start in range(0, q_size, self.field_chunk):
            q_stop = min(q_start + self.field_chunk, q_size)
            m_t, v_t = self.decode_field_latents(memory, field_xy[:, q_start:q_stop], _cached_mem=cached_mem)
            d_sigma2 = self.predict_uncertainty_structure_function(m_t, v_t)
            r_coh_list = self._coherent_otfs_for_wavelength_requests(m_t, wl_requests)

            chunk_psf = field_xy.new_zeros((b_size, q_stop - q_start, self.cfg.stamp, self.cfg.stamp), dtype=torch.float32)
            for m in range(m_count):
                lam_m = float(wl_cpu[m].item())
                gamma_m = float(gammas[m].item())
                r_unc_m = uncertainty_pupil_lag_otf(d_sigma2, lam_m, ref_nm=self.cfg.ref_nm, max_exponent=40.0)
                psf_m = self._project_otf_to_psf(r_coh_list[m] * r_unc_m, gamma_m)
                if sf.is_per_query:
                    chunk_psf = chunk_psf + sf.weights[:, q_start:q_stop, m, None, None] * psf_m
                else:
                    chunk_psf = chunk_psf + sf.weights[m] * psf_m
            out_chunks.append(chunk_psf)
        return torch.cat(out_chunks, dim=1)

    def forward(self, memory: ExposureMemory, queries: torch.Tensor) -> torch.Tensor:
        """Drop-in ``[B, Q, 3]`` ``(x_arcsec, y_arcsec, wavelength_nm)`` decoding with ``(x, y)`` deduplication."""
        if queries.ndim != 3 or queries.shape[0] != memory.subapertures.shape[0] or queries.shape[-1] != 3:
            raise ValueError("Expected science queries [B,Q,3] in arcsec, arcsec, nm")
        b_size, q_total, _ = queries.shape
        if q_total == 0:
            return memory.subapertures.new_empty((b_size, 0, self.cfg.stamp, self.cfg.stamp), dtype=torch.float32)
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

        cached_mem = self._build_per_frame_memory_and_key_pos(memory)

        if lam_shared_across_b:
            out_slots: list[torch.Tensor | None] = [None] * q_total
            for u_start in range(0, q_unique, self.field_chunk):
                u_stop = min(u_start + self.field_chunk, q_unique)
                m_t, v_t = self.decode_field_latents(memory, unique_xy[:, u_start:u_stop], _cached_mem=cached_mem)
                d_sigma2 = self.predict_uncertainty_structure_function(m_t, v_t)

                # Group slots in this field chunk by exact wavelength.
                lam_groups: dict[float, list[tuple[int, int]]] = {}
                for q_idx in range(q_total):
                    u_idx = inv_cpu[q_idx]
                    if u_start <= u_idx < u_stop:
                        lam_val = float(lam_cpu[0, q_idx].item())
                        lam_groups.setdefault(lam_val, []).append((u_idx - u_start, q_idx))

                ordered_lams = list(lam_groups.keys())
                requests: list[tuple[float, torch.Tensor | None]] = []
                unique_u_maps: list[dict[int, int]] = []
                u_tensors: list[torch.Tensor | None] = []
                chunk_len = u_stop - u_start

                for lam_val in ordered_lams:
                    pairs = lam_groups[lam_val]
                    uniq_local_u = list(dict.fromkeys(local_u for local_u, _ in pairs))
                    if len(uniq_local_u) == chunk_len and uniq_local_u == list(range(chunk_len)):
                        u_tensor = None
                        u_map = {u: u for u in range(chunk_len)}
                    else:
                        u_tensor = torch.tensor(uniq_local_u, device=queries.device, dtype=torch.long)
                        u_map = {u: pos for pos, u in enumerate(uniq_local_u)}
                    requests.append((lam_val, u_tensor))
                    unique_u_maps.append(u_map)
                    u_tensors.append(u_tensor)

                r_coh_list = self._coherent_otfs_for_wavelength_requests(m_t, requests)
                for idx_l, lam_val in enumerate(ordered_lams):
                    u_tensor = u_tensors[idx_l]
                    d_sub = d_sigma2 if u_tensor is None else d_sigma2[:, u_tensor]
                    r_unc = uncertainty_pupil_lag_otf(d_sub, lam_val, ref_nm=self.cfg.ref_nm, max_exponent=40.0)
                    psf_sub = self._project_otf_to_psf(r_coh_list[idx_l] * r_unc, 1.0)  # [B, U_sub, S, S]
                    u_map = unique_u_maps[idx_l]
                    for local_u, q_idx in lam_groups[lam_val]:
                        out_slots[q_idx] = psf_sub[:, u_map[local_u]]

            return torch.stack([slot for slot in out_slots if slot is not None], dim=1)

        # Heterogeneous wavelengths across batch items: reuse deduplicated (m_t, d_sigma2) per batch item.
        out_per_b: list[list[torch.Tensor | None]] = [[None] * q_total for _ in range(b_size)]
        for u_start in range(0, q_unique, self.field_chunk):
            u_stop = min(u_start + self.field_chunk, q_unique)
            m_t, v_t = self.decode_field_latents(memory, unique_xy[:, u_start:u_stop], _cached_mem=cached_mem)
            d_sigma2 = self.predict_uncertainty_structure_function(m_t, v_t)

            for b_idx in range(b_size):
                lam_groups_b: dict[float, list[tuple[int, int]]] = {}
                for q_idx in range(q_total):
                    u_idx = inv_cpu[q_idx]
                    if u_start <= u_idx < u_stop:
                        lam_val = float(lam_cpu[b_idx, q_idx].item())
                        lam_groups_b.setdefault(lam_val, []).append((u_idx - u_start, q_idx))

                ordered_lams = list(lam_groups_b.keys())
                requests_b: list[tuple[float, torch.Tensor | None]] = []
                unique_u_maps_b: list[dict[int, int]] = []
                u_tensors_b: list[torch.Tensor] = []
                for lam_val in ordered_lams:
                    pairs = lam_groups_b[lam_val]
                    uniq_local_u = list(dict.fromkeys(local_u for local_u, _ in pairs))
                    u_tensor = torch.tensor(uniq_local_u, device=queries.device, dtype=torch.long)
                    requests_b.append((lam_val, u_tensor))
                    unique_u_maps_b.append({u: pos for pos, u in enumerate(uniq_local_u)})
                    u_tensors_b.append(u_tensor)

                r_coh_b = self._coherent_otfs_for_wavelength_requests(m_t[b_idx : b_idx + 1], requests_b)
                for idx_l, lam_val in enumerate(ordered_lams):
                    u_tensor = u_tensors_b[idx_l]
                    d_sub = d_sigma2[b_idx : b_idx + 1, u_tensor]
                    r_unc = uncertainty_pupil_lag_otf(d_sub, lam_val, ref_nm=self.cfg.ref_nm, max_exponent=40.0)
                    psf_sub = self._project_otf_to_psf(r_coh_b[idx_l] * r_unc, 1.0)[0]  # [U_sub, S, S]
                    u_map = unique_u_maps_b[idx_l]
                    for local_u, q_idx in lam_groups_b[lam_val]:
                        out_per_b[b_idx][q_idx] = psf_sub[u_map[local_u]]

        return torch.stack(
            [torch.stack([slot for slot in row if slot is not None], dim=0) for row in out_per_b],
            dim=0,
        )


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
        if spectral_filter is None:
            propagated = integrated_on_axis_psf(
                outputs["phase_j_rad"][batch], self.pupil, queries[batch, field, 2], self.cfg
            )
        else:
            if spectral_filter.is_per_query:
                propagated_all = integrated_polychromatic_on_axis_psf(
                    outputs["phase_j_rad"], self.pupil, spectral_filter, self.cfg
                )
                propagated = propagated_all[batch, field]
            else:
                propagated = integrated_polychromatic_on_axis_psf(
                    outputs["phase_j_rad"][batch], self.pupil, spectral_filter, self.cfg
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
