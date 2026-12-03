import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from dataclasses import dataclass
    from importlib.util import module_from_spec, spec_from_file_location

    return (
        F,
        dataclass,
        mo,
        module_from_spec,
        nn,
        spec_from_file_location,
        torch,
    )


@app.cell(hide_code=True)
def architecture(mo):
    mo.md(r"""
    # PSF-reconstruction transformer

    One exposure contains 100 complete 224 × 224 SHWFS frames and 100 aligned, applied 702-mode DM commands. The encoder keeps one vector per illuminated subaperture and frame. Each science query reads these vectors and the 12 command tokens retained from every frame to predict an integrated 128 × 128 PSF. A second head reconstructs the instantaneous on-axis residual at each frame on the same grid as the science phase labels.

    The query interface follows [D4RT](https://arxiv.org/abs/2512.08924). Here the coordinates are field $x,y$ in arcseconds and wavelength in nm. J and K use 1250 and 2200 nm.
    """)
    return


@app.cell
def dependencies(mo, module_from_spec, spec_from_file_location):
    # Load the standalone implementation from the restructured src/ layout.
    _spec = spec_from_file_location("densevit", mo.notebook_dir() / "src/ultimate_project/models/densevit.py")
    _densevit = module_from_spec(_spec)
    _spec.loader.exec_module(_densevit)
    ViT5encoder = _densevit.ViT5encoder
    ViT5Block = _densevit.ViT5Block
    FourierPosEmbed = _densevit.FourierPosEmbed
    LayerScale = _densevit.LayerScale
    MLP = _densevit.MLP
    RotaryEmbedding = _densevit.RotaryEmbedding
    rotate_half = _densevit.rotate_half
    return (
        FourierPosEmbed,
        LayerScale,
        MLP,
        RotaryEmbedding,
        ViT5Block,
        ViT5encoder,
        rotate_half,
    )


@app.cell
def geometry(dataclass):
    @dataclass(frozen=True)
    class ExposureConfig:
        frame_size: int = 224
        patch_grid: int = 32       # subapertures across the detector (7 pixels per side each)
        modes: int = 702
        command_tokens: int = 12    # learned projections of the applied modes per frame
        dim: int = 144              # transformer hidden dimension
        heads: int = 6
        encoder_pairs: int = 12    # one frame block and one cross-frame block per pair
        phase_depth: int = 3
        frame_chunk: int = 4
        stamp: int = 128
        fft_size: int = 512
        ref_nm: float = 1250.0
        field_radius_arcsec: float = 10.5

        encoder_attention: str = "interleaved"
        psf_depth: int = 1

        def __post_init__(self):
            for name in ("encoder_pairs", "phase_depth", "psf_depth"):
                depth = getattr(self, name)
                if type(depth) is not int or depth < 1:
                    raise ValueError(f"{name} must be a positive integer")
            if self.encoder_attention not in ("interleaved", "omega"):
                raise ValueError("encoder_attention must be 'interleaved' or 'omega'")
            if any(value <= 0 for name, value in vars(self).items() if name != "encoder_attention"):
                raise ValueError("Model dimensions and physical scales must be positive")
            if self.frame_size % self.patch_grid:
                raise ValueError("Subaperture patches must tile the detector")
            if self.dim % (4 * self.heads):
                raise ValueError("dim must be divisible by 4 * heads for Dense ViT 2D RoPE")
            if self.fft_size < self.stamp or (self.fft_size - self.stamp) % 2:
                raise ValueError("The PSF stamp must crop symmetrically from the FFT grid")

    return (ExposureConfig,)


@app.cell(hide_code=True)
def telemetry_notes(mo):
    mo.md(r"""
    ## How the encoder combines one exposure

    Each 0.2 s exposure contains 100 Shack–Hartmann wavefront sensor images taken 2 ms apart. Each image has 224 × 224 pixels and records the detector signal in electrons. The encoder pairs each image with the deformable mirror command that was in effect when the sensor recorded it.

    ### Matching the mirror command to the image

    Row `i` of `dm_commands.npy` contains the 702 modal coefficients applied during frame `i` of `shwfs_frames.npy`. These rows are already aligned. The controller computes a new command during frame `i`, saves it in `controller_commands.npy`, and applies it one step later.

    The encoder uses the order of the rows to relate one frame to another. At the simulation’s fixed cadence of 2 ms, a frame two rows earlier is 4 ms earlier anywhere in the exposure. Temporal attention uses this signed separation between frame indices. Neither the time since the first frame nor the age of the applied command is a model input. The saved timestamps remain useful for checking cadence and command alignment before passing an exposure to the model.

    ### How the encoder keeps the detector grid

    Each 224 × 224 image is divided into 32 × 32 patches of 7 × 7 detector pixels, one per subaperture. A learned linear projection maps the 702 applied mirror coefficients for that frame to 12 command vectors of `dim` components each. Each vector has its own learned identity and can depend on all 702 modes. A modal coefficient describes a mirror shape across the pupil, so the command tokens have no detector coordinates.

    The registered pupil divides into 32 × 32 tiles of 8 × 8 amplitude samples. A detector spot enters the encoder if any sample in its matching pupil tile has positive amplitude. Partially illuminated spots retain all 49 detector pixels. The encoder gathers the selected spots from the raw image, compresses the electron counts with `asinh` in `CommandFrameEncoder.embed_visible`, and then applies the learned 7 × 7 linear projection. It preserves the original detector coordinates even when adjacent entries in the token sequence are far apart on the detector.

    The encoder alternates frame-local attention with cross-frame attention. In supervised operation, a frame contributes one token per illuminated spot, 12 applied-command tokens and four registers. After 24 blocks, both decoders receive the illuminated subaperture vectors in detector order. The baseline has 12 pairs, a hidden dimension of 144, and six attention heads.

    ### What each decoder receives

    For each frame `t` across all `T` frames in an exposure, the **on-axis phase decoder** (`OnAxisPhaseDecoder`) forms 1,024 pupil-patch queries—one per 8 × 8 tile of the 256 × 256 pupil calibration—by projecting those 64 amplitude samples into a vector of length `dim` and adding the Fourier encoding of the subaperture center. At each frame `t`, every pupil query cross-attends strictly to frame `t`’s `A` illuminated subaperture vectors and predicts an 8 × 8 phase tile on the same pupil grid.

    The **point spread function decoder** reads the illuminated subaperture vectors from all frames and the 1,200 command vectors retained from the exposure encoder. Each field and wavelength query can therefore weight the mirror state directly as well as the detector measurements.

    If an additional instrument is registered, its timestamps position each native reading inside the encoder’s global cross-frame attention blocks. After encoding, `FieldPSFDecoder` receives one time-invariant key and value per native reading via `memory.context` (without frame indices or timestamps) to preserve exact frame-order permutation symmetry.

    The optional on-axis propagation calculation performs the physical exposure average. It propagates each frame’s predicted phase to a focal-plane intensity image, then averages the intensity at each focal-plane pixel across the 100 equally spaced frames.
    """)
    return


@app.cell
def frame_encoder(F, ViT5encoder, nn, torch):
    class CommandFrameEncoder(ViT5encoder):
        """Jointly embed one detector image and the mirror command applied to it."""
        def __init__(self, cfg):
            super().__init__(
                img_size=cfg.frame_size, nSubaps=cfg.patch_grid, in_chans=1,
                embed_dim=cfg.dim, depth=0, num_heads=cfg.heads, num_registers=4,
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
            # Dense ViT accepts rotary angles through its coordinate interface.
            # Zeros give command queries and keys the identity rotation on both axes.
            command_origins = self.patch_coords.new_zeros(cfg.command_tokens, 2)
            self.register_buffer("command_origins", command_origins, persistent=False)

        def embed_visible(self, pixels, ids, commands):
            projection = self.patch_embed.proj
            samples = torch.asinh(pixels.to(projection.weight.dtype))
            patches = F.linear(samples, projection.weight.flatten(1), projection.bias)
            patches = patches + self.pos_embed.get_pos()[0][ids]
            coords = self.patch_coords[ids]
            parts = [patches]
            if commands is not None:
                applied = self.command_proj(commands.to(self.command_proj.weight.dtype))
                parts.append(applied.unflatten(-1, (self.command_count, self.embed_dim)) + self.command_ids)
                origins = self.command_origins.expand(*ids.shape[:2], -1, -1)
                coords = torch.cat((coords, origins), dim=2)
            parts.append(self.register_tokens.expand(*ids.shape[:2], -1, -1))
            return torch.cat(parts, dim=2), coords.flatten(0, 1)

    return (CommandFrameEncoder,)


@app.cell
def telemetry_adapters(ViT5encoder, nn, torch):
    class TelemetryAdapter(nn.Module):
        """Encode one vector per timestamp. Override forward for a source-specific embedding."""
        def __init__(self, features, dim, *, target_scale=1.0):
            super().__init__()
            self.features = features
            self.projection = nn.Linear(features, dim)
            self.apply(ViT5encoder._init_weights)
            scale = torch.as_tensor(target_scale, dtype=torch.float32).expand(features).clone()
            if not scale.isfinite().all() or (scale <= 0).any():
                raise ValueError("Telemetry target scales must be finite and positive")
            self.register_buffer("target_scale", scale)

        def forward(self, values):
            return self.projection((values.float() / self.target_scale).to(self.projection.weight.dtype))


    def telemetry_times(indices):
        """Pack 1D frame coordinates as (t, 0) for all tokens in cross-frame encoder blocks (exchange_registers and exchange_global)."""
        return torch.stack((indices, torch.zeros_like(indices)), dim=-1)


    def select_rows(tensor, indices):
        batch = torch.arange(tensor.shape[0], device=tensor.device)[:, None]
        return tensor[batch, indices]


    def validate_readings(values, times, frames, features):
        if (values.ndim != 3 or values.shape[-1] != features or values.shape[:2] != times.shape
                or times.shape[0] != frames.shape[0] or times.shape[1] < 1
                or times.device != frames.device or values.device != frames.device):
            raise ValueError("Expected measurements [B,N,features] and frame coordinates [B,N] on the frame device")
        if not times.isfinite().all() or not values.isfinite().all():
            raise ValueError("Telemetry readings and frame coordinates must be finite")

    return TelemetryAdapter, select_rows, telemetry_times, validate_readings


@app.cell
def exposure_memory(dataclass, torch):
    @dataclass
    class ExposureMemory:
        subapertures: torch.Tensor  # [batch, time, visible subapertures, dim]
        commands: torch.Tensor      # [B, observed command frames, command tokens, dim]
        patch_ids: torch.Tensor     # [batch, time, visible subapertures], original row-major IDs
        context: torch.Tensor = None  # one vector per visible reading of an optional source


    def illuminated_subapertures(pupil, grid):
        height, width = pupil.shape
        if height % grid or width % grid:
            raise ValueError("The registered pupil must tile the detector subaperture grid")
        tiles = pupil.reshape(grid, height // grid, grid, width // grid)
        return (tiles > 0).any(dim=(1, 3)).flatten().nonzero().flatten()


    def detector_spots(frames, grid, frame_ids, patch_ids):
        """Gather only requested pixels from a strided detector view, in row-major order."""
        if frames.ndim != 4 or frames.shape[-1] != frames.shape[-2] or frames.shape[-1] % grid:
            raise ValueError("Expected square detector frames divisible by the subaperture grid")
        side = frames.shape[-1] // grid
        tiles = frames.unfold(2, side, side).unfold(3, side, side)
        batch = torch.arange(frames.shape[0], device=frames.device)
        batch = batch.reshape((-1,) + (1,) * (patch_ids.ndim - 1))
        return tiles[batch, frame_ids, patch_ids // grid, patch_ids % grid].flatten(-2)

    return ExposureMemory, detector_spots, illuminated_subapertures


@app.cell
def omega_attention(telemetry_times, torch):
    def omega_register_stages(cross_frame_stages):
        """Zero-based register-only stages, spread across the stack with a full-global finish."""
        if cross_frame_stages < 2:
            return ()
        count = max(1, (cross_frame_stages + 2) // 4)
        # Use the midpoint of each interval in the eligible part of the stack.
        eligible = cross_frame_stages - 1
        return tuple((2 * i + 1) * eligible // (2 * count) for i in range(count))


    def exchange_registers(block, groups, registers):
        parts = [g.tokens[:, :, -registers:].flatten(1, 2) for g in groups]
        times = torch.cat([g.frames.repeat_interleave(registers, 1) for g in groups], 1)
        result = block(torch.cat(parts, 1), coords=telemetry_times(times), num_registers=0)
        for group, updated in zip(groups, result.split([p.shape[1] for p in parts], 1)):
            regs = updated.unflatten(1, (group.frames.shape[1], registers))
            group.tokens = torch.cat((group.tokens[:, :, :-registers], regs), dim=2)

    return exchange_registers, omega_register_stages


@app.cell
def frame_groups(dataclass, telemetry_times, torch):
    @dataclass
    class FrameGroup:
        frames: torch.Tensor       # original indices [B,S], in increasing order per exposure
        tokens: torch.Tensor       # [B,S,spots + optional commands + registers,D]
        coords: torch.Tensor       # local rotary coordinates [B*S,spots + optional commands,2]


    def apply_frame_block(block, group, registers, chunk):
        batch, frames = group.tokens.shape[:2]
        parts = [block(part, coords=coords, num_registers=registers)
                 for part, coords in zip(group.tokens.flatten(0, 1).split(chunk), group.coords.split(chunk))]
        group.tokens = torch.cat(parts).unflatten(0, (batch, frames))


    def exchange_global(block, groups, context, times):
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

    return FrameGroup, apply_frame_block, exchange_global


@app.cell
def interleaved_encoder(
    CommandFrameEncoder,
    ExposureMemory,
    FrameGroup,
    ViT5Block,
    ViT5encoder,
    apply_frame_block,
    detector_spots,
    exchange_global,
    exchange_registers,
    nn,
    omega_register_stages,
    select_rows,
    torch,
    validate_readings,
):
    class InterleavedExposureEncoder(nn.Module):
        """Alternate frame-local and cross-frame ('interleaved' or 'omega') self-attention with per-frame registers retained across pairs and discarded at exit."""
        def __init__(self, cfg, telemetry_adapters=None):
            super().__init__()
            self.cfg = cfg
            self.spatial = CommandFrameEncoder(cfg)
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
            self.register_stages = omega_register_stages(cfg.encoder_pairs) if cfg.encoder_attention == "omega" else ()

        def attention_schedule(self):
            """Yield complete pairs in execution order for either encoder variant."""
            for stage, (frame, exchange) in enumerate(zip(self.frame_blocks, self.exchange_blocks, strict=True)):
                yield "frame", frame
                yield ("register" if stage in self.register_stages else "global"), exchange

        def forward(self, frames, commands, patch_ids, *, command_rows=None, telemetry=None):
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
            groups = []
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

    return (InterleavedExposureEncoder,)


@app.cell(hide_code=True)
def interleaved_notes(mo):
    mo.md(r"""
    ## Main encoder ablation with alternating frame and global self-attention

    Select `ExposureConfig(encoder_attention="interleaved")` to use this version of the PSF-reconstruction transformer. The encoder starts with a frame-local block. Its next block lets every token attend directly to every patch, applied-command token and register in every frame of the same exposure. The single setting `encoder_pairs` counts complete pairs. Its default of 12 gives 12 frame-local blocks and 12 global blocks. For example, setting it to 3 gives six blocks and the last one is global.

    For a 100-frame exposure, the global sequence has 100 × (illuminated subapertures + 12 + 4) tokens during supervised training with detector and mirror data. Each registered auxiliary instrument reading enters full global self-attention as a complete token (query, key, and value) at its frame timestamp. Frame-local blocks use the detector coordinates. Global blocks use rotary position encoding of the frame index to preserve relative frame order. Registers participate throughout the encoder and are discarded before decoding. Both decoders receive the compact illuminated subaperture sequence. `FieldPSFDecoder` also receives the normalized command tokens (`memory.commands`) and any normalized auxiliary readings (`memory.context`), which now carry information across frames.

    The alternating schedule follows [VGGT’s aggregator](https://github.com/facebookresearch/vggt/blob/main/vggt/models/aggregator.py). The field-query interface follows [D4RT](https://arxiv.org/abs/2512.08924). The number of query–key pairs per head grows quadratically with the number of tokens. Use the cluster capacity probe to measure the cost before training.
    """)
    return


@app.cell(hide_code=True)
def omega_notes(mo):
    mo.md(r"""
    ## VGGT-Ω register attention

    Select `ExposureConfig(encoder_attention="omega")` to use register-only attention in selected stages. Frame-local blocks still mix all patches, applied-command tokens and registers within each frame. Most cross-frame blocks still attend over the full exposure, where any registered auxiliary instrument readings participate as complete tokens (queries, keys, and values). In selected cross-frame blocks, only the four registers from each frame enter the attention and feed-forward layers; spot, command, and auxiliary context vectors bypass that block. The following frame-local block lets the spot and command vectors read the updated registers, while auxiliary readings resume mixing in the remaining full global stages before exiting normalized in `memory.context` for `FieldPSFDecoder`.

    The [VGGT-Ω paper, §3.1.2](https://arxiv.org/html/2605.15195) replaces about one quarter of global blocks with register attention. Its [released aggregator](https://github.com/facebookresearch/vggt-omega/blob/main/vggt_omega/models/aggregator.py) specifies the register stages explicitly and includes a camera token. For this telemetry experiment we use the existing four registers, keep frame-order rotary encoding, and retain the same learned parameters as the interleaved encoder.

    The 24-block baseline gives 12 pairs of one frame-local block and one cross-frame block. Cross-frame stages 2, 6 and 10 (counting from 1) use register-only attention. The other nine use full global attention. Across 100 frames, a register stage reads 400 tokens and a full global stage reads every retained token across all frames. Peak memory still depends on the full global blocks. At other depths we round the replacement count to the nearest quarter of the cross-frame stages, use at least one when there are two or more stages, and keep the final cross-frame stage global. A stack with a single cross-frame stage uses full global attention.
    """)
    return


@app.cell(hide_code=True)
def phase_notes(mo):
    mo.md(r"""
    ## On-axis phase in J-band radians

    The 256 × 256 pupil amplitude map and the 224 × 224 Shack–Hartmann detector frame both correspond to a **32 × 32 grid of subapertures**. At a given row and column on that grid, the phase decoder reads an **8 × 8 patch of pupil samples** and the frame encoder reads a **7 × 7 patch of detector pixels** when the pupil tile receives light. The pupil patches tile the native calibration directly.

    A shared linear projection takes the 64 pupil samples in their spatial order and produces a vector of length `dim`. The weights can distinguish two patches with the same mean and different obscuration patterns. The decoder adds the Dense ViT Fourier positional encoding of the patch center. With the default geometry this gives one query at each of the 1,024 subaperture centers, including subapertures that are partly or fully obscured.

    For each frame, every pupil query attends to all illuminated subaperture vectors for that frame. Each query predicts an 8 × 8 tile of J-band phase values. Assembling the tiles gives one 256 × 256 phase map per frame. The same pupil calibration defines the illuminated pixels and provides the amplitude for Fourier propagation.

    Supervise the illuminated pixels against piston-free residual phase at 1,250 nm using `supervised_losses`. The decoder passes its predicted phase through on illuminated pixels, including any constant offset it predicts, and sets pixels outside the pupil to zero. In float32, `supervised_losses` automatically removes the per-frame mean piston from `target_phase` over `pupil > 0` while keeping any predicted piston in `outputs["phase_j_rad"]`, so predicted piston offsets are still penalized even when dataset exports retain target piston. A constant phase offset changes the phase loss but leaves propagated intensity unchanged, so zero-mean phase targets establish the piston reference.
    """)
    return


@app.cell
def pupil_queries(FourierPosEmbed, nn):
    class PupilPatchQueries(nn.Module):
        """Project each native pupil patch and add its subaperture-center Fourier encoding."""
        def __init__(self, cfg, pupil_shape=(256, 256)):
            super().__init__()
            self.grid = cfg.patch_grid
            self.pupil_shape = tuple(pupil_shape)
            if len(self.pupil_shape) != 2 or any(size <= 0 or size % self.grid for size in self.pupil_shape):
                raise ValueError("Each pupil dimension must divide evenly into the subaperture grid")
            self.patch_h, self.patch_w = (size // self.grid for size in self.pupil_shape)
            self.projection = nn.Linear(self.patch_h * self.patch_w, cfg.dim)
            self.position = FourierPosEmbed((self.grid, self.grid), cfg.dim)
            nn.init.ones_(self.position.pos_gain)

        def forward(self, pupil):
            if pupil.shape != self.pupil_shape:
                raise ValueError(f"Expected the calibrated pupil shape {self.pupil_shape}, got {tuple(pupil.shape)}")
            patches = pupil.unfold(0, self.patch_h, self.patch_h).unfold(1, self.patch_w, self.patch_w)
            # Row-major order for both subapertures and samples within each subaperture.
            samples = patches.reshape(1, self.grid**2, self.patch_h * self.patch_w)
            return self.position(self.projection(samples))  # [1, grid_y * grid_x, dim]

    return (PupilPatchQueries,)


@app.cell
def phase_decoder(F, PupilPatchQueries, ViT5Block, ViT5encoder, nn, torch):
    class OnAxisPhaseDecoder(nn.Module):
        def __init__(self, cfg, pupil, *, query_pupil_shape=None):
            super().__init__()
            shape = pupil.shape if query_pupil_shape is None else query_pupil_shape
            self.query_embed = PupilPatchQueries(cfg, shape)
            self.blocks = nn.ModuleList([
                ViT5Block(cfg.dim, cfg.heads, decoder=True) for _ in range(cfg.phase_depth)
            ])
            self.norm = nn.RMSNorm(cfg.dim)
            grid = cfg.patch_grid
            self.tile_h, self.tile_w = ((side + grid - 1) // grid for side in pupil.shape)
            self.phase_head = nn.Linear(cfg.dim, self.tile_h * self.tile_w)
            self.frame_chunk = cfg.frame_chunk
            self.apply(ViT5encoder._init_weights)
            nn.init.ones_(self.query_embed.position.pos_gain)

        def forward(self, memory, patch_coords, pupil, *, query_pupil=None):
            """Decode [frames, subapertures, dim] into native pupil phase in J-band radians."""
            base_queries = self.query_embed(pupil if query_pupil is None else query_pupil)
            query_coords = self.query_embed.position.get_coords()
            grid = self.query_embed.grid
            maps = []
            for frames in memory.split(self.frame_chunk):
                q = base_queries.expand(frames.shape[0], -1, -1)
                for block in self.blocks:
                    q = block(q, coords=query_coords, num_registers=0, memory=frames,
                              memory_coords=patch_coords, memory_num_registers=0)
                tiles = self.phase_head(self.norm(q)).reshape(q.shape[0], grid, grid, self.tile_h, self.tile_w)
                maps.append(tiles.permute(0, 1, 3, 2, 4).reshape(q.shape[0], grid * self.tile_h, grid * self.tile_w))
            phase = torch.cat(maps)
            if phase.shape[-2:] != pupil.shape:
                # A native size that is not divisible by grid needs a final sampling step.
                phase = F.interpolate(phase[:, None], size=pupil.shape, mode="bilinear", align_corners=False)[:, 0]
            return phase.masked_fill(pupil == 0, 0)

    return (OnAxisPhaseDecoder,)


@app.cell(hide_code=True)
def psf_notes(mo):
    mo.md(r"""
    ## Field and wavelength queries

    Each $(x,y,\lambda)$ token cross-attends to the visible telemetry in the exposure using Pre-RMSNorm, per-head QK-RMSNorm, LayerScale (`1e-4`), a 4x GELU MLP, and a final RMSNorm before the pixel and flux projections. Each frame contributes one vector per illuminated subaperture and 12 command vectors. With A illuminated subapertures, 100 frames give 100 × (A + 12) keys and values for each query with the two baseline instruments. Each optional telemetry reading adds one more. Queries can be reordered, selected or decoded in chunks.

    Because science queries live in focal-angle × wavelength space while encoder keys live in pupil × time space, cross-attention keys `K` receive 2D pupil Fourier coordinates on subaperture tokens plus learned modality/slot embeddings (`spot`, `dm_0..11`, and auxiliary `context`), while values `V` remain pure normalized encoder memory. Omitting frame indices from the PSF decoder preserves exact frame-order permutation symmetry of time-integrated PSFs across any exposure length.

    The baseline uses one PSF cross-attention block (`psf_depth=1`) and three phase-decoder blocks (`phase_depth=3`). Set `ExposureConfig(psf_depth=2)` to give each field and wavelength query a second read of the same encoded telemetry. The second block has its own weights and receives the query updated by the first block. The encoder runs once per exposure. The final query supplies both the pixel distribution and the crop flux.

    For each query, the decoder distributes the light in the crop across its 128 × 128 pixels. A softmax over all 16,384 pixel scores gives fractions that sum to one. A separate sigmoid predicts the fraction of the full image’s light that falls inside the crop. Multiplying the two gives each pixel’s share of the full image’s light.

    When one pixel receives nearly all the predicted light, ordinary softmax can round its fraction to one and give a zero derivative for that pixel’s own score. We use the brightest predicted pixel as a reference, sum the relative weights of the other pixels, and evaluate the logarithm of one plus that sum with `torch.log1p`. This gives the same spatial distribution in exact arithmetic and preserves the small derivative that can otherwise disappear in float32. See [A Fix for Softmax and Cross-Entropy, Section 2](https://arxiv.org/html/2610.31642v3#S2).

    Output units are mean flux per exposure step, with each full focal image normalized to one. If a writer stores a sum of normalized intensities over `n_frames`, convert it with `normalize_psf_stamps(summed_stamps, n_frames)` before computing losses. `supervised_losses` (via `psf_hellinger_flux_losses`) compares predicted and target stamps in float32 using squared Hellinger shape distance plus crop-flux MSE, and raises `ValueError` if any target stamp is negative or has total flux exceeding `1 + 1e-4` (catching un-divided multi-frame cubes).
    """)
    return


@app.cell
def psf_normalization(torch):
    def psf_spatial_softmax(pixel_logits):
        """Normalize the flat pixel axis per query, using at least float32 precision."""
        if pixel_logits.dtype in (torch.float16, torch.bfloat16):
            pixel_logits = pixel_logits.float()
        peak, peak_index = pixel_logits.max(dim=-1, keepdim=True)

        # A literal zero at the selected peak makes its gradient come from the other pixels.
        shifted = (pixel_logits - peak).scatter(-1, peak_index, 0.0)
        other_weights = shifted.exp().scatter(-1, peak_index, 0.0)
        log_normalizer = torch.log1p(other_weights.sum(dim=-1, keepdim=True))
        return (shifted - log_normalizer).exp()

    return (psf_spatial_softmax,)


@app.cell
def psf_decoder(
    F,
    FourierPosEmbed,
    LayerScale,
    MLP,
    ViT5encoder,
    nn,
    psf_spatial_softmax,
    torch,
):
    class PSFCrossAttention(nn.Module):
        def __init__(self, dim, num_heads):
            super().__init__()
            if dim % num_heads:
                raise ValueError("dim must be divisible by heads")
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)
            self.proj = nn.Linear(dim, dim, bias=True)

        def _reshape_heads(self, t):
            b, n, c = t.shape
            return t.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        def forward(self, query, key_input, value_input):
            b, nq, c = query.shape
            q = self.q_norm(self._reshape_heads(self.q_proj(query)))
            k = self.k_norm(self._reshape_heads(self.k_proj(key_input)))
            v = self._reshape_heads(self.v_proj(value_input))
            out = F.scaled_dot_product_attention(q, k, v)
            return self.proj(out.transpose(1, 2).reshape(b, nq, c))


    class PSFQueryBlock(nn.Module):
        def __init__(self, cfg, *, mlp_ratio=4.0, layerscale_init=1e-4):
            super().__init__()
            self.norm_q = nn.RMSNorm(cfg.dim)
            self.norm_kv = nn.RMSNorm(cfg.dim)
            self.cross = PSFCrossAttention(cfg.dim, cfg.heads)
            self.ls1 = LayerScale(cfg.dim, init_value=layerscale_init)
            self.norm2 = nn.RMSNorm(cfg.dim)
            self.mlp = MLP(cfg.dim, mlp_ratio=mlp_ratio)
            self.ls2 = LayerScale(cfg.dim, init_value=layerscale_init)

        def forward(self, q, memory_tokens, key_pos):
            v_in = self.norm_kv(memory_tokens)
            k_in = v_in + key_pos.to(v_in.dtype)
            q = q + self.ls1(self.cross(self.norm_q(q), k_in, v_in))
            return q + self.ls2(self.mlp(self.norm2(q)))


    class FieldPSFDecoder(nn.Module):
        def __init__(self, cfg, *, has_context=False):
            super().__init__()
            self.cfg = cfg
            self.embed = nn.Sequential(nn.Linear(3, cfg.dim), nn.GELU(), nn.Linear(cfg.dim, cfg.dim))
            self.spot_pos_embed = FourierPosEmbed((cfg.patch_grid, cfg.patch_grid), cfg.dim)
            self.spot_type = nn.Parameter(torch.empty(1, 1, 1, cfg.dim))
            self.command_key_ids = nn.Parameter(torch.empty(1, 1, cfg.command_tokens, cfg.dim))
            self.context_type = nn.Parameter(torch.empty(1, 1, cfg.dim)) if has_context else None
            self.blocks = nn.ModuleList(PSFQueryBlock(cfg) for _ in range(cfg.psf_depth))
            self.norm = nn.RMSNorm(cfg.dim)
            self.image = nn.Linear(cfg.dim, cfg.stamp**2)
            self.flux = nn.Linear(cfg.dim, 1)
            self.apply(ViT5encoder._init_weights)
            # Keep O(1) spatial visibility on single-layer cross-attention keys from step 0.
            nn.init.ones_(self.spot_pos_embed.pos_gain)
            nn.init.trunc_normal_(self.spot_type, std=0.02)
            nn.init.trunc_normal_(self.command_key_ids, std=0.02)
            if self.context_type is not None:
                nn.init.trunc_normal_(self.context_type, std=0.02)

        def _build_memory_and_key_pos(self, memory):
            spots = memory.subapertures.flatten(1, 2)
            batch = spots.shape[0]
            dtype = spots.dtype
            spot_table = self.spot_pos_embed.get_pos(device=spots.device, dtype=dtype)[0]
            spot_pos = (spot_table[memory.patch_ids] + self.spot_type.to(dtype)).flatten(1, 2)
            mem_parts = [spots]
            pos_parts = [spot_pos]
            if memory.commands.shape[1]:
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

        def forward(self, memory, queries):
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

    return (FieldPSFDecoder,)


@app.cell(hide_code=True)
def optics_notes(mo):
    mo.md(r"""
    ## Propagation and optional consistency loss

    Use the on-axis phase to form the complex field at the query wavelength. Propagate each frame on its band's native 512 × 512 FFT grid, normalize its intensity to full-image unit flux, take the central 128 × 128 pixels, then average over the same exposure. The two bands have their own angular pixel scales. The optional consistency loss compares the learned and propagated stamps at $(0, 0)$ (within `atol=1e-6` arcsec) using squared Hellinger shape distance plus crop-flux MSE, detaching the propagated PSF by default (`detach_propagated=True`) so unmodeled high-frequency fitting error does not corrupt the phase decoder. [SPECULA propagation implementation](https://github.com/ArcetriAdaptiveOptics/SPECULA/blob/main/specula/lib/calc_psf.py)
    """)
    return


@app.cell
def propagation(torch):
    def integrated_on_axis_psf(phase_j, pupil, wavelength_nm, cfg):
        """[B,T,H,W] J-band radians and [B] wavelengths → [B,S,S] mean intensities."""
        if pupil.ndim != 2 or not pupil.isfinite().all() or (pupil < 0).any() or not (pupil > 0).any():
            raise ValueError("Supply a finite nonnegative 2D amplitude calibration with illuminated pixels")
        if phase_j.ndim != 4 or phase_j.shape[-2:] != pupil.shape or phase_j.shape[1] == 0:
            raise ValueError("Expected a nonempty phase window on the calibrated pupil grid")
        if wavelength_nm.shape != phase_j.shape[:1] or not wavelength_nm.isfinite().all() or (wavelength_nm <= 0).any():
            raise ValueError("Supply one finite positive wavelength in nm per exposure")
        n = cfg.fft_size
        if n < max(pupil.shape):
            raise ValueError("FFT grid must contain the full pupil")
        start = (n - cfg.stamp) // 2
        crop = slice(start, start + cfg.stamp)
        dtype = torch.float64 if phase_j.dtype == torch.float64 else torch.float32
        scale = cfg.ref_nm / wavelength_nm.to(dtype)[:, None, None, None]
        total = phase_j.new_zeros((phase_j.shape[0], cfg.stamp, cfg.stamp), dtype=dtype)
        for chunk in phase_j.split(cfg.frame_chunk, dim=1):
            angle = chunk.to(dtype) * scale
            field = pupil.to(dtype) * torch.complex(angle.cos(), angle.sin())
            focal = torch.fft.fft2(field, s=(n, n))
            intensity = torch.fft.fftshift(focal.abs().square(), dim=(-2, -1))
            flux = intensity.sum(dim=(-2, -1), keepdim=True)
            total = total + (intensity[..., crop, crop] / flux).sum(dim=1)
        return total / phase_j.shape[1]

    return (integrated_on_axis_psf,)


@app.cell
def exposure_losses(torch):
    import math

    def normalize_psf_stamps(summed_stamps, n_frames, *, flux_atol=1e-4):
        """Convert n_frames-summed unit-flux PSF stamps to mean flux per step in >= float32."""
        if isinstance(n_frames, bool) or not math.isfinite(float(n_frames)) or float(n_frames) <= 0:
            raise ValueError("n_frames must be a finite positive number")
        dtype = torch.float64 if summed_stamps.dtype == torch.float64 else torch.float32
        stamps = summed_stamps.to(dtype) / float(n_frames)
        if stamps.ndim < 2 or stamps.shape[-1] != stamps.shape[-2]:
            raise ValueError("Expected square PSF stamps [..., S, S]")
        if not stamps.isfinite().all() or (stamps < 0).any():
            raise ValueError("PSF stamps must be finite and nonnegative")
        if (stamps.sum((-1, -2)) > 1.0 + flux_atol).any():
            raise ValueError("Normalized PSF stamp flux exceeds 1.0; verify n_frames and unit-flux scaling")
        return stamps

    def psf_hellinger_flux_losses(predicted_psf, target_psf, *, flux_atol=1e-4, eps=1e-12):
        """Dimensionless squared Hellinger shape distance and crop-flux MSE in float32."""
        if predicted_psf.shape != target_psf.shape or predicted_psf.ndim < 2 or predicted_psf.shape[-1] != predicted_psf.shape[-2]:
            raise ValueError("Expected matching square predicted and target PSF stamps [..., S, S]")
        predicted = predicted_psf.float()
        target = target_psf.float()
        if not target.isfinite().all() or (target < 0).any():
            raise ValueError("Target PSF stamps must be finite and nonnegative")
        true_flux = target.sum((-1, -2), keepdim=True)
        if (true_flux > 1.0 + flux_atol).any():
            raise ValueError(
                "Target PSF stamp flux exceeds 1.0 + flux_atol; divide summed SPECULA cubes by n_frames"
            )
        pred_flux = predicted.sum((-1, -2), keepdim=True)
        pred_shape = predicted / pred_flux.clamp_min(eps)
        true_shape = target / true_flux.clamp_min(eps)
        root_error = (pred_shape + eps).sqrt() - (true_shape + eps).sqrt()
        distance = 0.5 * root_error.square().sum((-1, -2), keepdim=True)
        valid = true_flux > eps
        shape = (distance * valid).sum() / valid.sum().clamp_min(1)
        flux = (pred_flux - true_flux).square().mean()
        return shape, flux

    def supervised_losses(output, target_phase, target_stamp, pupil, phase_rms=1.0, *, flux_atol=1e-4):
        """FP32 supervised phase MSE (auto-demeaning target piston) plus Hellinger shape and crop-flux MSE."""
        if isinstance(phase_rms, bool) or not math.isfinite(float(phase_rms)) or float(phase_rms) <= 0:
            raise ValueError("phase_rms must be finite and positive")
        illuminated = pupil > 0
        if not illuminated.any():
            raise ValueError("Pupil mask must contain at least one illuminated pixel")
        pred_phase = output["phase_j_rad"]
        if pred_phase.shape != target_phase.shape or target_phase.shape[-2:] != pupil.shape:
            raise ValueError("Predicted and target phases must match the calibrated pupil shape")
        pred_illum = pred_phase[..., illuminated].float()
        target_illum = target_phase[..., illuminated].float()
        if not target_illum.isfinite().all():
            raise ValueError("Target phase must be finite over illuminated pupil pixels")
        # Remove per-frame spatial mean piston from targets while preserving predicted piston penalties.
        target_zero_piston = target_illum - target_illum.mean(dim=-1, keepdim=True)
        phase = ((pred_illum - target_zero_piston) / float(phase_rms)).square().mean()
        shape, flux = psf_hellinger_flux_losses(output["psf"], target_stamp, flux_atol=flux_atol)
        return phase, shape, flux

    return normalize_psf_stamps, psf_hellinger_flux_losses, supervised_losses


@app.cell
def exposure_model(
    ExposureConfig,
    FieldPSFDecoder,
    InterleavedExposureEncoder,
    OnAxisPhaseDecoder,
    illuminated_subapertures,
    integrated_on_axis_psf,
    nn,
    psf_hellinger_flux_losses,
    torch,
):
    def calibrated_amplitude(values):
        pupil = torch.as_tensor(values, dtype=torch.float32).detach().clone()
        if pupil.ndim != 2 or not pupil.isfinite().all() or (pupil < 0).any() or not (pupil > 0).any():
            raise ValueError("Supply a finite nonnegative 2D amplitude calibration with illuminated pixels")
        return pupil


    class PSFReconstructionTransformer(nn.Module):
        def __init__(self, pupil_amplitude, cfg=ExposureConfig(), *, phase_pupil_amplitude=None, telemetry_adapters=None):
            super().__init__()
            query_pupil = calibrated_amplitude(pupil_amplitude)
            pupil = query_pupil if phase_pupil_amplitude is None else calibrated_amplitude(phase_pupil_amplitude)
            if cfg.fft_size < max(pupil.shape):
                raise ValueError("FFT grid must contain the full pupil")
            self.cfg = cfg
            self.register_buffer("pupil", pupil)  # Phase output, supervision, and Fourier propagation.
            self.register_buffer("_separate_query_pupil", query_pupil if phase_pupil_amplitude is not None else None)
            self.encoder = InterleavedExposureEncoder(cfg, telemetry_adapters)
            self.phase_decoder = OnAxisPhaseDecoder(cfg, pupil, query_pupil_shape=query_pupil.shape)
            self.psf_decoder = FieldPSFDecoder(cfg, has_context=bool(telemetry_adapters))

        @property
        def query_pupil(self):
            return self.pupil if self._separate_query_pupil is None else self._separate_query_pupil

        def encode(self, frames, dm_commands, *, telemetry=None):
            if dm_commands is None:
                raise ValueError("Supply the applied mirror commands for science inference")
            active = illuminated_subapertures(self.query_pupil, self.cfg.patch_grid)
            return self.encoder(frames, dm_commands, active.expand(*frames.shape[:2], -1), telemetry=telemetry)

        def decode_phase(self, memory):
            grid = memory.subapertures
            b, t = grid.shape[:2]
            coords = self.encoder.spatial.patch_coords[memory.patch_ids[0, 0]]
            frames = grid.flatten(0, 1)  # science exposures share one registered pupil
            phase = self.phase_decoder(frames, coords, self.pupil, query_pupil=self.query_pupil)
            return phase.reshape(b, t, *self.pupil.shape)

        def forward(self, frames, dm_commands, queries, *, telemetry=None):
            memory = self.encode(frames, dm_commands, telemetry=telemetry)
            return {
                "psf": self.psf_decoder(memory, queries),
                "phase_j_rad": self.decode_phase(memory),
            }

        def on_axis_consistency(self, outputs, queries, *, detach_propagated=True, atol=1e-6):
            """Hellinger shape + crop-flux MSE over on-axis queries (within atol arcsec)."""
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

    return (PSFReconstructionTransformer,)


@app.cell(hide_code=True)
def usage(mo):
    mo.md(r"""
    ## Running one exposure

    Supply the native 256 × 256 pupil amplitude map once. The model uses it for the phase queries, the illuminated-pixel mask and the optional Fourier propagation. The 224 × 224 SHWFS images are a separate input. Place the model and input tensors on the same device.

    ```python
    model = PSFReconstructionTransformer(pupil_256)

    # field_xy_arcsec: [B,1025,2]. field_ids: [B,1025], with one on-axis ID (-1) per exposure.
    bands = field_xy_arcsec.new_tensor([1250., 2200.])
    xy = field_xy_arcsec[:, :, None, :].expand(-1, -1, 2, -1)
    nm = bands.view(1, 1, 2, 1).expand(*xy.shape[:-1], 1)
    queries = torch.cat((xy, nm), dim=-1).flatten(1, 2)  # J and K interleaved
    # Both wavelengths at the on-axis field and at one of the farthest fields.
    assert ((field_ids == -1).sum(dim=1) == 1).all()
    on_axis = (field_ids == -1).long().argmax(dim=1)
    outer = field_xy_arcsec.square().sum(dim=-1).argmax(dim=1)
    rows = torch.stack((2 * on_axis, 2 * on_axis + 1, 2 * outer, 2 * outer + 1), dim=1)
    example_queries = queries.gather(1, rows[:, :, None].expand(-1, -1, 3))
    # Keep the frames and applied commands in the same chronological order.
    outputs = model(shwfs_frames, dm_commands, example_queries)

    # Convert n_frames-summed SPECULA cubes to step-mean unit-flux stamps [B,Q,S,S].
    target_stamps = normalize_psf_stamps(summed_stamps, n_frames=shwfs_frames.shape[1])

    # Demeans residual_phase [B,T,H,W] per frame over model.pupil > 0 while preserving
    # predicted piston penalties, and rejects un-divided (sum > 1 + 1e-4) PSF stamps.
    phase_loss, shape_loss, flux_loss = supervised_losses(
        outputs, residual_phase, target_stamps, model.pupil, phase_rms=training_phase_rms
    )

    # Optional once the propagated on-axis PSF agrees with the simulation.
    # consistency = model.on_axis_consistency(outputs, example_queries)
    ```

    For training, sample a subset of queries and include on-axis rows when using the optional loss. Index the J/K target stamps with the same field and band indices and divide multi-frame summed exports with `normalize_psf_stamps` before calling `supervised_losses`. Because `supervised_losses` automatically demeans `target_phase` per frame over `pupil > 0` while preserving predicted piston penalties, returns dimensionless squared Hellinger shape distance and crop-flux MSE in float32, and raises `ValueError` on negative or un-divided (`sum > 1 + 1e-4`) PSF stamps, it guards against both piston-export mismatches and un-normalized PSF targets.

    To evaluate many fields without repeating the encoder, call `memory = model.encode(shwfs_frames, dm_commands)` once (passing `telemetry=...` if auxiliary instruments are registered). The returned `ExposureMemory` holds the compact sequence of illuminated spots per frame in `memory.subapertures`, their original detector indices in `memory.patch_ids`, the per-frame command tokens in `memory.commands`, and any normalized auxiliary instrument tokens in `memory.context`. Pass successive batches of field and wavelength queries to `model.psf_decoder(memory, query_batch)`. Call `model.decode_phase(memory)` once for the phase sequence.
    """)
    return


@app.cell
def wind_tubes(dataclass, torch):
    @dataclass
    class WindTubeMask:
        visible: torch.Tensor       # original detector indices [B,T,V]
        target_frames: torch.Tensor # [B,Q]
        target_patches: torch.Tensor
        tube_frames: torch.Tensor   # [B]


    def sample_wind_tubes(active, time, wind_mps, pitch_m, cadence_s, mask_fraction, max_targets, generator=None):
        """Sample a fixed visible count per frame, allowing a different tube duration per exposure."""
        import math

        if time < 1 or active.numel() < 2 or max_targets < 1 or not 0 < mask_fraction < 1:
            raise ValueError("Need frames, at least two illuminated spots, targets and a mask fraction in (0,1)")
        if not all(math.isfinite(x) and x > 0 for x in (pitch_m, cadence_s)):
            raise ValueError("Subaperture pitch in metres and frame cadence in seconds must be finite and positive")
        if wind_mps.ndim != 1 or not wind_mps.isfinite().all() or (wind_mps < 0).any():
            raise ValueError("Supply one finite nonnegative maximum layer wind speed in m/s per exposure")
        # Zero wind gives a full-exposure tube. Round half up and clip to the available frames.
        crossing = 2 * pitch_m / (cadence_s * wind_mps)
        lengths = (crossing + 0.5).floor().clamp(1, time).long()
        hidden_count = min(active.numel() - 1, max(1, round(mask_fraction * active.numel())))
        visible, target_frames, target_patches = [], [], []
        device = active.device
        for length in lengths.tolist():
            segments = (time + length - 1) // length
            order = torch.rand(segments, active.numel(), device=device, generator=generator).argsort(-1)
            ids = active[order].repeat_interleave(length, dim=0)[:time]
            visible.append(ids[:, hidden_count:].sort(dim=-1).values)
            choices = torch.randperm(time * hidden_count, device=device, generator=generator)[:max_targets]
            target_frames.append(choices // hidden_count)
            target_patches.append(ids[choices // hidden_count, choices % hidden_count])
        return WindTubeMask(torch.stack(visible), torch.stack(target_frames), torch.stack(target_patches), lengths)

    return (sample_wind_tubes,)


@app.cell
def multimodal_mask(torch):
    def sample_modality_counts(spots, frames, sizes, mask_fraction, source_dropout, device, generator):
        """Split one visible-token budget, respecting the cost of each physical reading."""
        if spots < 2 or frames < 1 or not 0 < mask_fraction < 1 or not 0 <= source_dropout <= 1:
            raise ValueError("Need illuminated spots, frames, 0 < mask_fraction < 1 and 0 <= source_dropout <= 1")
        # Reserve one visible and one hidden spot in each frame for the wind-tube task.
        total = frames * spots + sum(count * cost for count, cost in sizes.values())
        budget = max(frames, round((1 - mask_fraction) * total)) - frames
        capacity = {}
        for name, (count, cost) in sizes.items():
            dropped = torch.rand((), device=device, generator=generator).item() < source_dropout
            capacity[name] = 0 if dropped else count
        available = (spots - 2) * frames + sum(capacity[k] * cost for k, (_, cost) in sizes.items())
        budget = min(budget, available)
        counts = {name: 0 for name in sizes}
        names = [name for name in sizes if capacity[name]]
        order = torch.randperm(len(names), device=device, generator=generator).tolist()
        # Independent Gamma(1,1) draws normalized by their sum give Dirichlet(1,...,1).
        # Include one component for spots. Map shares to legal counts of whole readings.
        weights = torch.empty(len(names) + 1, device=device).exponential_(generator=generator).tolist()
        remaining_weight = sum(weights)
        for index in order:
            name = names[index]
            cost = sizes[name][1]
            available -= capacity[name] * cost
            low = max(0, (budget - available + cost - 1) // cost)
            high = min(capacity[name], budget // cost)
            # A physical reading is indivisible. Leave any remainder to the spots.
            low = min(low, high)
            share = weights[index] / remaining_weight
            remaining_weight -= weights[index]
            count = low + min(high - low, int(share * (high - low + 1)))
            counts[name] = count
            budget -= count * cost
        return min(spots - 1, 1 + budget // frames), counts


    def partition_readings(values, visible, generator):
        order = torch.rand(values.shape[:2], device=values.device, generator=generator).argsort(1)
        return order[:, :visible].sort(1).values, order[:, visible:].sort(1).values

    return partition_readings, sample_modality_counts


@app.cell
def telemetry_readout(F, LayerScale, MLP, RotaryEmbedding, ViT5encoder, nn, rotate_half, torch):
    class KeyPosRotaryCrossAttention(nn.Module):
        """Fused SDPA cross-attention with K-only spatial/modality embeddings and 1D relative time RoPE."""
        def __init__(self, dim, num_heads, *, rope_base=1e-4):
            super().__init__()
            if dim % (4 * num_heads):
                raise ValueError("dim must be divisible by 4 * heads for half-head 1D time RoPE")
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)
            self.time_rope = RotaryEmbedding(self.head_dim // 2, base=rope_base)
            self.proj = nn.Linear(dim, dim, bias=True)

        def _reshape_heads(self, t):
            b, n, c = t.shape
            return t.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        def _apply_time_rope(self, t, positions):
            half = self.head_dim // 2
            t_rot, t_pass = t[..., :half], t[..., half:]
            inv_freq = self.time_rope.inv_freq.to(device=t.device, dtype=t.dtype)
            pos = positions.to(device=t.device, dtype=t.dtype)
            if pos.ndim == 3 and pos.shape[-1] == 2:
                pos = pos[..., 0]
            if pos.ndim == 1:
                freqs = torch.einsum("n,d->nd", pos, inv_freq)
                emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
                cos = emb.cos().unsqueeze(0).unsqueeze(0)
                sin = emb.sin().unsqueeze(0).unsqueeze(0)
            elif pos.ndim == 2:
                freqs = torch.einsum("bn,d->bnd", pos, inv_freq)
                emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
                cos = emb.cos().unsqueeze(1)
                sin = emb.sin().unsqueeze(1)
            else:
                raise ValueError(f"Expected 1D (N,) or 2D (B, N) timestamps, got {tuple(pos.shape)}")
            t_rot = t_rot * cos + rotate_half(t_rot) * sin
            return torch.cat((t_rot, t_pass), dim=-1)

        def forward(self, query, key_input, value_input, *, query_times, key_times):
            b, nq, c = query.shape
            q = self.q_norm(self._reshape_heads(self.q_proj(query)))
            k = self.k_norm(self._reshape_heads(self.k_proj(key_input)))
            v = self._reshape_heads(self.v_proj(value_input))
            q = self._apply_time_rope(q, query_times)
            k = self._apply_time_rope(k, key_times)
            out = F.scaled_dot_product_attention(q, k, v)
            return self.proj(out.transpose(1, 2).reshape(b, nq, c))


    class KeyPosRotaryCrossBlock(nn.Module):
        """Pre-RMSNorm + QK-RMSNorm + LayerScale cross-attention block with K-only key_pos and 1D time RoPE."""
        def __init__(self, cfg, *, mlp_ratio=4.0, layerscale_init=1e-4):
            super().__init__()
            self.norm_q = nn.RMSNorm(cfg.dim)
            self.norm_kv = nn.RMSNorm(cfg.dim)
            self.cross = KeyPosRotaryCrossAttention(cfg.dim, cfg.heads)
            self.ls1 = LayerScale(cfg.dim, init_value=layerscale_init)
            self.norm2 = nn.RMSNorm(cfg.dim)
            self.mlp = MLP(cfg.dim, mlp_ratio=mlp_ratio)
            self.ls2 = LayerScale(cfg.dim, init_value=layerscale_init)

        def forward(self, q, memory_tokens, key_pos, *, query_times, key_times):
            v_in = self.norm_kv(memory_tokens)
            k_in = v_in + key_pos.to(v_in.dtype)
            q = q + self.ls1(
                self.cross(self.norm_q(q), k_in, v_in, query_times=query_times, key_times=key_times)
            )
            return q + self.ls2(self.mlp(self.norm2(q)))


    class TelemetryReadout(nn.Module):
        """Query the shared memory at each hidden reading's acquisition time."""
        def __init__(self, cfg, features):
            super().__init__()
            self.query = nn.Parameter(torch.empty(1, 1, cfg.dim))
            nn.init.trunc_normal_(self.query, std=0.02)
            self.cross = KeyPosRotaryCrossBlock(cfg, layerscale_init=1e-4)
            self.output = nn.Sequential(nn.RMSNorm(cfg.dim), nn.Linear(cfg.dim, features))
            self.apply(ViT5encoder._init_weights)

        def forward(self, positions, keys, key_pos, key_times):
            queries = self.query.expand(*positions.shape, -1)
            decoded = self.cross(queries, keys, key_pos, query_times=positions, key_times=key_times)
            return self.output(decoded)

    return KeyPosRotaryCrossAttention, KeyPosRotaryCrossBlock, TelemetryReadout


@app.cell
def tube_pretraining(
    F,
    FourierPosEmbed,
    KeyPosRotaryCrossBlock,
    TelemetryReadout,
    ViT5encoder,
    detector_spots,
    illuminated_subapertures,
    nn,
    partition_readings,
    sample_modality_counts,
    sample_wind_tubes,
    select_rows,
    torch,
    validate_readings,
):
    class TubeMaskPretrainer(nn.Module):
        """Reconstruct hidden detector spots and telemetry readings from one shared encoder."""
        def __init__(self, model, *, command_scale=1.0):
            super().__init__()
            self.encoder = model.encoder
            cfg = self.encoder.cfg
            self.register_buffer("registered_pupil", model.query_pupil.detach().clone())
            scale = torch.as_tensor(command_scale, dtype=torch.float32).expand(cfg.modes).clone()
            if not scale.isfinite().all() or (scale <= 0).any():
                raise ValueError("Each command mode needs a finite, positive reconstruction scale")
            self.register_buffer("command_scale", scale)
            self.query_position = FourierPosEmbed((cfg.patch_grid, cfg.patch_grid), cfg.dim)
            self.spot_pos_embed = FourierPosEmbed((cfg.patch_grid, cfg.patch_grid), cfg.dim)
            self.spot_type = nn.Parameter(torch.empty(1, 1, 1, cfg.dim))
            self.command_key_ids = nn.Parameter(torch.empty(1, 1, cfg.command_tokens, cfg.dim))
            self.context_type = (
                nn.Parameter(torch.empty(1, 1, cfg.dim))
                if bool(self.encoder.telemetry_adapters)
                else None
            )
            self.cross = KeyPosRotaryCrossBlock(cfg, layerscale_init=1e-4)
            self.readout = nn.Sequential(nn.RMSNorm(cfg.dim), nn.Linear(cfg.dim, (cfg.frame_size // cfg.patch_grid)**2))
            self.query_position.apply(ViT5encoder._init_weights)
            self.spot_pos_embed.apply(ViT5encoder._init_weights)
            self.cross.apply(ViT5encoder._init_weights)
            self.readout.apply(ViT5encoder._init_weights)
            nn.init.ones_(self.query_position.pos_gain)
            nn.init.ones_(self.spot_pos_embed.pos_gain)
            nn.init.trunc_normal_(self.spot_type, std=0.02)
            nn.init.trunc_normal_(self.command_key_ids, std=0.02)
            if self.context_type is not None:
                nn.init.trunc_normal_(self.context_type, std=0.02)
            self.source_heads = nn.ModuleDict({"dm": TelemetryReadout(cfg, cfg.modes)})
            for name, adapter in self.encoder.telemetry_adapters.items():
                self.source_heads[name] = TelemetryReadout(cfg, adapter.features)

        def _build_memory_and_key_pos(self, memory):
            spots = memory.subapertures.flatten(1, 2)
            batch = spots.shape[0]
            dtype = spots.dtype
            spot_table = self.spot_pos_embed.get_pos(device=spots.device, dtype=dtype)[0]
            spot_pos = (spot_table[memory.patch_ids] + self.spot_type.to(dtype)).flatten(1, 2)
            mem_parts = [spots]
            pos_parts = [spot_pos]
            if memory.commands.shape[1]:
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

        def forward(self, frames, max_wind_mps, *, dm_commands=None, telemetry=None,
                    subaperture_pitch_m, cadence_s=0.002, mask_fraction=0.75, source_dropout=0.15,
                    max_targets=256, generator=None):
            if frames.ndim != 4 or min(frames.shape[:2]) < 1:
                raise ValueError("Expected nonempty detector exposures [B,T,H,W]")
            batch, time = frames.shape[:2]
            cfg = self.encoder.cfg
            speeds = torch.as_tensor(max_wind_mps, dtype=torch.float32, device=frames.device)
            if speeds.ndim == 0:
                speeds = speeds.expand(batch)
            if speeds.shape != (batch,):
                raise ValueError("max_wind_mps must be scalar or have one value per exposure")
            timeline = torch.arange(time, device=frames.device).expand(batch, -1)
            sources = {}
            sizes = {}
            if dm_commands is not None:
                validate_readings(dm_commands, timeline, frames, cfg.modes)
                sources["dm"] = (dm_commands, timeline)
                sizes["dm"] = (time, cfg.command_tokens)
            for name, (values, positions) in (telemetry or {}).items():
                adapter = self.encoder.telemetry_adapters[name]
                validate_readings(values, positions, frames, adapter.features)
                sources[name] = (values, positions)
                sizes[name] = (values.shape[1], 1)

            active = illuminated_subapertures(self.registered_pupil, cfg.patch_grid)
            spots, counts = sample_modality_counts(active.numel(), time, sizes, mask_fraction,
                                                    source_dropout, frames.device, generator)
            mask = sample_wind_tubes(active, time, speeds, subaperture_pitch_m, cadence_s,
                                     1 - spots / active.numel(), max_targets, generator)
            visible, hidden, context = {}, {}, {}
            key_times = [timeline.repeat_interleave(spots, 1)]
            for name, (values, positions) in sources.items():
                keep, hide = partition_readings(values, counts[name], generator)
                visible[name], hidden[name] = keep, hide
                if keep.shape[1]:
                    times = select_rows(positions, keep)
                    key_times.append(times.repeat_interleave(sizes[name][1], 1))
                    if name != "dm":
                        context[name] = (select_rows(values, keep), times)
            memory = self.encoder(frames, dm_commands, mask.visible, command_rows=visible.get("dm"),
                                  telemetry=context)
            keys, key_pos = self._build_memory_and_key_pos(memory)
            key_times_cat = torch.cat(key_times, dim=1)
            queries = self.query_position.get_pos(device=keys.device, dtype=keys.dtype)[0][mask.target_patches]
            decoded = self.cross(queries, keys, key_pos, query_times=mask.target_frames, key_times=key_times_cat)
            predicted = self.readout(decoded)
            pixels = detector_spots(frames, cfg.patch_grid, mask.target_frames, mask.target_patches)
            losses = {"spots": F.mse_loss(predicted.float(), torch.asinh(pixels.detach().float()))}
            predictions = {}
            for name, (values, positions) in sources.items():
                rows = hidden[name]
                if rows.shape[1]:
                    scale = self.command_scale if name == "dm" else self.encoder.telemetry_adapters[name].target_scale
                    output = self.source_heads[name](select_rows(positions, rows), keys, key_pos, key_times_cat).float()
                    target = select_rows(values.detach(), rows).float() / scale
                    losses[name] = F.mse_loss(output, target)
                    predictions[name] = output * scale  # return the original physical units
            return {"loss": sum(losses.values()), "losses": losses, "predicted_asinh_electrons": predicted,
                    "telemetry_predictions": predictions, "visible_rows": visible, "hidden_rows": hidden,
                    "mask": mask}

    return (TubeMaskPretrainer,)


@app.cell(hide_code=True)
def pretraining_notes(mo):
    mo.md(r"""
    ## MultiMAE pretraining with detector spots and applied mirror commands

    Each exposure supplies the detector frames and the modal command actually applied during each frame. The encoder sees a different mixture of the two sources on each draw. The default visible budget is 25% of the available measurement tokens. Each illuminated spot costs one token. Each visible command costs 12 tokens at the default configuration because the frame encoder projects the complete command vector into 12 embeddings. The sampler selects whole measurements before either projection. Four learned registers per frame are outside the budget.

    **What gets hidden?** The sampler draws modality shares from a symmetric Dirichlet distribution and maps them to the feasible counts of whole measurements, retaining at least one visible and one hidden spot in every frame. Whole readings and an equal spot count per frame make the budget approximate. Independently for every non-image source—including applied DM commands (`"dm"`) as well as any optional auxiliary instruments—`source_dropout` (default `0.15`) hides that source for the entire batch. Among detector spots, the chosen locations stay hidden for approximately $2d/(v_{\max}\Delta t)$ frames, where $d$ is the projected subaperture pitch and $\Delta t$ is the cadence. Halfway through this interval the fastest layer has moved about one pitch. The interval is rounded and clipped to the exposure. Zero wind gives a full-exposure tube. Dark subapertures are discarded. A hidden command removes all its projections for that frame.

    **What gets reconstructed?** The hidden-spot decoder queries up to 256 hidden spots by 2D pupil Fourier position and frame index, predicting the 49 pixel values in asinh-transformed electrons. A `TelemetryReadout` head for applied DM commands (`"dm"`)—and one for each registered auxiliary instrument—queries the acquisition frame time of every hidden reading to predict its physical vector. Both the hidden-spot decoder and every `TelemetryReadout` head read the shared visible encoder memory through a `KeyPosRotaryCrossBlock`: cross-attention keys `K` add 2D pupil Fourier embeddings on visible subapertures plus learned modality/slot embeddings (`spot`, `dm_0..11`, and auxiliary `context`), values `V` remain unshifted after `RMSNorm`, and relative 1D frame-time RoPE relates each query timestamp to every key timestamp. The driver scales each modal target by its RMS over the training exposures. The objective sums one mean squared error per source with hidden targets, giving each source equal weight regardless of its number of pixels or coefficients. Command and auxiliary predictions returned by the pretrainer are in their original units.

    ```python
    pretrainer = TubeMaskPretrainer(model, command_scale=training_mode_rms).to(shwfs_frames.device)
    result = pretrainer(shwfs_frames, max_wind_mps, dm_commands=applied_commands,
                        subaperture_pitch_m=pitch_m)
    result["loss"].backward()
    ```

    **Adding another instrument.** Register a named `TelemetryAdapter(features, cfg.dim, target_scale=...)` when constructing the science model. Its input is a batch of vectors shaped `[batch, readings, features]`; it produces one token per reading. Override its `forward` method for a different embedding. Pass the same `telemetry={name: (values, frame_positions)}` argument to the science model or the pretrainer. Frame positions have shape `[batch, readings]` and may be fractional. One measurement for a 100-frame exposure gets one token at its acquisition time. Omit the source for exposures where it was never measured. The pretrainer builds its reconstruction head from the registered feature count and uses its target scale in the loss.

    Both attention schedules use these same masks and heads. Transfer the shared encoder, including its telemetry projections, to the science model for phase and PSF supervision.
    """)
    return


@app.cell
def smoke_check(
    ExposureConfig,
    PSFReconstructionTransformer,
    integrated_on_axis_psf,
    psf_spatial_softmax,
    torch,
):
    def check_exposure_model(psf_depth=1):
        # Small synthetic window, with a missing pupil pixel and aligned applied commands.
        cfg = ExposureConfig(frame_size=28, patch_grid=4, modes=3, command_tokens=2, dim=16, heads=2,
                             encoder_pairs=1, psf_depth=psf_depth,
                             frame_chunk=2, stamp=8, fft_size=64, encoder_attention="interleaved")
        pupil = torch.ones(32, 32)
        pupil[0, 0] = 0
        model = PSFReconstructionTransformer(pupil, cfg).eval()
        assert len(model.psf_decoder.blocks) == psf_depth
        assert model.phase_decoder.query_embed.projection.in_features == 64
        assert model.encoder.spatial.patch_embed.proj.kernel_size == (7, 7)
        frames = torch.rand(1, 3, 28, 28)
        commands = torch.randn(1, 3, 3)
        queries = torch.tensor([[[0., 0., 1250.], [6., -3., 2200.], [0., 0., 2200.]]])
        out = model(frames, commands, queries)
        phase, psf = out["phase_j_rad"], out["psf"]
        assert phase.shape == (1, 3, 32, 32) and psf.shape == (1, 3, 8, 8)
        assert (phase[..., 0, 0] == 0).all()
        assert (psf > 0).all() and (psf.sum((-2, -1)) <= 1).all()
        with torch.no_grad():
            memory = model.encode(frames, commands)
            assert memory.subapertures.shape == (1, 3, 16, 16)
            assert memory.commands.shape == (1, 3, 2, 16)
            torch.testing.assert_close(model.psf_decoder(memory, queries[:, 1:2]), psf[:, 1:2])
        detached_loss = model.on_axis_consistency(out, queries)
        detached_loss.backward(retain_graph=True)
        assert model.phase_decoder.phase_head.weight.grad is None
        assert model.psf_decoder.image.weight.grad is not None
        assert model.psf_decoder.image.weight.grad.isfinite().all() and model.psf_decoder.image.weight.grad.abs().max() > 0
        model.zero_grad(set_to_none=True)

        loss = model.on_axis_consistency(out, queries, detach_propagated=False)
        loss.backward()
        for weight in (model.encoder.spatial.patch_embed.proj.weight, model.encoder.spatial.command_proj.weight,
                       model.phase_decoder.query_embed.projection.weight, model.phase_decoder.phase_head.weight,
                       model.psf_decoder.image.weight):
            assert weight.grad.isfinite().all() and weight.grad.abs().max() > 0

        for block in model.psf_decoder.blocks:
            for weight in (
                block.cross.q_proj.weight,
                block.cross.k_proj.weight,
                block.cross.v_proj.weight,
                block.cross.proj.weight,
                block.mlp.fc1.weight,
                block.mlp.fc2.weight,
            ):
                assert weight.grad is not None and weight.grad.isfinite().all() and weight.grad.abs().max() > 0

        # A known constant phase must survive on the pupil for the supervised loss to see it.
        with torch.no_grad():
            model.phase_decoder.phase_head.weight.zero_()
            model.phase_decoder.phase_head.bias.fill_(1.5)
            expected_phase = (pupil > 0).to(phase.dtype).expand_as(phase) * 1.5
            torch.testing.assert_close(model.decode_phase(memory), expected_phase)

        # The two equal-mean pupil tiles differ only in where the light falls.
        with torch.no_grad():
            embed = model.phase_decoder.query_embed
            embed.projection.weight.zero_()
            embed.projection.weight[0, 0] = 1
            top_left = torch.zeros_like(pupil)
            top_left[0, 0] = 1
            adjacent = torch.zeros_like(pupil)
            adjacent[0, 1] = 1
            delta = embed(top_left) - embed(adjacent)
            expected = torch.zeros_like(delta)
            expected[0, 0, 0] = 1
            torch.testing.assert_close(delta, expected)

        # A concentrated PSF retains the brightest pixel's small positive derivative.
        logits = torch.tensor([[0., -20.]], requires_grad=True)
        weights = psf_spatial_softmax(logits)
        grad, = torch.autograd.grad(weights[0, 0], logits)
        reference = torch.softmax(logits.detach().double(), dim=-1)
        small = (reference[0, 0] * reference[0, 1]).float()
        torch.testing.assert_close(grad[0], torch.stack((small, -small)), atol=0, rtol=1e-5)

        # A single illuminated pixel gives uniform intensity at every wavelength.
        pinhole = torch.zeros_like(pupil)
        pinhole[3, 4] = 1
        flat = integrated_on_axis_psf(phase.detach(), pinhole, queries[:, 0, 2], cfg)
        torch.testing.assert_close(flat, torch.full_like(flat, 1 / cfg.fft_size**2))
        return {"encoder patches": tuple(memory.subapertures.shape), "command memory": tuple(memory.commands.shape),
                "phase shape": tuple(phase.shape), "PSF shape": tuple(psf.shape),
                "pinhole stamp flux": flat.sum().item(), "both heads received gradients": True}

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        exposure_check = check_exposure_model()
    exposure_check
    return


@app.cell
def interleaved_check(ExposureConfig, PSFReconstructionTransformer, torch):
    def check_interleaved_attention():
        cfg = ExposureConfig(frame_size=14, patch_grid=2, modes=3, command_tokens=2,
                             dim=16, heads=2, encoder_pairs=2,
                             phase_depth=1, frame_chunk=8, stamp=4, fft_size=16,
                             encoder_attention="interleaved")
        model = PSFReconstructionTransformer(torch.ones(8, 8), cfg).eval()
        assert [role for role, _ in model.encoder.attention_schedule()] == ["frame", "global"] * cfg.encoder_pairs
        blocks = [block for _, block in model.encoder.attention_schedule()]
        first_global = blocks[1]
        shapes = []
        observed = []
        for block in blocks:
            block.register_forward_pre_hook(lambda module, args: shapes.append(tuple(args[0].shape[:2])))
        # Uniform attention plus identity values gives an exact mean over every visible token.
        with torch.no_grad():
            first_global.attn.q_proj.weight.zero_()
            first_global.attn.k_proj.weight.zero_()
            first_global.attn.v_proj.weight.copy_(torch.eye(cfg.dim))
            first_global.attn.proj.weight.copy_(torch.eye(cfg.dim))
            first_global.attn.proj.bias.zero_()
        first_global.attn.register_forward_hook(
            lambda module, args, kwargs, result: observed.append((kwargs["x"], result)), with_kwargs=True
        )
        frames = torch.randn(2, 3, 14, 14)
        commands = torch.randn(2, 3, 3)
        memory = model.encode(frames, commands)
        # Six independent frames of ten tokens, then two independent exposures of thirty.
        assert shapes == [(6, 10), (2, 30), (6, 10), (2, 30)]
        values, result = observed[0]
        torch.testing.assert_close(result, values.mean(1, keepdim=True).expand_as(values), atol=1e-6, rtol=1e-5)
        assert not torch.allclose(result[0, 0], values[0, :10].mean(0))
        assert memory.subapertures.shape == (2, 3, 4, 16) and memory.commands.shape == (2, 3, 2, 16)
        return {"block inputs (batch, tokens)": shapes, "exposure-wide mean verified": True}


    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(37)
        interleaved_attention_check = check_interleaved_attention()
    interleaved_attention_check
    return


@app.cell
def omega_check(ExposureConfig, PSFReconstructionTransformer, torch):
    def check_omega_attention():
        cfg = ExposureConfig(frame_size=14, patch_grid=2, modes=3, command_tokens=2, dim=16,
                             heads=2, frame_chunk=6,
                             fft_size=16, stamp=4, encoder_attention="omega")
        model = PSFReconstructionTransformer(torch.ones(8, 8), cfg).eval()
        encoder = model.encoder
        blocks = [block for _, block in encoder.attention_schedule()]
        assert encoder.register_stages == (1, 5, 9)
        inputs = []
        for block in blocks:
            block.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
        # Replace the selected blocks on this disposable model by their exposure-wide mean.
        def register_mean(module, args, result):
            return args[0].mean(dim=1, keepdim=True).expand_as(args[0])

        frame_outputs = []
        for stage in encoder.register_stages:
            blocks[2 * stage].register_forward_hook(lambda module, args, result: frame_outputs.append(result))
            blocks[2 * stage + 1].register_forward_hook(register_mean)
        memory = model.encode(torch.randn(2, 3, 14, 14), torch.randn(2, 3, 3))
        assert [x.shape[1] for x in inputs[1::2]] == [30, 12, 30, 30, 30, 12, 30, 30, 30, 12, 30, 30]
        # A frame block immediately precedes and follows each register-only stage.
        # Compare the outgoing frame tokens to the next frame block's input.
        for local, stage in zip(frame_outputs, encoder.register_stages):
            before = local.reshape(2, 3, 10, 16)
            after = inputs[2 * stage + 2].reshape_as(before)
            registers = before[:, :, 6:].reshape(2, 12, 16)
            assert torch.equal(inputs[2 * stage + 1], registers)
            expected = registers.mean(1)[:, None, None, :].expand_as(after[:, :, 6:])
            expected_tokens = torch.cat((before[:, :, :6], expected), dim=2)
            torch.testing.assert_close(after, expected_tokens, rtol=0, atol=0)
        assert memory.subapertures.shape == (2, 3, 4, 16)
        return {"cross-frame sequence lengths": [x.shape[1] for x in inputs[1::2]]}


    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(38)
        omega_attention_check = check_omega_attention()
    omega_attention_check
    return


@app.cell
def pretraining_check(
    ExposureConfig,
    PSFReconstructionTransformer,
    TelemetryAdapter,
    TubeMaskPretrainer,
    detector_spots,
    select_rows,
    torch,
):
    def check_wind_pretraining():
        # The four pupil tiles are dark, partially illuminated, fully lit and fully lit.
        pupil = torch.ones(16, 16)
        pupil[:8] = 0
        pupil[0, 8] = 0.2
        frames = torch.randn(2, 6, 14, 14)
        commands = torch.rand(2, 6, 3)
        queries = torch.tensor([[[0., 0., 1250.]]]).expand(2, -1, -1)
        for mode in ("interleaved", "omega"):
            cfg = ExposureConfig(frame_size=14, patch_grid=2, modes=3, dim=16, heads=2,
                                 encoder_pairs=2, encoder_attention=mode,
                                 stamp=4, fft_size=16)
            model = PSFReconstructionTransformer(pupil, cfg, telemetry_adapters={"probe": TelemetryAdapter(2, cfg.dim)})
            trainer = TubeMaskPretrainer(model)
            def pretrain(images, applied=commands, extra=None, dropout=0.0, seed=35):
                return trainer(images, [10., 0.], subaperture_pitch_m=0.02, mask_fraction=1/3,
                               dm_commands=applied, telemetry=extra, source_dropout=dropout,
                               generator=torch.Generator().manual_seed(seed))

            with torch.no_grad():
                changed = frames.clone()
                changed[:, :, :7, :7] += 500
                science = model(frames, commands, queries)
                for key, value in model(changed, commands, queries).items():
                    torch.testing.assert_close(value, science[key], rtol=0, atol=0)
                memory = model.encode(frames, commands)
                assert memory.patch_ids[0, 0].tolist() == [1, 2, 3]
                ids = memory.patch_ids
                time = torch.arange(6)[None, :, None]
                pixels = detector_spots(frames, 2, time, ids)
                spatial = model.encoder.spatial
                compact, _ = spatial.embed_visible(pixels, ids, None)
                dense = spatial.patch_embed(torch.asinh(frames.reshape(-1, 1, 14, 14)))
                dense = dense + spatial.pos_embed.get_pos()
                torch.testing.assert_close(compact[:, :, :3], dense[:, 1:].reshape(2, 6, 3, 16))
            seen = []
            hook = model.encoder.frame_blocks[0].register_forward_pre_hook(
                lambda module, args: seen.append(args[0].shape[1]))
            result = pretrain(frames)
            hook.remove()
            mask = result["mask"]
            assert set(seen) == {6, 6 + cfg.command_tokens}
            assert result["visible_rows"]["dm"].shape == (2, 4)
            assert result["hidden_rows"]["dm"].shape == (2, 2)
            assert mask.tube_frames.tolist() == [2, 6]
            for start in (0, 2, 4):
                assert torch.equal(mask.visible[0, start], mask.visible[0, start + 1])
            assert torch.equal(mask.visible[1], mask.visible[1, :1].expand_as(mask.visible[1]))
            assert (mask.target_patches > 0).all()
            visible_at_query = mask.visible[torch.arange(2)[:, None], mask.target_frames]
            assert (visible_at_query != mask.target_patches[..., None]).all()
            # Change every hidden target's pixels. The loss sees them, the encoder cannot.
            with torch.no_grad():
                patches = changed.unfold(2, 7, 7).unfold(3, 7, 7)
                patches[torch.arange(2)[:, None], mask.target_frames,
                        mask.target_patches // 2, mask.target_patches % 2] += 100
                changed_commands = commands.clone()
                changed_commands[torch.arange(2)[:, None], result["hidden_rows"]["dm"]] += 100
                other = pretrain(changed, changed_commands)
                torch.testing.assert_close(other["telemetry_predictions"]["dm"],
                                           result["telemetry_predictions"]["dm"], rtol=0, atol=0)
                torch.testing.assert_close(other["predicted_asinh_electrons"],
                                           result["predicted_asinh_electrons"], rtol=0, atol=0)
                assert all(other["losses"][key] > value for key, value in result["losses"].items())
                sparse = {"probe": (torch.randn(2, 1, 2), torch.full((2, 1), 2.5))}
                with_probe = model.encode(frames, commands, telemetry=sparse)
                assert with_probe.context.shape == (2, 1, cfg.dim)
                assert model.psf_decoder(with_probe, queries).shape == (2, 1, 4, 4)
                dropped = pretrain(frames, extra=sparse, dropout=1)
                assert dropped["visible_rows"]["dm"].numel() == dropped["visible_rows"]["probe"].numel() == 0
                assert set(dropped["losses"]) == {"spots", "dm", "probe"}
                sensor_only = pretrain(frames, applied=None)
                assert set(sensor_only["losses"]) == {"spots"}
            # A future instrument can have several readings at its own cadence.
            times = torch.tensor([[0., 1.25, 3.5, 5.]]).expand(2, -1)
            readings = torch.randn(2, 4, 2)
            auxiliary = pretrain(frames, extra={"probe": (readings, times)}, seed=2)
            rows = auxiliary["hidden_rows"]["probe"]
            assert rows.shape == (2, 2)
            observed = auxiliary["telemetry_predictions"]["probe"]
            torch.testing.assert_close(auxiliary["losses"]["probe"],
                                       (observed - select_rows(readings, rows)).square().mean())
            with torch.no_grad():
                changed_readings = readings.clone()
                changed_readings[torch.arange(2)[:, None], rows] += 100
                repeated = pretrain(frames, extra={"probe": (changed_readings, times)}, seed=2)
                for name, estimate in auxiliary["telemetry_predictions"].items():
                    torch.testing.assert_close(estimate, repeated["telemetry_predictions"][name], rtol=0, atol=0)
            auxiliary["losses"]["probe"].backward()
            for weight in (model.encoder.telemetry_adapters["probe"].projection.weight,
                           trainer.source_heads["probe"].output[-1].weight):
                assert weight.grad.isfinite().all() and weight.grad.abs().max() > 0
            trainer.zero_grad(set_to_none=True)
            result["loss"].backward()
            for weight in (spatial.patch_embed.proj.weight, spatial.command_proj.weight,
                           trainer.readout[-1].weight, trainer.source_heads["dm"].output[-1].weight):
                assert weight.grad.isfinite().all() and weight.grad.abs().max() > 0
        return "Both schedules passed spot and applied-command masking, hidden-value isolation, gradients and sparse telemetry checks."


    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(41)
        wind_pretraining_check = check_wind_pretraining()
    wind_pretraining_check
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
