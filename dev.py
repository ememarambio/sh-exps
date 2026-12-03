import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys as _sys
    from pathlib import Path as _Path
    import marimo as mo
    import torch

    _src = str((mo.notebook_dir() or _Path(__file__).resolve().parent) / "src")
    if _src not in _sys.path:
        _sys.path.insert(0, _src)

    from ultimate_project.models import (
        ExposureConfig,
        ExposureMemory,
        PSFReconstructionTransformer,
        TelemetryAdapter,
        TubeMaskPretrainer,
    )
    from ultimate_project.models.psfr import (
        detector_spots,
        psf_spatial_softmax,
        select_rows,
    )
    from ultimate_project.optics import (
        calibrated_amplitude,
        integrated_on_axis_psf,
    )
    from ultimate_project.training import (
        normalize_psf_stamps,
        psf_hellinger_flux_losses,
        supervised_losses,
    )

    return (
        ExposureConfig,
        ExposureMemory,
        PSFReconstructionTransformer,
        TelemetryAdapter,
        TubeMaskPretrainer,
        calibrated_amplitude,
        detector_spots,
        integrated_on_axis_psf,
        mo,
        normalize_psf_stamps,
        psf_hellinger_flux_losses,
        psf_spatial_softmax,
        select_rows,
        supervised_losses,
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


@app.cell(hide_code=True)
def optics_notes(mo):
    mo.md(r"""
    ## Propagation and optional consistency loss

    Use the on-axis phase to form the complex field at the query wavelength. Propagate each frame on its band's native 512 × 512 FFT grid, normalize its intensity to full-image unit flux, take the central 128 × 128 pixels, then average over the same exposure. The two bands have their own angular pixel scales. The optional consistency loss compares the learned and propagated stamps at $(0, 0)$ (within `atol=1e-6` arcsec) using squared Hellinger shape distance plus crop-flux MSE, detaching the propagated PSF by default (`detach_propagated=True`) so unmodeled high-frequency fitting error does not corrupt the phase decoder. [SPECULA propagation implementation](https://github.com/ArcetriAdaptiveOptics/SPECULA/blob/main/specula/lib/calc_psf.py)
    """)
    return


@app.cell(hide_code=True)
def usage(mo):
    mo.md(r"""
    ## Running one exposure

    Supply the native 256 × 256 pupil amplitude map once. The model uses it for the phase queries, the illuminated-pixel mask and the optional Fourier propagation. The 224 × 224 SHWFS images are a separate input. Place the model and input tensors on the same device.

    ```python
    from ultimate_project.models import PSFReconstructionTransformer
    from ultimate_project.training import normalize_psf_stamps, supervised_losses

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


@app.cell(hide_code=True)
def pretraining_notes(mo):
    mo.md(r"""
    ## MultiMAE pretraining with detector spots and applied mirror commands

    Each exposure supplies the detector frames and the modal command actually applied during each frame. The encoder sees a different mixture of the two sources on each draw. The default visible budget is 25% of the available measurement tokens. Each illuminated spot costs one token. Each visible command costs 12 tokens at the default configuration because the frame encoder projects the complete command vector into 12 embeddings. The sampler selects whole measurements before either projection. Four learned registers per frame are outside the budget.

    **What gets hidden?** The sampler draws modality shares from a symmetric Dirichlet distribution and maps them to the feasible counts of whole measurements, retaining at least one visible and one hidden spot in every frame. Whole readings and an equal spot count per frame make the budget approximate. Independently for every non-image source—including applied DM commands (`"dm"`) as well as any optional auxiliary instruments—`source_dropout` (default `0.15`) hides that source for the entire batch. Among detector spots, the chosen locations stay hidden for approximately $2d/(v_{\max}\Delta t)$ frames, where $d$ is the projected subaperture pitch and $\Delta t$ is the cadence. Halfway through this interval the fastest layer has moved about one pitch. The interval is rounded and clipped to the exposure. Zero wind gives a full-exposure tube. Dark subapertures are discarded. A hidden command removes all its projections for that frame.

    **What gets reconstructed?** The hidden-spot decoder queries up to 256 hidden spots by 2D pupil Fourier position and frame index, predicting the 49 pixel values in asinh-transformed electrons. A `TelemetryReadout` head for applied DM commands (`"dm"`)—and one for each registered auxiliary instrument—queries the acquisition frame time of every hidden reading to predict its physical vector. Both the hidden-spot decoder and every `TelemetryReadout` head read the shared visible encoder memory through a `KeyPosRotaryCrossBlock`: cross-attention keys `K` add 2D pupil Fourier embeddings on visible subapertures plus learned modality/slot embeddings (`spot`, `dm_0..11`, and auxiliary `context`), values `V` remain unshifted after `RMSNorm`, and relative 1D frame-time RoPE relates each query timestamp to every key timestamp. The driver scales each modal target by its RMS over the training exposures. The objective sums one mean squared error per source with hidden targets, giving each source equal weight regardless of its number of pixels or coefficients. Command and auxiliary predictions returned by the pretrainer are in their original units.

    ```python
    from ultimate_project.models import TubeMaskPretrainer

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
        cfg = ExposureConfig(
            frame_size=28,
            patch_grid=4,
            modes=3,
            command_tokens=2,
            dim=16,
            heads=2,
            encoder_pairs=1,
            psf_depth=psf_depth,
            frame_chunk=2,
            stamp=8,
            fft_size=64,
            encoder_attention="interleaved",
        )
        pupil = torch.ones(32, 32)
        pupil[0, 0] = 0
        model = PSFReconstructionTransformer(pupil, cfg).eval()
        assert len(model.psf_decoder.blocks) == psf_depth
        assert model.phase_decoder.query_embed.projection.in_features == 64
        assert model.encoder.spatial.patch_embed.proj.kernel_size == (7, 7)
        frames = torch.rand(1, 3, 28, 28)
        commands = torch.randn(1, 3, 3)
        queries = torch.tensor([[[0.0, 0.0, 1250.0], [6.0, -3.0, 2200.0], [0.0, 0.0, 2200.0]]])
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
        for weight in (
            model.encoder.spatial.patch_embed.proj.weight,
            model.encoder.spatial.command_proj.weight,
            model.phase_decoder.query_embed.projection.weight,
            model.phase_decoder.phase_head.weight,
            model.psf_decoder.image.weight,
        ):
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
        logits = torch.tensor([[0.0, -20.0]], requires_grad=True)
        weights = psf_spatial_softmax(logits)
        (grad,) = torch.autograd.grad(weights[0, 0], logits)
        reference = torch.softmax(logits.detach().double(), dim=-1)
        small = (reference[0, 0] * reference[0, 1]).float()
        torch.testing.assert_close(grad[0], torch.stack((small, -small)), atol=0, rtol=1e-5)

        # A single illuminated pixel gives uniform intensity at every wavelength.
        pinhole = torch.zeros_like(pupil)
        pinhole[3, 4] = 1
        flat = integrated_on_axis_psf(phase.detach(), pinhole, queries[:, 0, 2], cfg)
        torch.testing.assert_close(flat, torch.full_like(flat, 1 / cfg.fft_size**2))
        return {
            "encoder patches": tuple(memory.subapertures.shape),
            "command memory": tuple(memory.commands.shape),
            "phase shape": tuple(phase.shape),
            "PSF shape": tuple(psf.shape),
            "pinhole stamp flux": flat.sum().item(),
            "both heads received gradients": True,
        }

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        exposure_check = check_exposure_model()
    exposure_check
    return


@app.cell
def interleaved_check(ExposureConfig, PSFReconstructionTransformer, torch):
    def check_interleaved_attention():
        cfg = ExposureConfig(
            frame_size=14,
            patch_grid=2,
            modes=3,
            command_tokens=2,
            dim=16,
            heads=2,
            encoder_pairs=2,
            phase_depth=1,
            frame_chunk=8,
            stamp=4,
            fft_size=16,
            encoder_attention="interleaved",
        )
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
        cfg = ExposureConfig(
            frame_size=14,
            patch_grid=2,
            modes=3,
            command_tokens=2,
            dim=16,
            heads=2,
            frame_chunk=6,
            fft_size=16,
            stamp=4,
            encoder_attention="omega",
        )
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
        queries = torch.tensor([[[0.0, 0.0, 1250.0]]]).expand(2, -1, -1)
        for mode in ("interleaved", "omega"):
            cfg = ExposureConfig(
                frame_size=14,
                patch_grid=2,
                modes=3,
                dim=16,
                heads=2,
                encoder_pairs=2,
                encoder_attention=mode,
                stamp=4,
                fft_size=16,
            )
            model = PSFReconstructionTransformer(pupil, cfg, telemetry_adapters={"probe": TelemetryAdapter(2, cfg.dim)})
            trainer = TubeMaskPretrainer(model)

            def pretrain(images, applied=commands, extra=None, dropout=0.0, seed=35):
                return trainer(
                    images,
                    [10.0, 0.0],
                    subaperture_pitch_m=0.02,
                    mask_fraction=1 / 3,
                    dm_commands=applied,
                    telemetry=extra,
                    source_dropout=dropout,
                    generator=torch.Generator().manual_seed(seed),
                )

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
                lambda module, args: seen.append(args[0].shape[1])
            )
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
                patches[
                    torch.arange(2)[:, None],
                    mask.target_frames,
                    mask.target_patches // 2,
                    mask.target_patches % 2,
                ] += 100
                changed_commands = commands.clone()
                changed_commands[torch.arange(2)[:, None], result["hidden_rows"]["dm"]] += 100
                other = pretrain(changed, changed_commands)
                torch.testing.assert_close(
                    other["telemetry_predictions"]["dm"],
                    result["telemetry_predictions"]["dm"],
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    other["predicted_asinh_electrons"],
                    result["predicted_asinh_electrons"],
                    rtol=0,
                    atol=0,
                )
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
            times = torch.tensor([[0.0, 1.25, 3.5, 5.0]]).expand(2, -1)
            readings = torch.randn(2, 4, 2)
            auxiliary = pretrain(frames, extra={"probe": (readings, times)}, seed=2)
            rows = auxiliary["hidden_rows"]["probe"]
            assert rows.shape == (2, 2)
            observed = auxiliary["telemetry_predictions"]["probe"]
            torch.testing.assert_close(
                auxiliary["losses"]["probe"],
                (observed - select_rows(readings, rows)).square().mean(),
            )
            with torch.no_grad():
                changed_readings = readings.clone()
                changed_readings[torch.arange(2)[:, None], rows] += 100
                repeated = pretrain(frames, extra={"probe": (changed_readings, times)}, seed=2)
                for name, estimate in auxiliary["telemetry_predictions"].items():
                    torch.testing.assert_close(estimate, repeated["telemetry_predictions"][name], rtol=0, atol=0)
            auxiliary["losses"]["probe"].backward()
            for weight in (
                model.encoder.telemetry_adapters["probe"].projection.weight,
                trainer.source_heads["probe"].output[-1].weight,
            ):
                assert weight.grad.isfinite().all() and weight.grad.abs().max() > 0
            trainer.zero_grad(set_to_none=True)
            result["loss"].backward()
            for weight in (
                spatial.patch_embed.proj.weight,
                spatial.command_proj.weight,
                trainer.readout[-1].weight,
                trainer.source_heads["dm"].output[-1].weight,
            ):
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
